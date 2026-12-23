'use strict';

const { fork } = require('node:child_process');
const { createServer } = require('node:http');
const { randomBytes } = require('node:crypto');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { gzipSync } = require('node:zlib');

const path = '/basin/' + randomBytes(24).toString('hex') + '/';
const leaseMs = 10000;

function encode(messages) {
  return JSON.stringify(messages, (_, value) => {
    if (ArrayBuffer.isView(value))
      return {
        arrayType: value.constructor.name,
        base64: Buffer.from(value.buffer, value.byteOffset, value.byteLength).toString('base64'),
      };
    if (typeof value === 'number' && !Number.isFinite(value))
      throw new Error('Nonfinite frame data');
    return value;
  });
}

class Experiment {
  constructor() {
    this.online = new Promise((resolve, reject) => {
      this.call = { kind: 'online', resolve, reject };
    });
    this.child = fork(join(__dirname, 'worker.cjs'), [], {
      serialization: 'advanced',
      stdio: ['ignore', 'ignore', 'pipe', 'ipc'],
    });
    this.child.on('error', (error) => this.fail(error));
    let diagnostics = '';
    this.child.stderr.setEncoding('utf8');
    this.child.stderr.on('data', (part) => {
      diagnostics = (diagnostics + part).slice(-8192);
    });
    this.child.once('close', (code, signal) => {
      this.fail(
        new Error(('CUDA worker stopped (' + (signal || code) + '). ' + diagnostics).trim()),
      );
    });
    this.child.on('message', (data) => {
      if (this.closed) return;
      if (!data.ok || (data.kind !== 'online' && data.gen !== this.gen))
        return this.fail(new Error(data.error || 'Stale solver generation'));
      if (data.kind === 'progress') {
        this.messages.push(data);
        this.wake?.();
        return;
      }
      const call = this.call;
      if (!call || call.kind !== data.kind)
        return this.fail(new Error('Unexpected solver response: ' + data.kind));
      this.call = null;
      call.resolve(data);
    });
    this.messages = [];
    this.phase = 'new';
    this.running = false;
    this.closed = false;
    this.pending = false;
  }

  fail(error) {
    if (this.closed || this.error) return;
    this.error = error;
    this.running = false;
    this.call?.reject(error);
    this.call = null;
    this.wake?.();
  }

  close() {
    if (this.closed) return;
    this.fail(new Error('Run ended.'));
    this.closed = true;
    if (this.child.connected) this.child.disconnect();
    const kill = setTimeout(() => this.child.kill('SIGKILL'), 1500);
    kill.unref();
    this.child.once('exit', () => clearTimeout(kill));
  }

  send(command, kind) {
    if (this.error) throw this.error;
    if (this.call) throw new Error('Another solver operation is active.');
    return new Promise((resolve, reject) => {
      this.call = { kind, resolve, reject };
      this.child.send({ ...command, gen: this.gen }, (error) => {
        if (error) this.fail(error);
      });
    });
  }

  advance() {
    if (this.next || !this.running || this.error || Date.now() > this.deadline) return;
    this.next = this.send({ cmd: 'slice' }, 'frame')
      .then((frame) => {
        if (this.latest) {
          frame.steps += this.latest.steps;
          frame.ms += this.latest.ms;
        }
        if (frame.scene.steps !== frame.scene.provenance.accelerator.steps)
          throw new Error('Incomplete CUDA step.');
        this.latest = frame;
        this.next = null;
        this.advance();
      })
      .catch((error) => this.fail(error));
  }

  async suspend() {
    this.running = false;
    if (this.next) await this.next;
    if (this.error) throw this.error;
    const frame = this.latest;
    this.latest = null;
    return frame;
  }

  async run(request) {
    if (this.error) throw this.error;
    const { cmd } = request;
    if (cmd === 'prepare' && this.phase === 'new') {
      if (request.threads !== 1 || request.engine !== 'cuda')
        throw new Error('Colab requires the CUDA solver.');
      const { numericalGrid, experiment, initial, state } = request;
      const result = await this.send(
        { cmd, engine: 'cuda', threads: 1, numericalGrid, experiment, initial, state },
        'sized',
      );
      this.phase = 'sized';
      return result;
    }
    if (cmd === 'init' && this.phase === 'sized') {
      const result = await this.send(
        { cmd, engine: 'cuda', tracerSeed: request.tracerSeed },
        'ready',
      );
      this.phase = 'ready';
      return result;
    }
    if (this.phase !== 'ready') throw new Error('The CUDA solver has not finished initialization.');
    if (cmd === 'slice') {
      this.running = true;
      this.advance();
      if (!this.latest) await this.next;
      if (this.error) throw this.error;
      const frame = this.latest;
      if (!frame) throw new Error('The live worker has no completed step.');
      this.latest = null;
      return frame;
    }
    if (cmd === 'pause') {
      const frame = await this.suspend();
      if (frame) frame.kind = 'checkpoint';
      return frame;
    }
    if (cmd === 'reseed') {
      const resume = this.running;
      const frame = await this.suspend();
      const result = await this.send({ cmd, seed: request.seed }, 'particles');
      if (frame) {
        result.steps = frame.steps;
        result.ms = frame.ms;
      }
      this.running = resume;
      this.advance();
      return result;
    }
    throw new Error('Unknown live solver operation.');
  }

  async exchange(request) {
    if (this.error) throw this.error;
    this.deadline = Date.now() + leaseMs;
    if (request.cmd !== 'poll') {
      if (this.pending) throw new Error('The previous message is incomplete.');
      this.pending = true;
      this.run(request)
        .then((result) => {
          if (result) this.messages.push(result);
          this.pending = false;
          this.wake?.();
        })
        .catch((error) => this.fail(error));
    }
    if (this.pending && !this.messages.length && !this.error) {
      await new Promise((resolve) => {
        const timeout = setTimeout(resolve, 450);
        this.wake = () => {
          clearTimeout(timeout);
          resolve();
        };
      });
      this.wake = null;
    }
    if (this.error) throw this.error;
    const messages = this.messages;
    this.messages = [];
    return { messages, pending: this.pending };
  }
}

let current;
async function handle(request) {
  const { session, cmd, gen } = request;
  if (typeof session !== 'string' || !session || !Number.isSafeInteger(gen) || gen < 0)
    throw new Error('Invalid simulation session.');
  if (cmd === 'terminate') {
    if (current?.id === session) {
      current.close();
      current = null;
    }
    return { messages: [], pending: false };
  }
  if (cmd === 'prepare') {
    if (current?.id || current?.error) {
      current.close();
      current = null;
    }
    const experiment = (current ??= new Experiment());
    experiment.id = session;
    experiment.gen = gen;
    await experiment.online;
  }
  if (current?.id !== session || current.gen !== gen)
    throw new Error('The active basin changed. Press Restart.');
  return current.exchange(request);
}

function studio() {
  const html = readFileSync(join(__dirname, '../../faraday-cell/index.html'), 'utf8');
  const client = readFileSync(join(__dirname, 'client.js'), 'utf8');
  if (
    html.split('</head>').length !== 2 ||
    /<\/script/i.test(client) ||
    !html.includes('FARADAY_LIVE_CLIENT.open')
  )
    throw new Error('The basin HTML and its CUDA client do not match.');
  return Buffer.from(html.replace('</head>', () => '<script>' + client + '\n</script></head>'));
}

function send(req, res, status, type, data) {
  if (res.destroyed) return;
  const headers = {
    'Content-Type': type + '; charset=utf-8',
    'Cache-Control': 'private, no-store',
    'Referrer-Policy': 'no-referrer',
    'X-Content-Type-Options': 'nosniff',
    Vary: 'Accept-Encoding',
  };
  if (
    data.length > 1024 &&
    /(?:^|,)\s*gzip\s*(?:,|$)/i.test(req.headers['accept-encoding'] || '')
  ) {
    data = gzipSync(data, { level: 1 });
    headers['Content-Encoding'] = 'gzip';
  }
  headers['Content-Length'] = Buffer.byteLength(data);
  res.writeHead(status, headers);
  res.end(data);
}

async function main() {
  const html = studio();
  current = new Experiment();
  const { device } = await current.online;
  if (!device) throw new Error('The worker did not report its CUDA device.');
  const server = createServer(async (req, res) => {
    try {
      const route = req.url.split('?')[0];
      if ((req.method === 'GET' || req.method === 'HEAD') && route === path)
        return send(req, res, 200, 'text/html', html);
      if (req.method !== 'POST' || route !== path + 'solver')
        return send(req, res, 404, 'text/plain', 'Not found');
      if (req.headers['content-type']?.split(';')[0] !== 'application/json')
        return send(req, res, 415, 'text/plain', 'Expected a JSON solver command.');
      let body = '';
      req.setEncoding('utf8');
      for await (const part of req) {
        body += part;
        if (body.length > 131072) throw new Error('Solver command exceeds 128 KiB.');
      }
      const reply = await handle(JSON.parse(body));
      send(req, res, 200, 'application/json', encode(reply));
    } catch (error) {
      send(
        req,
        res,
        400,
        'application/json',
        JSON.stringify({ error: String(error.message || error) }),
      );
    }
  });
  process.stdin.once('end', () => {
    current?.close();
    server.close();
    server.closeAllConnections();
  });
  process.stdin.resume();
  server.listen(0, '127.0.0.1', () => {
    process.stdout.write(JSON.stringify({ port: server.address().port, path, device }) + '\n');
  });
}
main().catch((error) => {
  current?.close();
  console.error(error);
  process.exitCode = 1;
});
