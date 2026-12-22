'use strict';

const { fork } = require('node:child_process');
const { createInterface } = require('node:readline');
const { join } = require('node:path');
const { gzipSync } = require('node:zlib');

const blockSize = 384 * 1024;
const leaseMs = 10000;

function encode(messages) {
  const data = JSON.stringify(messages, (_, value) => {
    if (ArrayBuffer.isView(value))
      return {
        arrayType: value.constructor.name,
        base64: Buffer.from(value.buffer, value.byteOffset, value.byteLength).toString('base64'),
      };
    if (typeof value === 'number' && !Number.isFinite(value))
      throw new Error('Nonfinite frame data');
    return value;
  });
  return gzipSync(data, { level: 1 }).toString('base64');
}

class Experiment {
  constructor(id, gen) {
    this.id = id;
    this.gen = gen;
    this.child = fork(join(__dirname, 'worker.cjs'), [], {
      serialization: 'advanced',
      stdio: ['ignore', 'ignore', 'inherit', 'ipc'],
    });
    this.child.on('error', (error) => this.fail(error));
    this.child.on('exit', (code, signal) =>
      this.fail(new Error('CUDA worker stopped (' + (signal || code) + '). Restart the basin.')),
    );
    this.child.on('message', (data) => {
      if (this.closed) return;
      if (!data.ok || data.gen !== this.gen)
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
    this.chunk = '';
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
      if (this.pending || this.chunk) throw new Error('The previous message is incomplete.');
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
    if (!this.chunk && this.messages.length) {
      this.chunk = encode(this.messages);
      this.messages = [];
    }
    const block = this.chunk.slice(0, blockSize);
    this.chunk = this.chunk.slice(blockSize);
    return { block, more: !!this.chunk, pending: this.pending || !!this.chunk };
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
    return { pending: false };
  }
  if (cmd === 'prepare') {
    current?.close();
    current = new Experiment(session, gen);
  }
  if (current?.id !== session || current.gen !== gen)
    throw new Error('The active basin changed. Press Restart.');
  return current.exchange(request);
}
async function main() {
  const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
  try {
    for await (const line of lines) {
      let reply;
      try {
        reply = await handle(JSON.parse(line));
      } catch (error) {
        reply = { error: String(error.message || error) };
      }
      process.stdout.write(JSON.stringify(reply) + '\n');
    }
  } finally {
    current?.close();
  }
}
main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
