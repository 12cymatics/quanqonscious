(() => {
  'use strict';

  let sequence = 0;
  const pending = new Map();
  const kinds = { Float32Array, Float64Array, Uint32Array, Int32Array, Uint8Array };
  function bytes(data) {
    const binary = atob(data);
    const array = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) array[i] = binary.charCodeAt(i);
    return array;
  }
  async function decode(block) {
    const stream = new Blob([bytes(block)]).stream().pipeThrough(new DecompressionStream('gzip'));
    const text = await new Response(stream).text();
    return JSON.parse(text, (_, value) => {
      if (!value || !Object.hasOwn(value, 'arrayType')) return value;
      if (!Object.hasOwn(kinds, value.arrayType))
        throw new Error('Unsupported field type: ' + value.arrayType);
      return new kinds[value.arrayType](bytes(value.base64).buffer);
    });
  }
  window.addEventListener('message', (event) => {
    if (event.source !== parent) return;
    const { id, reply } = event.data || {};
    const item = pending.get(id);
    if (!item) return;
    pending.delete(id);
    clearTimeout(item.timer);
    if (!reply || reply.error)
      item.reject(new Error(reply?.error || 'No response from the Colab runtime.'));
    else item.resolve(reply);
  });
  function call(request) {
    return new Promise((resolve, reject) => {
      const id = ++sequence;
      const timer = setTimeout(() => {
        pending.delete(id);
        reject(
          new Error('The Colab runtime stopped responding. Reconnect it and run the cell again.'),
        );
      }, 60000);
      pending.set(id, { resolve, reject, timer });
      parent.postMessage({ id, request }, '*');
    });
  }

  class ColabWorker {
    constructor(gen) {
      this.gen = gen;
      this.session = crypto.getRandomValues(new Uint32Array(4)).join('-');
      this.started = null;
      this.elapsed = 0;
      this.steps = 0;
      this.closed = false;
      this.queue = Promise.resolve();
      this.stop = () => this.terminate();
      window.addEventListener('pagehide', this.stop, { once: true });
    }
    async exchange(data) {
      if (data.cmd === 'slice' && this.started === null) this.started = performance.now();
      let block = '';
      let request = { ...data, session: this.session, gen: this.gen };
      while (!this.closed) {
        const reply = await call(request);
        if (this.closed) return;
        if (reply.block) block += reply.block;
        if (!reply.more && block) {
          const messages = await decode(block);
          block = '';
          for (const message of messages) {
            if (this.closed) return;
            if (message.gen !== this.gen)
              throw new Error('The GPU returned a frame from another run.');
            if (message.scene) {
              const stats = message.scene.provenance.accelerator;
              this.steps += message.steps ?? 0;
              if (
                !stats?.device ||
                this.steps !== stats.steps ||
                message.scene.steps !== this.steps
              )
                throw new Error('The GPU counters and the received basin state differ.');
              const interval = this.started === null ? 0 : performance.now() - this.started;
              stats.receivedMs = this.elapsed + interval;
              if (this.steps && stats.receivedMs > 0)
                stats.receivedStepsPerSecond = (1000 * this.steps) / stats.receivedMs;
            }
            this.onmessage({ data: message });
          }
        }
        if (!reply.pending) {
          if (data.cmd === 'pause' && this.started !== null) {
            this.elapsed += performance.now() - this.started;
            this.started = null;
          }
          return;
        }
        request = { cmd: 'poll', gen: this.gen, session: this.session };
      }
    }
    postMessage(data) {
      if (this.closed) return;
      if (data.gen !== this.gen) throw new Error('Stale Colab request.');
      this.queue = this.queue
        .then(() => this.exchange(data))
        .catch((error) => {
          if (!this.closed) this.onerror({ message: error.message || String(error) });
        });
    }
    terminate() {
      if (this.closed) return;
      this.closed = true;
      window.removeEventListener('pagehide', this.stop);
      call({ cmd: 'terminate', session: this.session, gen: this.gen }).catch((error) =>
        console.error(error),
      );
    }
  }
  document.addEventListener('DOMContentLoaded', () => {
    const strip = document.querySelector('.live-strip');
    if (!document.fullscreenEnabled || !strip) return;
    const button = document.createElement('button');
    button.className = 'action-button';
    button.type = 'button';
    const update = () => {
      button.textContent = document.fullscreenElement ? 'EXIT FULL SCREEN' : 'FULL SCREEN';
    };
    button.addEventListener('click', async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await document.documentElement.requestFullscreen();
      } catch (error) {
        button.textContent = 'FULL SCREEN BLOCKED';
        button.title = error.message;
      }
    });
    document.addEventListener('fullscreenchange', update);
    update();
    strip.append(button);
  });
  globalThis.FARADAY_LIVE_CLIENT = Object.freeze({ open: (gen) => new ColabWorker(gen) });
})();
