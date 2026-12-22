'use strict';
const CELL3D_POOL_STATE = [
  'u',
  'v',
  'w',
  'om',
  'Ht',
  'H',
  'Hr',
  'Hth',
  'Hx',
  'Hxr',
  'Hxt',
  '_hcolU',
  '_hcolV',
  '_hcolW',
];
const CELL3D_POOL_OUT = [
  ['_lu', 'u'],
  ['_lv', 'v'],
  ['_lw', 'w'],
  ['_au', 'u'],
  ['_av', 'v'],
  ['_aw', 'w'],
];
const VISCOUS_OUT = CELL3D_POOL_OUT.slice(0, 3);
const CELL3D_POOL_MODULE_NAME = {
  _hcolP: 'hcolP',
  _hcolU: 'hcolU',
  _hcolV: 'hcolV',
  _hcolW: 'hcolW',
  _lu: 'lapU',
  _lv: 'lapV',
  _lw: 'lapW',
  _au: 'advU',
  _av: 'advV',
  _aw: 'advW',
};
const CELL3D_POOL_GRID = [
  'polynomial',
  'transport',
  'rf',
  'sf',
  'rc',
  'sc',
  'drc',
  'dsc',
  'drf',
  'dsf',
  'rx',
];
function cell3dPoolView(E) {
  if (E && E.views && E.js)
    return {
      js: E.js,
      arr(name) {
        const a =
          name === 'transport'
            ? E.transportData
            : name === 'polynomial'
              ? E.polynomialData
              : E.views[CELL3D_POOL_MODULE_NAME[name] || name];
        if (!a) throw new Error(`the C++ engine has no array for ${name}.`);
        return a;
      },
    };
  if (E && E.FAM)
    return {
      js: E,
      arr(name) {
        const a =
          name === 'transport'
            ? E.polynomialTransport.data
            : name === 'polynomial'
              ? E.polynomialTable.data
              : E[name];
        if (!(a instanceof Float64Array)) throw new Error(`the solver has no array ${name}.`);
        return a;
      },
    };
  throw new TypeError('the pool needs a FaradayCell3D or a FaradayCell3DWasm.');
}
function cell3dRowRun(js, fam, a0, a1) {
  const F = js.FAM[fam],
    per = js.nth * F.stride;
  return a0 > a1 ? [0, 0] : [a0 * per, (a1 + 1) * per];
}
function cell3dBands(nr, parts) {
  if (!(Number.isSafeInteger(nr) && nr >= 1))
    throw new RangeError(`the pool needs a positive whole number of radial rows; got ${nr}.`);
  if (!(Number.isInteger(parts) && parts >= 1))
    throw new RangeError(`the pool needs a whole number of workers, at least one; got ${parts}.`);
  if (parts > nr)
    throw new RangeError(
      `${parts} workers for ${nr} radial rows: a worker with no row would be idle, and the pool ` +
        'does not pretend otherwise. Use at most as many workers as rows.',
    );
  const out = [];
  for (let p = 0; p < parts; p++)
    out.push([Math.floor((p * nr) / parts), Math.floor(((p + 1) * nr) / parts) - 1]);
  return out;
}
function cell3dPack(view, names) {
  let n = 0;
  for (const name of names) n += view.arr(name).length;
  const buf = new Float64Array(n);
  let o = 0;
  for (const name of names) {
    const a = view.arr(name);
    buf.set(a, o);
    o += a.length;
  }
  return buf;
}
function cell3dUnpack(view, names, buf) {
  let n = 0;
  for (const name of names) n += view.arr(name).length;
  if (buf.length !== n)
    throw new Error(
      `the pool's state message holds ${buf.length} values where this grid's arrays hold ${n}: ` +
        'the two ends were built for different grids.',
    );
  let o = 0;
  for (const name of names) {
    const a = view.arr(name);
    a.set(buf.subarray(o, o + a.length));
    o += a.length;
  }
}
const cell3dClock = () => (typeof performance !== 'undefined' ? performance : Date).now();
function cell3dPoolServe(channel, make) {
  let E = null,
    V = null;
  channel.onMessage((msg) => {
    try {
      if (msg.kind === 'init') {
        E = make(msg.options);
        V = cell3dPoolView(E);
        const grid = {};
        for (const name of CELL3D_POOL_GRID) grid[name] = Float64Array.from(V.arr(name));
        channel.post({ kind: 'ready', id: msg.id, grid: grid });
        return;
      }
      if (msg.kind === 'explicit') {
        if (!E) throw new Error('asked for rows before the cell was built.');
        const t0 = cell3dClock();
        cell3dUnpack(V, CELL3D_POOL_STATE, msg.state);
        const t1 = cell3dClock();
        if (msg.viscousOnly) E.invoke('cell3d_viscousRows', 1, msg.a0, msg.a1);
        else E.stepExplicit(msg.a0, msg.a1);
        const t2 = cell3dClock();
        const runs = [],
          transfer = [];
        for (const [name, fam] of msg.viscousOnly ? VISCOUS_OUT : CELL3D_POOL_OUT) {
          const [lo, hi] = cell3dRowRun(V.js, fam, msg.a0, msg.a1);
          const run = V.arr(name).slice(lo, hi);
          runs.push(run);
          transfer.push(run.buffer);
        }
        channel.post(
          {
            kind: 'rows',
            id: msg.id,
            a0: msg.a0,
            a1: msg.a1,
            runs: runs,
            unpackMs: t1 - t0,
            workMs: t2 - t1,
          },
          transfer,
        );
        return;
      }
      throw new Error(`unknown request ${JSON.stringify(msg.kind)}.`);
    } catch (e) {
      channel.post({ kind: 'error', id: msg && msg.id, message: String((e && e.message) || e) });
    }
  });
}
class Cell3DPool {
  constructor(E, channels) {
    if (!channels || !channels.length)
      throw new RangeError(
        'a pool needs at least one worker. The single-threaded step is step(), and the pool ' +
          'does not stand in for it.',
      );
    this.E = E;
    this.V = cell3dPoolView(E);
    this.channels = channels;
    const bands = cell3dBands(this.V.js.nr, channels.length + 1);
    this.ownBand = bands[0];
    this.bands = bands.slice(1);
    this.pending = new Map();
    this.nextId = 1;
    this.ready = false;
    this.dead = channels.map(() => null);
    this.broken = null;
    this.tail = Promise.resolve();
    this.lastWaitMs = 0;
    this.lastWorkMs = [];
    this.lastUnpackMs = [];
    channels.forEach((ch, w) => {
      ch.onMessage((msg) => this.receive(w, msg));
      if (ch.onFailure) ch.onFailure((reason) => this.fail(w, reason));
    });
  }
  receive(w, msg) {
    if (!msg || !Number.isSafeInteger(msg.id)) {
      this.fail(w, 'sent a response without a valid request id.');
      return;
    }
    const p = this.pending.get(msg.id);
    if (!p) {
      this.fail(w, `answered unknown request ${msg.id}.`);
      return;
    }
    this.pending.delete(msg.id);
    if (p.w !== w) {
      const reason = `pool worker ${w} answered request ${msg.id} assigned to worker ${p.w}.`;
      p.reject(new Error(reason));
      this.fail(w, reason);
      return;
    }
    if (msg.kind === 'error') p.reject(new Error('a pool worker refused: ' + msg.message));
    else if (msg.kind !== p.responseKind)
      p.reject(
        new Error(
          `pool worker ${w} returned ${JSON.stringify(msg.kind)} for ` +
            `${p.requestKind}; expected ${p.responseKind}.`,
        ),
      );
    else p.resolve(msg);
  }
  fail(w, reason) {
    if (this.dead[w] === null) this.dead[w] = String(reason);
    for (const [id, p] of this.pending)
      if (p.w === w) {
        this.pending.delete(id);
        p.reject(new Error(`pool worker ${w} ${this.dead[w]}`));
      }
  }
  request(w, msg, transfer) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      if (this.dead[w] !== null) {
        reject(new Error(`pool worker ${w} ${this.dead[w]}`));
        return;
      }
      const responseKind = msg.kind === 'init' ? 'ready' : msg.kind === 'explicit' ? 'rows' : null;
      if (!responseKind) {
        reject(new Error(`unknown pool request ${JSON.stringify(msg.kind)}.`));
        return;
      }
      this.pending.set(id, {
        resolve: resolve,
        reject: reject,
        w: w,
        requestKind: msg.kind,
        responseKind: responseKind,
      });
      try {
        this.channels[w].post({ ...msg, id: id }, transfer);
      } catch (e) {
        this.fail(w, `could not receive the request: ${(e && e.message) || e}`);
      }
    });
  }
  async start(options) {
    if (this.ready) throw new Error('the pool has already started.');
    const replies = await Promise.all(
      this.channels.map((ch, w) => this.request(w, { kind: 'init', options: options })),
    );
    for (let w = 0; w < this.dead.length; w++)
      if (this.dead[w] !== null) throw new Error(`pool worker ${w} ${this.dead[w]}`);
    for (let w = 0; w < replies.length; w++)
      for (const name of CELL3D_POOL_GRID) {
        const arr = replies[w].grid && replies[w].grid[name],
          mine = this.V.arr(name);
        if (!(arr instanceof Float64Array) || arr.length !== mine.length)
          throw new Error(
            `pool worker ${w} built ${name} with ${arr && arr.length} values against the ` +
              `owner's ${mine.length}: not the same cell.`,
          );
        for (let i = 0; i < arr.length; i++)
          if (!Object.is(arr[i], mine[i]))
            throw new Error(
              `pool worker ${w} built ${name}[${i}] = ${arr[i]} against the owner's ${mine[i]}: ` +
                "the same options gave a different grid, so its rows would not be this cell's.",
            );
      }
    this.ready = true;
    return this;
  }
  step(dt, momentum = null) {
    const run = this.tail.then(() => this.stepNow(dt, momentum));
    this.tail = run.then(
      () => {},
      () => {},
    );
    return run;
  }
  async stepNow(dt, momentum) {
    if (!this.ready) throw new Error('the pool was asked to step before start() finished.');
    if (this.broken)
      throw new Error(
        'the pool refuses to step on: an earlier step failed ' +
          'part way, leaving the state neither before nor after it (' +
          this.broken +
          ').',
      );
    try {
      const E = this.E,
        V = this.V;
      E.stepBegin(dt);
      const outputs = momentum ? VISCOUS_OUT : CELL3D_POOL_OUT;
      if (momentum) momentum.launch(E.views);
      const state = cell3dPack(V, CELL3D_POOL_STATE);
      const t0 = cell3dClock();
      const asked = Promise.all(
        this.channels.map((ch, w) =>
          this.request(w, {
            kind: 'explicit',
            viscousOnly: Boolean(momentum),
            state: state,
            a0: this.bands[w][0],
            a1: this.bands[w][1],
          }),
        ),
      );
      asked.catch(() => {});
      if (momentum) E.invoke('cell3d_viscousRows', 1, ...this.ownBand);
      else E.stepExplicit(this.ownBand[0], this.ownBand[1]);
      this.lastOwnMs = cell3dClock() - t0;
      const replies = await asked;
      for (let w = 0; w < this.dead.length; w++)
        if (this.dead[w] !== null) throw new Error(`pool worker ${w} ${this.dead[w]}`);
      this.lastWaitMs = cell3dClock() - t0;
      this.lastWorkMs = replies.map((r) => r.workMs);
      this.lastUnpackMs = replies.map((r) => r.unpackMs);
      const validated = [];
      for (let w = 0; w < replies.length; w++) {
        const r = replies[w],
          [a0, a1] = this.bands[w];
        if (r.a0 !== a0 || r.a1 !== a1)
          throw new Error(
            `pool worker ${w} returned rows ${r.a0}..${r.a1}; requested rows ${a0}..${a1}.`,
          );
        if (!Array.isArray(r.runs) || r.runs.length !== outputs.length)
          throw new Error(`pool worker ${w} did not return all ${outputs.length} required arrays.`);
        for (let j = 0; j < outputs.length; j++) {
          const [name, fam] = outputs[j];
          const [lo, hi] = cell3dRowRun(V.js, fam, a0, a1),
            run = r.runs[j];
          if (!(run instanceof Float64Array) || run.length !== hi - lo)
            throw new Error(
              `pool rows ${a0}..${a1} of ${name} came back with ${run && run.length} values ` +
                `where ${hi - lo} were asked for.`,
            );
          for (let i = 0; i < run.length; i++)
            if (!Number.isFinite(run[i]))
              throw new Error(`pool worker ${w} returned non-finite ${name}[${lo + i}].`);
          validated.push({ name: name, lo: lo, run: run });
        }
      }
      for (const { name: name, lo: lo, run: run } of validated) V.arr(name).set(run, lo);
      if (momentum) momentum.finish(E.views);
      E.stepFinish(dt);
      return E;
    } catch (e) {
      this.broken = String((e && e.message) || e);
      throw e;
    }
  }
}
const FARADAY_CELL3D_POOL = {
  Cell3DPool: Cell3DPool,
  cell3dPoolServe: cell3dPoolServe,
  cell3dPoolView: cell3dPoolView,
  cell3dBands: cell3dBands,
  cell3dRowRun: cell3dRowRun,
  cell3dPack: cell3dPack,
  cell3dUnpack: cell3dUnpack,
  CELL3D_POOL_STATE: CELL3D_POOL_STATE,
  CELL3D_POOL_OUT: CELL3D_POOL_OUT,
  CELL3D_POOL_MODULE_NAME: CELL3D_POOL_MODULE_NAME,
  CELL3D_POOL_GRID: CELL3D_POOL_GRID,
};
if (typeof module !== 'undefined' && module.exports) module.exports = FARADAY_CELL3D_POOL;
if (typeof globalThis !== 'undefined') globalThis.FARADAY_CELL3D_POOL = FARADAY_CELL3D_POOL;
