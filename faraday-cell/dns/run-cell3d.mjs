#!/usr/bin/env node
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { openSync, closeSync, writeFileSync } from 'node:fs';
import { endianness } from 'node:os';
import { dirname, join } from 'node:path';
const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const K = require(join(here, '..', 'faraday', 'kernel.js'));
const { FaradayCell3D } = require(join(here, 'faraday-cell3d.js'));
const { FaradayCell3DWasm } = require(join(here, 'faraday-cell3d-wasm.js'));
const { spawnNodePool } = require(join(here, 'cell3d-pool-node.cjs'));
const DEFAULTS = {
  R: 12.125e-3,
  h: 3e-3,
  rho: 998.2041322005837,
  nu: 1.0035510043427237e-6,
  gamma: 0.07273614042160757,
  g: 9.80665,
  nr: 12,
  nth: 24,
  nz: 8,
  m: 4,
  radialIndex: 1,
  records: '',
  rel: 0.15,
  accel: 0,
  freq: 0,
  periods: 1,
  frames: 6,
  contact: 'pinned',
  rStretch: 2.2,
  zStretch: 2.2,
  width: 61,
  engine: 'js',
  threads: 1,
};
const NUMERIC = new Set([
  'R',
  'h',
  'rho',
  'nu',
  'gamma',
  'g',
  'nr',
  'nth',
  'nz',
  'm',
  'radialIndex',
  'rel',
  'accel',
  'freq',
  'periods',
  'frames',
  'rStretch',
  'zStretch',
  'width',
  'threads',
]);
function parseArgs(argv) {
  const o = { ...DEFAULTS };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--'))
      throw new Error(`unexpected argument ${JSON.stringify(a)}. Every option is --name value.`);
    const name = a.slice(2);
    if (!Object.prototype.hasOwnProperty.call(DEFAULTS, name))
      throw new Error(`unknown option --${name}. Known: ${Object.keys(DEFAULTS).join(', ')}.`);
    const raw = argv[++i];
    if (raw === undefined) throw new Error(`--${name} needs a value.`);
    if (NUMERIC.has(name)) {
      const v = Number(raw);
      if (!Number.isFinite(v))
        throw new Error(`--${name} ${JSON.stringify(raw)} is not a finite number.`);
      o[name] = v;
    } else o[name] = raw;
  }
  if (!['js', 'cpp', 'cuda'].includes(o.engine)) throw new Error('--engine must be js, cpp or cuda.');
  if (!Number.isSafeInteger(o.radialIndex) || o.radialIndex < 1 || o.radialIndex > o.nr)
    throw new Error('--radialIndex must be a positive integer no larger than nr.');
  if (o.threads > o.nr) throw new Error('--threads must not exceed nr.');
  if (o.accel < 0) throw new Error('--accel is a nonnegative peak acceleration.');
  if (!(Number.isInteger(o.threads) && o.threads >= 1))
    throw new Error(`--threads ${o.threads}: a whole number of threads, at least one.`);
  if (o.contact !== 'pinned')
    throw new Error(
      `--contact ${JSON.stringify(o.contact)}: this physical run requires the pinned ` +
        `contact line. A moving contact line requires a specified wall-slip/contact-angle ` +
        `law; the legacy free-slope discretization does not provide one.`,
    );
  if (!(o.freq >= 0))
    throw new Error(
      '--freq must be nonnegative; zero explicitly selects twice the initial mode frequency.',
    );
  if (!(o.periods > 0)) throw new Error('--periods must be positive.');
  if (!(Number.isInteger(o.frames) && o.frames >= 1))
    throw new Error('--frames must be a positive integer.');
  if (!(Number.isInteger(o.width) && o.width >= 5))
    throw new Error('--width must be an integer of at least 5.');
  if (!(Number.isInteger(o.m) && o.m >= 0 && 2 * o.m < o.nth))
    throw new Error('--m must be a nonnegative integer resolved below the azimuthal Nyquist limit.');
  return o;
}
function pinnedZero(m, n) {
  let left = m;
  let sign = K.besselJ(m, left);
  if (!Number.isFinite(sign) || sign === 0) throw new Error('Unresolved Bessel starting point.');
  for (let found = 0; found < n;) {
    const right = left + Math.PI / 2;
    const value = K.besselJ(m, right);
    if (!Number.isFinite(value) || !(right > left))
      throw new Error('Cannot bracket the requested Bessel root.');
    if (value === 0 || value < 0 !== sign < 0) {
      if (++found === n) {
        if (value === 0) return right;
        let hi = right;
        while (true) {
          const mid = left + (hi - left) / 2;
          if (mid === left || mid === hi)
            return Math.abs(K.besselJ(m, left)) < Math.abs(K.besselJ(m, hi)) ? left : hi;
          const y = K.besselJ(m, mid);
          if (!Number.isFinite(y)) throw new Error('Non-finite Bessel evaluation.');
          if (y === 0) return mid;
          if (y < 0 === sign < 0) left = mid;
          else hi = mid;
        }
      }
    }
    left = right;
    sign = value === 0 ? -sign : value;
  }
}
function openMomentum(W) {
  const api = require(process.env.FARADAY_CUDA_ADDON || join(here, 'cell3d-cuda.node'));
  const { nr, nth, nz, dth } = W.js;
  const device = api.open({ nr, nth, nz, dth, ...W.views, table: W.transportData });
  return {
    device,
    steps: 0,
    kernel_ms: 0,
    launch: api.launch,
    close: api.close,
    finish(views) {
      this.kernel_ms += api.finish(views);
      this.steps++;
    },
  };
}
function records(path) {
  if (endianness() !== 'LE') throw new Error('Field export requires a little-endian host.');
  const meta = openSync(path, 'wx');
  const binary = openSync(path + '.f64', 'wx');
  return {
    write(record, ...fields) {
      for (const field of fields)
        writeFileSync(binary, Buffer.from(field.buffer, field.byteOffset, field.byteLength));
      writeFileSync(
        meta,
        JSON.stringify(record, (key, x) => {
          if (typeof x === 'number' && !Number.isFinite(x))
            throw new Error('Nonfinite diagnostic: ' + key);
          return x;
        }) + '\n',
      );
    },
    close() {
      closeSync(binary);
      closeSync(meta);
    },
  };
}
const RAMP = ' .:-=+*#%@';
function plan(S, width) {
  const rows = Math.max(5, Math.round(width * 0.47));
  let peak = 0;
  const z = new Float64Array(rows * width);
  const inside = new Uint8Array(rows * width);
  for (let b = 0; b < rows; b++)
    for (let a = 0; a < width; a++) {
      const x = (2 * (a + 0.5)) / width - 1,
        y = (2 * (b + 0.5)) / rows - 1;
      const rr = Math.hypot(x, y);
      if (rr > 1) continue;
      const r = Math.min(rr, 1 - 1e-12) * S.R;
      const th = Math.atan2(y, x);
      const e = S.etaAt(r, th);
      z[b * width + a] = e;
      inside[b * width + a] = 1;
      peak = Math.max(peak, Math.abs(e));
    }
  const out = [];
  for (let b = 0; b < rows; b++) {
    let line = '';
    for (let a = 0; a < width; a++) {
      if (!inside[b * width + a]) {
        line += ' ';
        continue;
      }
      const t = peak > 0 ? (z[b * width + a] / peak + 1) / 2 : 0.5;
      const idx = Math.min(RAMP.length - 1, Math.max(0, Math.round(t * (RAMP.length - 1))));
      line += RAMP[idx];
    }
    out.push(line);
  }
  return { art: out, peak };
}
const mm = (x) => (x * 1e3).toFixed(4);
const sci = (x) => x.toExponential(4);
async function main() {
  const o = parseArgs(process.argv.slice(2));
  const k = pinnedZero(o.m, o.radialIndex) / o.R;
  const omega = Math.sqrt((o.g * k + (o.gamma * k * k * k) / o.rho) * Math.tanh(k * o.h));
  const omegaD = o.freq > 0 ? 2 * Math.PI * o.freq : 2 * omega;
  const cellOpts = {
    nr: o.nr,
    nth: o.nth,
    nz: o.nz,
    R: o.R,
    h: o.h,
    rho: o.rho,
    nu: o.nu,
    gamma: o.gamma,
    g: o.g,
    accel: o.accel,
    omegaD,
    contact: o.contact,
    rStretch: o.rStretch,
    zStretch: o.zStretch,
  };
  const W = o.engine !== 'js' ? new FaradayCell3DWasm(cellOpts) : null;
  const S = W ? W.js : new FaradayCell3D(cellOpts);
  for (let i = 0; i < S.nr; i++)
    for (let kk = 0; kk < S.nth; kk++)
      S.eta[S.ie(i, kk)] =
        o.rel * o.h * K.besselJ(o.m, k * S.rc[i]) * Math.cos(o.m * (kk + 0.5) * S.dth);
  S.refreshMetric();
  if (W) {
    W.pushState();
    W.refreshMetric();
  }
  const E = W || S;
  const momentum = o.engine === 'cuda' ? openMomentum(W) : null;
  let pool, out;
  try {
    if (o.records) out = records(o.records);
    if (o.threads > 1) pool = await spawnNodePool(E, cellOpts, o.threads - 1, W ? 'cpp' : 'js');
    const advance = (dt) => {
      if (pool) return pool.step(dt, momentum);
      if (!momentum) return E.step(dt);
      W.stepBegin(dt);
      momentum.launch(W.views);
      W.viscous();
      momentum.finish(W.views);
      W.stepFinish(dt);
    };
    const sync = W ? () => W.pullPhysicalState() : () => S;
    const L = S.stepLimits();
    const stableDt = S.stableStep();
    const tEnd = o.periods * ((2 * Math.PI) / omega);
    if (!(Number.isFinite(tEnd) && tEnd > 0))
      throw new Error('the requested mode periods must give a finite positive physical duration.');
    const initialDt = Math.min(stableDt, tEnd / o.frames);
    const e0 = S.energy();
    console.log(`cell            R = ${mm(o.R)} mm, h = ${mm(o.h)} mm, contact ${o.contact}`);
    console.log(
      `fluid           rho = ${o.rho.toFixed(4)} kg/m^3, nu = ${sci(o.nu)} m^2/s, ` +
        `gamma = ${o.gamma.toFixed(6)} N/m`,
    );
    console.log(
      `grid            ${S.nr} x ${S.nth} x ${S.nz}  ` + `(graded r ${o.rStretch}, sigma ${o.zStretch})`,
    );
    console.log(
      `engine          ${momentum ? 'CUDA advection on ' + momentum.device + ' with dns/faraday_cell3d.wasm' : W ? 'dns/faraday_cell3d.wasm, the C++ transcription' : 'dns/faraday-cell3d.js'}${pool ? `, on ${o.threads} threads (bands of radial rows ` + [pool.ownBand, ...pool.bands].map((b) => `${b[0]}-${b[1]}`).join(', ') + ')' : ''}`,
    );
    console.log(
      `mode            m = ${o.m}, n = ${o.radialIndex}, k = ${k.toFixed(4)} 1/m, ` +
        `f = ${(omega / (2 * Math.PI)).toFixed(4)} Hz, seed ${(o.rel * 100).toFixed(1)}% of h`,
    );
    console.log(`drive           a = ${o.accel} m/s^2 at ${(omegaD / (2 * Math.PI)).toFixed(4)} Hz`);
    console.log(
      `step limits     capillary ${sci(L.capillary)} s, viscous ${sci(L.viscous)} s, ` +
        `advective ${sci(L.advective)} s, gravity ${sci(L.gravity)} s`,
    );
    console.log(
      `taking          adaptive dt, initially ${sci(initialDt)} s, to t = ${sci(tEnd)} s ` +
        `(${o.periods} mode period${o.periods === 1 ? '' : 's'})`,
    );
    console.log(
      `energy at t=0   kinetic ${sci(e0.kinetic)} J, hydrostatic ${sci(e0.hydrostatic)} J, ` +
        `capillary ${sci(e0.capillary)} J`,
    );
    const { records: recordPath, ...parameters } = o;
    out?.write(
      {
        kind: 'initial',
        parameters,
        time_s: S.t,
        target_time_s: tEnd,
        wavenumber_m_inv: k,
        mode_frequency_hz: omega / (2 * Math.PI),
        drive_frequency_hz: omegaD / (2 * Math.PI),
        energy_j: e0,
        device: momentum?.device ?? null,
        grid: [S.nr, S.nth, S.nz],
      },
      S.rf,
      S.sf,
      S.eta,
      S.Ht,
    );
    let pressureIterations = 0,
      worstResidual = 0;
    const wall0 = process.hrtime.bigint();
    let shown = 0,
      steps = 0,
      nextFrame = 1;
    let minDt = Infinity,
      maxDt = 0;
    while (nextFrame <= o.frames) {
      const target = tEnd * (nextFrame / o.frames);
      const dt = Math.min(steps === 0 ? stableDt : S.stableStep(), target - S.t);
      if (!(Number.isFinite(dt) && dt > 0 && S.t + dt > S.t))
        throw new Error(`the current stability limit cannot advance physical time at t = ${S.t} s.`);
      await advance(dt);
      sync();
      steps++;
      pressureIterations += E.cgIters;
      worstResidual = Math.max(worstResidual, E.cgResidual);
      if (!Number.isFinite(worstResidual) || !(worstResidual < 1e-11))
        throw new Error('Pressure residual exceeded the projection tolerance.');
      minDt = Math.min(minDt, dt);
      maxDt = Math.max(maxDt, dt);
      if (S.t >= target) {
        const wall = Number(process.hrtime.bigint() - wall0) / 1e9;
        const art = out ? [] : plan(S, o.width).art;
        let peak = 0;
        for (const eta of S.eta) peak = Math.max(peak, Math.abs(eta));
        const e = S.energy();
        const divergence = S.maxDivergence();
        out?.write(
          {
            kind: 'frame',
            frame: nextFrame,
            step: steps,
            time_s: S.t,
            wall_s: wall,
            dt_s: dt,
            peak_surface_m: peak,
            energy_j: e,
            max_divergence_s_inv: divergence,
            pressure_iterations: E.cgIters,
            pressure_relative_residual: E.cgResidual,
          },
          S.eta,
          S.Ht,
        );
        console.log('');
        console.log(
          `step ${steps}   t = ${sci(S.t)} / ${sci(tEnd)} s   peak |eta| = ${mm(peak)} mm ` +
            `(${((100 * peak) / o.h).toFixed(2)}% of h)`,
        );
        console.log(
          `   energy  total ${sci(e.total)} J  (k ${sci(e.kinetic)} + h ${sci(e.hydrostatic)} ` +
            `+ c ${sci(e.capillary)})   max |div u| = ${sci(divergence)}`,
        );
        console.log(
          `   clocks  physics ${S.t.toFixed(6)} s   wall ${wall.toFixed(3)} s   ` +
            `${(wall / S.t).toFixed(1)}x slower than real time`,
        );
        for (const line of art) console.log('   ' + line);
        shown++;
        nextFrame++;
      }
    }
    const wall = Number(process.hrtime.bigint() - wall0) / 1e9;
    console.log('');
    console.log(`done            ${steps} steps, ${shown} frame${shown === 1 ? '' : 's'} shown`);
    console.log(`step range      ${sci(minDt)} to ${sci(maxDt)} s, from the evolving state`);
    console.log(
      `wall clock      ${wall.toFixed(3)} s for ${S.t.toFixed(6)} s of physics ` +
        `= ${(wall / S.t).toFixed(1)}x slower than real time`,
    );
    console.log(`per step        ${((1e3 * wall) / steps).toFixed(3)} ms`);
    if (momentum && momentum.steps !== steps) throw new Error('Incomplete CUDA momentum advancement.');
    out?.write(
      {
        kind: 'complete',
        frames: shown,
        steps,
        time_s: S.t,
        wall_s: wall,
        min_dt_s: minDt,
        max_dt_s: maxDt,
        total_pressure_iterations: pressureIterations,
        worst_pressure_relative_residual: worstResidual,
        cuda_steps: momentum?.steps ?? 0,
        cuda_kernel_ms: momentum?.kernel_ms ?? null,
      },
      S.u,
      S.v,
      S.w,
      S.om,
      S.p,
    );
  } finally {
    out?.close();
    momentum?.close();
    if (pool) await pool.close();
    W?.release();
  }
}
main().catch((e) => {
  console.error('refused: ' + ((e && e.message) || e));
  process.exit(1);
});
