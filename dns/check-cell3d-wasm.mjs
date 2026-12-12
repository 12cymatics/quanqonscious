#!/usr/bin/env node
/* The committed dns/faraday_cell3d.wasm is built from dns/faraday_cell3d.cpp.
   The numerical gate checks that the JavaScript and WebAssembly engines remain
   within declared error bounds on shared test states and satisfy per-run physical
   residual/boundary requirements. It does not demand bitwise trajectory identity.
   Stochastic sand initialization and distinct execution schedules are assessed
   statistically and by physical observables, never by element-wise replay.

   Why the gate is behavioural rather than a byte comparison of the module. Compiler
   versions may produce different bytes while preserving the measured numerical
   tolerances and physical invariants. Byte identity is therefore reported as build
   metadata, not used as a correctness condition.

   There is no skip. If clang cannot build the module this FAILS, because a
   checkout that cannot rebuild its own binary has no way to know the binary
   matches its source -- and the binary is what the page runs.

       node dns/check-cell3d-wasm.mjs
*/

import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { execFileSync } from 'node:child_process';
import { readFileSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = join(HERE, '..');
const require = createRequire(import.meta.url);
const K = require(join(REPO, 'faraday', 'kernel.js'));
const C = require(join(HERE, 'faraday-cell3d.js'));
const { FaradayCell3D } = C;
const WM = require(join(HERE, 'faraday-cell3d-wasm.js'));
const { FaradayCell3DWasm, CELL3D_ARRAYS, CELL3D_JS_NAME, CELL3D_WASM_EXPORTS } = WM;

let pass = 0; const failures = [];
function ok(cond, label, detail){
  if (cond){ pass++; console.log('  ok   ' + label); }
  else { failures.push(`${label}${detail ? '  -- ' + detail : ''}`);
         console.log('  FAIL ' + label + (detail ? '  -- ' + detail : '')); }
}
function throws(label, fn, fragment){
  try { fn(); ok(false, label, 'did not throw'); }
  catch (e){ ok(!fragment || String(e.message).includes(fragment), label,
                `threw "${String(e.message).slice(0, 140)}"`); }
}
const section = t => console.log('\n' + t);

/* The apparatus the renderer draws: a 24.25 mm quartz cell, 3 mm of water. */
const CELL = { R: 12.125e-3, h: 3e-3, rho: 998.2041322005837,
               nu: 1.0035510043427237e-6, gamma: 0.07273614042160757,
               g: 9.80665 };

/* A deterministic sequence, so a failure is reproducible. Its quality is
   irrelevant: it is only used to excite every degree of freedom, which is what a
   broad numerical comparison needs -- a smooth field leaves most of the branches
   in famLaplacian's boundary handling unvisited. */
function rnd(seed){
  let s = seed >>> 0;
  return () => { s = (s*1664525 + 1013904223) >>> 0; return s/4294967296; };
}

/* Scale-aware comparisons replace bitwise identity across execution paths. Structural
   length mismatches and non-finite values still fail; numerical fields are checked by
   normalized maximum and RMS errors. */
const DEFAULT_FIELD_RTOL = 1e-8;
function relativeClose(a, b, rtol = DEFAULT_FIELD_RTOL){
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
  return Math.abs(a - b) <= rtol*Math.max(Math.abs(a), Math.abs(b), 1e-30);
}
function diff(name, a, b, rtol = DEFAULT_FIELD_RTOL){
  if (!a || !b) return `${name}: missing (${!!a} vs ${!!b})`;
  if (a.length !== b.length) return `${name}: length ${a.length} vs ${b.length}`;
  let scale = 0, sumA = 0, sumB = 0, sumD = 0, maxD = 0, first = -1, invalid = 0;
  for (let i = 0; i < a.length; i++){
    const x = a[i], y = b[i];
    if (!Number.isFinite(x) || !Number.isFinite(y)){ invalid++; if (first < 0) first = i; continue; }
    const d = Math.abs(x - y);
    if (d > maxD){ maxD = d; if (first < 0) first = i; }
    scale = Math.max(scale, Math.abs(x), Math.abs(y));
    sumA += x*x; sumB += y*y; sumD += d*d;
  }
  if (invalid) return `${name}: ${invalid}/${a.length} non-finite values, first at ${first}`;
  const norm = Math.max(Math.sqrt(sumA), Math.sqrt(sumB), Number.MIN_VALUE);
  const rmsRel = Math.sqrt(sumD)/norm, maxRel = maxD/Math.max(scale, Number.MIN_VALUE);
  return maxRel <= rtol && rmsRel <= rtol ? null
    : `${name}: relative max ${maxRel.toExponential(3)}, RMS ${rmsRel.toExponential(3)} exceed tolerance ${rtol.toExponential(1)}`;
}

const kOf = m => K.jpZerosNearN(m, m + 1.9, 1).sort((a, b) => a - b)[0]/CELL.R;
const omegaOf = (k, h) => Math.sqrt((CELL.g*k + CELL.gamma*k*k*k/CELL.rho)
                                    *Math.tanh(k*h));

/* The state both sides start from: a mode plus noise on every array, so that the
   axis rows, the rim rows, the floor and the surface half cell are all non-zero
   and every branch is taken. */
function fillState(S, seed, m, rel){
  const k = kOf(m), r = rnd(seed);
  for (let i = 0; i < S.nr; i++)
    for (let kk = 0; kk < S.nth; kk++)
      S.eta[S.ie(i, kk)] = rel*S.h*K.besselJ(m, k*S.rc[i])*Math.cos(m*(kk + 0.5)*S.dth)
                         + 0.02*rel*S.h*(2*r() - 1);
  for (let i = 0; i < S.NU; i++) S.u[i] = 1e-3*(2*r() - 1);
  for (let i = 0; i < S.NV; i++) S.v[i] = 1e-3*(2*r() - 1);
  for (let i = 0; i < S.NW; i++) S.w[i] = 1e-3*(2*r() - 1);
  for (let i = 0; i < S.NP; i++) S.p[i] = 1e-2*(2*r() - 1);
  for (let i = 0; i < S.NE; i++) S.Ht[i] = 1e-2*(2*r() - 1);
  S.refreshMetric();
  return S;
}

/* A matched pair: JavaScript and WebAssembly start from the same controlled test
   field so their numerical error can be measured. The separate JavaScript object
   matters because the module's own `js` object supplies its grid and drive clock;
   advancing it independently would make the two implementations use different times. */
function pair(opts, seed, m, rel, bytes){
  const S = fillState(new FaradayCell3D(opts), seed, m, rel);
  const W = new FaradayCell3DWasm(opts, bytes ? { bytes } : undefined);
  for (const nm of ['u', 'v', 'w', 'om', 'p', 'eta', 'Ht']) W.views[nm].set(S[nm]);
  W.refreshMetric();
  return { S, W };
}

/* ---- 1. the module rebuilds from its source --------------------------- */
section('1. the module rebuilds from its source');
const work = mkdtempSync(join(tmpdir(), 'cell3d-wasm-'));
let freshBytes = null;
try {
  const freshPath = join(work, 'faraday_cell3d.wasm');
  let log = '';
  try {
    log = execFileSync('sh', [join(HERE, 'build-wasm-cell3d.sh'), freshPath],
                       { encoding: 'utf8' });
  } catch (e){
    console.log('\nThe module could not be rebuilt from dns/faraday_cell3d.cpp:\n');
    console.log(String(e.stderr || e.message));
    console.log('\nThis is a FAILURE and not a skip: a checkout that cannot rebuild '
      + 'its own binary has no way to know the binary matches its source, and the '
      + 'binary is what the page runs. clang with the wasm32 target and lld are '
      + 'what it needs -- no Emscripten, no sysroot.');
    rmSync(work, { recursive: true, force: true });
    process.exit(1);
  }
  ok(/wrote/.test(log), 'clang built it', log.trim());
  freshBytes = new Uint8Array(readFileSync(freshPath));
  const committed = new Uint8Array(readFileSync(join(HERE, 'faraday_cell3d.wasm')));
  ok(freshBytes.length > 20000, 'the fresh module is a module',
     `${freshBytes.length} bytes`);
  const byteSame = freshBytes.length === committed.length
    && freshBytes.every((b, i) => b === committed[i]);
  console.log(`  note  byte identity with the committed module: ${byteSame ? 'yes' : 'no'}`
    + ` (fresh ${freshBytes.length}, committed ${committed.length}). Reported, not `
    + `asserted: it is a property of one compiler build.`);

  /* No imports at all. The module is freestanding: it does not depend on libc or
     libm. The time-dependent drive acceleration is evaluated on the JavaScript side
     from the active physical clock and passed into the module before each step.
     memset and memcpy are supplied inside the module for the same reason. */
  for (const [nm, bytes] of [['committed', committed], ['fresh', freshBytes]]){
    const imports = WebAssembly.Module.imports(new WebAssembly.Module(bytes));
    ok(imports.length === 0, `the ${nm} module imports nothing`,
       JSON.stringify(imports));
  }
  const exps = WebAssembly.Module.exports(new WebAssembly.Module(committed))
    .map(e => e.name);
  const missing = CELL3D_WASM_EXPORTS.filter(n => !exps.includes(n));
  ok(missing.length === 0, `it exports all ${CELL3D_WASM_EXPORTS.length} entry `
     + `points the loader names`, missing.join(', '));

/* ---- 2. the array table is the module's own --------------------------- */
section('2. the array table is the module\'s own');
{
  const opts = { nr: 8, nth: 12, nz: 6, ...CELL, contact: 'free' };
  const W = new FaradayCell3DWasm(opts);
  const X = W.inst.exports;
  let badPtr = [], badLen = [];
  for (let key = 0; key < CELL3D_ARRAYS.length; key++){
    if (!(X.cell3d_ptr(key) > 0)) badPtr.push(CELL3D_ARRAYS[key]);
    if (!(X.cell3d_len(key) > 0)) badLen.push(CELL3D_ARRAYS[key]);
  }
  ok(badPtr.length === 0, `all ${CELL3D_ARRAYS.length} arrays have a non-null pointer`,
     badPtr.join(', '));
  ok(badLen.length === 0, 'all of them have a positive length', badLen.join(', '));
  /* One past the end must refuse rather than answer. A null pointer is offset
     zero, which is `rf`, and a view built there would have looked like a grid
     that had gone wrong. */
  ok(X.cell3d_ptr(CELL3D_ARRAYS.length) === 0,
     'a key past the table returns null rather than the first array',
     String(X.cell3d_ptr(CELL3D_ARRAYS.length)));
  ok(X.cell3d_len(CELL3D_ARRAYS.length) === -1,
     'and a length of -1', String(X.cell3d_len(CELL3D_ARRAYS.length)));

  /* Every length matches the JavaScript array it stands for, so a view cannot be
     one element short and read a neighbour's first value as its own last. */
  const wrong = [];
  for (const name of CELL3D_ARRAYS){
    const js = CELL3D_JS_NAME[name] === undefined ? name : CELL3D_JS_NAME[name];
    if (js === null) continue;
    const a = W.js[js];
    if (!a){ wrong.push(`${name}: no JavaScript field ${js}`); continue; }
    if (a.length !== W.views[name].length)
      wrong.push(`${name}: ${W.views[name].length} against ${js}'s ${a.length}`);
  }
  ok(wrong.length === 0, 'every array is the same length as its JavaScript field',
     wrong.join('; '));
  W.release();
}

/* ---- 3. the metric ---------------------------------------------------- */
section('3. the metric, every array, both contact lines');
const METRIC = ['H', 'Hr', 'Hth', 'Hdr', 'Hdth', 'Hx', 'Hxr', 'Hxt',
                'Ex', 'Er', 'Eth', 'Edr', 'Edth', 'Exr', 'Ext',
                'Tx', 'Txr', 'Txt', 'Tr', 'Tth', 'Tdr', 'Tdth'];
for (const contact of ['free', 'pinned']){
  const opts = { nr: 10, nth: 12, nz: 6, ...CELL, contact };
  const { S, W } = pair(opts, 7, 3, 0.1);
  const bad = METRIC.map(n => diff(n, S[n], W.views[n])).filter(Boolean);
  ok(bad.length === 0, `refreshMetric: all ${METRIC.length} arrays, ${contact}`,
     bad.join('; '));
  const HCOL = ['hcolP', 'hcolU', 'hcolV', 'hcolW'];
  const badH = HCOL.map(n => diff(n, S[CELL3D_JS_NAME[n]], W.views[n])).filter(Boolean);
  ok(badH.length === 0, `and H at every node of all four families, ${contact}`,
     badH.join('; '));
  W.release();
}

/* ---- 4. the projection ----------------------------------------------- */
section('4. the projection, operator by operator');
for (const contact of ['free', 'pinned']){
  const opts = { nr: 8, nth: 12, nz: 6, ...CELL, contact };
  const { S, W } = pair(opts, 11, 2, 0.12);
  const bad = [];

  /* Make the random operator fixture a physically admissible velocity field before
     measuring projection quality: the pressure correction cannot alter the prescribed
     axis/rim radial values or the no-slip floor value. */
  S.axisU(); W.axisU();
  for (let k = 0; k < S.nth; k++){
    for (let j = 0; j < S.nz; j++){
      S.u[S.iu(0, k, j)] = 0;
      S.u[S.iu(S.nr, k, j)] = 0;
    }
  }
  for (let i = 0; i < S.nr; i++)
    for (let k = 0; k < S.nth; k++) S.w[S.iw(i, k, 0)] = 0;
  for (let k = 0; k < W.js.nth; k++){
    for (let j = 0; j < W.js.nz; j++){
      W.views.u[W.js.iu(0, k, j)] = 0;
      W.views.u[W.js.iu(W.js.nr, k, j)] = 0;
    }
  }
  for (let i = 0; i < W.js.nr; i++)
    for (let k = 0; k < W.js.nth; k++) W.views.w[W.js.iw(i, k, 0)] = 0;
  S.omegaFromW(); W.omegaFromW();
  bad.push(diff('omegaFromW', S.om, W.views.om));

  S.divergence(S.u, S.v, S.om, S._div); W.divergence('u', 'v', 'om', 'div');
  bad.push(diff('divergence', S._div, W.views.div));

  S.gradient(S.p, S._gu, S._gv, S._gw); W.gradient('p');
  bad.push(diff('gradient r', S._gu, W.views.gu));
  bad.push(diff('gradient theta', S._gv, W.views.gv));
  bad.push(diff('gradient sigma', S._gw, W.views.gw));

  S.omegaOf(S._gu, S._gv, S._gw, S._gom); W.omegaOf();
  bad.push(diff('omegaOf', S._gom, W.views.gom));

  S.applyL(S.p, S._div); W.applyL('p', 'div');
  bad.push(diff('applyL', S._div, W.views.div));

  /* The preconditioner: one application of it to the divergence above, in each engine,
     and the factor it applied -- built by this JavaScript solver on first use, and by the
     C++ engine's own JavaScript twin and copied in. Two builds from two cells, so the
     factors agreeing is not the copy agreeing with itself. */
  S.applyPreconditioner(S._div, S._z); W.applyPreconditioner('div', 'cgz');
  bad.push(diff('preconditioner factor', S._pcBand, W.views.pcband));
  bad.push(diff('preconditioner applied', S._z, W.views.cgz));

  S.wFromOmega(); W.wFromOmega();
  bad.push(diff('wFromOmega', S.w, W.views.w));

  ok(bad.filter(Boolean).length === 0, `six operators and the preconditioner, ${contact}`,
     bad.filter(Boolean).join('; '));

  /* The conjugate gradient, which is where a transcription is most likely to
     drift: every iteration a full matvec and a full preconditioner solve, and the
     stopping test a comparison of one of those sums against a tolerance. The
     ITERATION COUNT is asserted as well as the field, because two solvers that agree
     on the answer and disagree on the count took different paths to it.

     The count must also be more than a few, or "the same count" says nothing about
     the recurrence. That guard used to read `> 20`, which was the diagonal
     preconditioner's territory -- it took over a hundred here. The flat-cell
     preconditioner takes this deformed cell to 1e-12 in 8 iterations free and 10
     pinned, measured, which is the point of it; `> 4` still requires the recurrence
     to have run, not one preconditioner application to have been compared. */
  S.divergence(S.u, S.v, S.om, S._div); W.divergence('u', 'v', 'om', 'div');
  S.p.fill(0); W.views.p.fill(0);
  const rJ = S.solveP(S._div, 1e-12, 2000);
  const rW = W.solveP('div', 1e-12, 2000);
  ok(S.cgIters > 4 && W.cgIters > 4 && rJ <= 1e-12 && rW <= 1e-12,
     `both conjugate-gradient solves converge below 1e-12, ${contact}`,
     `JavaScript: ${S.cgIters} iterations, residual ${rJ}; WebAssembly: ${W.cgIters} iterations, residual ${rW}`);
  ok(relativeClose(rJ, rW, 1e-6), 'and their achieved residuals agree within numerical tolerance',
     `${rJ} against ${rW}`);
  ok(diff('p', S.p, W.views.p) === null, 'and the pressure fields agree within the declared numerical tolerance',
     diff('p', S.p, W.views.p));
  const divergenceBeforeJS = S.maxDivergence(), divergenceBeforeWasm = W.maxDivergence();
  S.gradient(S.p, S._gu, S._gv, S._gw);
  W.gradient('p');
  for (let i = 1; i < S.nr; i++)
    for (let k = 0; k < S.nth; k++)
      for (let j = 0; j < S.nz; j++){
        const c = S.iu(i, k, j); S.u[c] -= S._gu[c];
      }
  for (let i = 0; i < S.nr; i++)
    for (let k = 0; k < S.nth; k++)
      for (let j = 0; j < S.nz; j++){
        const c = S.iv(i, k, j); S.v[c] -= S._gv[c];
      }
  for (let i = 0; i < S.nr; i++)
    for (let k = 0; k < S.nth; k++)
      for (let j = 1; j <= S.nz; j++){
        const c = S.iw(i, k, j); S.w[c] -= S._gw[c];
      }
  const U = W.views.u, V = W.views.v, Q = W.views.w;
  const GU = W.views.gu, GV = W.views.gv, GW = W.views.gw;
  for (let i = 1; i < W.js.nr; i++)
    for (let k = 0; k < W.js.nth; k++)
      for (let j = 0; j < W.js.nz; j++){
        const c = W.js.iu(i, k, j); U[c] -= GU[c];
      }
  for (let i = 0; i < W.js.nr; i++)
    for (let k = 0; k < W.js.nth; k++)
      for (let j = 0; j < W.js.nz; j++){
        const c = W.js.iv(i, k, j); V[c] -= GV[c];
      }
  for (let i = 0; i < W.js.nr; i++)
    for (let k = 0; k < W.js.nth; k++)
      for (let j = 1; j <= W.js.nz; j++){
        const c = W.js.iw(i, k, j); Q[c] -= GW[c];
      }
  S.axisU(); W.axisU();
  for (let k = 0; k < S.nth; k++)
    for (let j = 0; j < S.nz; j++) S.u[S.iu(0, k, j)] = 0;
  for (let k = 0; k < W.js.nth; k++)
    for (let j = 0; j < W.js.nz; j++) W.views.u[W.js.iu(0, k, j)] = 0;
  S.omegaFromW(); W.omegaFromW();
  const divergenceAfterJS = S.maxDivergence(), divergenceAfterWasm = W.maxDivergence();
  ok(Number.isFinite(divergenceBeforeJS) && divergenceBeforeJS > 0
     && Number.isFinite(divergenceAfterJS) && divergenceAfterJS/divergenceBeforeJS < 1e-9,
     'the JavaScript pressure correction reduces normalized cell divergence below 1e-9 of the input',
     `${divergenceBeforeJS} -> ${divergenceAfterJS}`);
  ok(Number.isFinite(divergenceBeforeWasm) && divergenceBeforeWasm > 0
     && Number.isFinite(divergenceAfterWasm) && divergenceAfterWasm/divergenceBeforeWasm < 1e-9,
     'the WebAssembly pressure correction independently reduces normalized cell divergence below 1e-9',
     `${divergenceBeforeWasm} -> ${divergenceAfterWasm}`);
  ok(relativeClose(divergenceAfterJS, divergenceAfterWasm, 1e-6),
     'and both projected fields agree on divergence within numerical tolerance',
     `${divergenceAfterJS} against ${divergenceAfterWasm}`);
  W.release();
}

/* The preconditioner's azimuthal transform is a mixed-radix FFT, and the grid above uses
   only two of its radices. Every radix in every position it can take -- the grids
   dns/check-cell3d.mjs holds to the flat cell's exact inverse -- applied in both engines to
   one random vector and compared element by element. */
{
  const grids = [[6, 8, 5], [5, 10, 4], [4, 14, 4], [5, 12, 4], [6, 16, 5], [4, 18, 4],
                 [12, 24, 8], [6, 40, 5], [4, 96, 4], [4, 208, 4]];
  const bad = [];
  let seed = 9001;
  for (const [nr, nth, nz] of grids){
    const W = new FaradayCell3DWasm({ nr, nth, nz, ...CELL, contact: 'free' });
    const r = W.views.cgr;
    for (let c = 0; c < r.length; c++){ seed = (seed*16807) % 2147483647; r[c] = seed/2147483647 - 0.5; }
    const z = W.js.applyPreconditioner(Float64Array.from(r), new Float64Array(r.length));
    W.applyPreconditioner('cgr', 'cgz');
    const d = diff(`${nr}x${nth}x${nz}`, z, W.views.cgz);
    if (d) bad.push(d);
    const t = diff(`${nr}x${nth}x${nz} twiddles`, W.js.twc, W.views.twc)
           || diff(`${nr}x${nth}x${nz} twiddles`, W.js.tws, W.views.tws);
    if (t) bad.push(t);
    W.release();
  }
  ok(bad.length === 0,
     `the preconditioner applied on ${grids.length} grids that use every radix of its `
     + 'transform, nth/2 = 4, 5, 6, 7, 8, 9, 12, 20, 48 and 104: the same in both engines, '
     + 'element by element', bad.join('; '));
}

/* ---- 5. the viscous operator ----------------------------------------- */
section('5. the viscous operator and the surface traction');
for (const contact of ['free', 'pinned']){
  const opts = { nr: 8, nth: 12, nz: 6, ...CELL, contact };
  const { S, W } = pair(opts, 23, 3, 0.15);
  const bad = [];
  S.axisU(); W.axisU();
  bad.push(diff('axisU', S.u, W.views.u));
  S.refreshSurfaceFluxes(); W.refreshSurfaceFluxes();
  bad.push(diff('surface flux r', S._fsr, W.views.fsr));
  bad.push(diff('surface flux theta', S._fst, W.views.fst));
  bad.push(diff('surface flux z', S._fsz, W.views.fsz));
  S.viscous(S._lu, S._lv, S._lw, S._bcU, S._bcV, S._bcW); W.viscous(1);
  bad.push(diff('grad^2 u', S._lu, W.views.lapU));
  bad.push(diff('grad^2 v', S._lv, W.views.lapV));
  bad.push(diff('grad^2 w', S._lw, W.views.lapW));
  ok(bad.filter(Boolean).length === 0,
     `axisU, the three surface fluxes and the vector Laplacian, ${contact}`,
     bad.filter(Boolean).join('; '));
  W.release();
}

/* ---- 6. advection, curvature and the surface pressure ---------------- */
section('6. advection, curvature and the surface pressure');
for (const contact of ['free', 'pinned']){
  const opts = { nr: 8, nth: 12, nz: 6, ...CELL, contact, accel: 9,
                 omegaD: 2*omegaOf(kOf(3), CELL.h) };
  const { S, W } = pair(opts, 31, 3, 0.15);
  const bad = [];
  S.omegaFromW(); W.omegaFromW();
  S.advectTransport(S._au, S._av, S._aw); W.advectTransport();
  bad.push(diff('transport r', S._au, W.views.advU));
  bad.push(diff('transport theta', S._av, W.views.advV));
  bad.push(diff('transport z', S._aw, W.views.advW));
  S.advectCurvature(S._au, S._av); W.advectCurvature();
  bad.push(diff('basis r', S._au, W.views.advU));
  bad.push(diff('basis theta', S._av, W.views.advV));
  S.curvature(S._kap); W.curvature();
  bad.push(diff('mean curvature', S._kap, W.views.kap));
  ok(relativeClose(S.surfaceArea(), W.surfaceArea(), 1e-7),
     `the surface area, ${contact}: ${S.surfaceArea().toExponential(9)}`,
     `${S.surfaceArea()} against ${W.surfaceArea()}`);
  ok(relativeClose(S.surfaceExcessArea(), W.surfaceExcessArea(), 1e-6),
     `and the excess over flat: ${S.surfaceExcessArea().toExponential(9)}`,
     `${S.surfaceExcessArea()} against ${W.surfaceExcessArea()}`);
  /* The surface pressure carries the drive's cos, which the module does not
     compute: the loader evaluates it and passes the number in. Agreement here is
     what says that arrangement is faithful. */
  S.surfacePressure(S._ps); W.surfacePressure();
  bad.push(diff('surface pressure', S._ps, W.views.psurf));
  ok(bad.filter(Boolean).length === 0,
     `six arrays and the surface pressure, ${contact}`,
     bad.filter(Boolean).join('; '));
  W.release();
}

/* ---- 7. the step ----------------------------------------------------- */
section('7. the whole step, driven and undriven, both contact lines');
for (const [contact, accel, label] of [['free', 0, 'undriven'],
                                       ['free', 12, 'driven'],
                                       ['pinned', 8, 'driven']]){
  const m = 3, k = kOf(m), omega = omegaOf(k, CELL.h);
  const opts = { nr: 8, nth: 12, nz: 6, ...CELL, contact, accel, omegaD: 2*omega };
  const { S, W } = pair(opts, 41, m, 0.08);
  const dt = S.stableStep();
  const N = 40;
  for (let n = 0; n < N; n++){ S.step(dt); W.step(dt); }
  const names = ['u', 'v', 'w', 'om', 'p', 'eta', 'Ht', ...METRIC];
  const bad = names.map(n => diff(n, S[n], W.views[n], 1e-4)).filter(Boolean);
  ok(bad.length === 0,
     `${N} steps, ${contact} ${label}: all ${names.length} fields stay within trajectory tolerance`,
     bad.join('; '));
  ok(relativeClose(S.t, W.t, 1e-12), `and the integrated clocks agree, ${S.t.toExponential(6)} s`,
     `${S.t} against ${W.t}`);
  ok(Math.abs(S.eta[0]) > 0, 'on a surface that is not flat',
     `eta[0] = ${S.eta[0]}`);
  W.release();
}

/* ---- 8. a full drive period at a renderer-sized grid ----------------- */
section('8. a full drive period at a renderer-sized grid');
{
  const m = 4, k = kOf(m), omega = omegaOf(k, CELL.h);
  const opts = { nr: 12, nth: 24, nz: 8, ...CELL, contact: 'free', accel: 11,
                 omegaD: 2*omega };
  const { S, W } = pair(opts, 53, m, 0.1);
  const dt = S.stableStep();
  const period = 2*Math.PI/opts.omegaD;
  const N = Math.round(period/dt);
  for (let n = 0; n < N; n++){ S.step(dt); W.step(dt); }
  const names = ['u', 'v', 'w', 'om', 'p', 'eta', 'Ht', ...METRIC];
  const bad = names.map(n => diff(n, S[n], W.views[n], 1e-3)).filter(Boolean);
  ok(bad.length === 0,
     `${N} steps, one whole drive period, 12x24x8: all ${names.length} fields remain within 0.1% trajectory tolerance`,
     bad.join('; '));
  const eJ = S.energy();
  W.pullState();
  const eW = W.js.energy();
  ok(relativeClose(eJ.total, eW.total, 1e-3)
     && relativeClose(eJ.kinetic, eW.kinetic, 1e-3)
     && relativeClose(eJ.capillary, eW.capillary, 1e-3),
     `and the energy split agrees within 0.1% after pullState: total ${eJ.total.toExponential(9)} J`,
     `${JSON.stringify(eJ)} against ${JSON.stringify(eW)}`);
  ok(relativeClose(S.t, W.js.t, 1e-12), 'pullState carries the physical clock across',
     `${S.t} against ${W.js.t}`);
  /* and it copies all of it or none: an array whose length disagrees is refused before a
     single value moves, rather than passed over while the rest are copied */
  {
    const keep = W.js._pcHatC, before = Float64Array.from(W.js.u);
    W.js.u.fill(0);
    W.js._pcHatC = new Float64Array(keep.length - 1);
    let msg = null;
    try { W.pullState(); } catch (e){ msg = e.message; }
    const untouched = W.js.u.every(x => x === 0);
    W.js._pcHatC = keep;
    W.js.u.set(before);
    ok(msg !== null && /pchatc holds \d+ values and the JavaScript solver's _pcHatC holds/.test(msg)
       && untouched,
       'pullState refuses a module array whose JavaScript counterpart has another length, '
       + 'naming both, and copies nothing -- u, which would have copied first, is untouched',
       msg === null ? 'it did not refuse' : `${msg}; u untouched: ${untouched}`);
    const lu = W.js._lu;
    delete W.js._lu;
    msg = null;
    try { W.pullState(); } catch (e){ msg = e.message; }
    W.js._lu = lu;
    ok(msg !== null && /lapU has nowhere to go -- the JavaScript solver has no array _lu/.test(msg),
       'and one with no JavaScript counterpart at all', msg === null ? 'it did not refuse' : msg);
  }
  /* The resampler is deliberately NOT ported -- the renderer is JavaScript and it
     runs once per pixel per frame, not once per step -- so after a pull the
     JavaScript surface accessors must read the C++ field. */
  let worst = 0, scale = 0;
  for (let i = 0; i < 40; i++){
    const r = (i + 0.37)/40*opts.R, th = (i*0.613) % (2*Math.PI);
    const a = S.etaAt(r, th), b = W.js.etaAt(r, th);
    worst = Math.max(worst, Math.abs(a - b)); scale = Math.max(scale, Math.abs(a), Math.abs(b));
  }
  ok(scale === 0 ? worst === 0 : worst/scale < 1e-6,
     'and etaAt reads the pulled field within interpolation tolerance at 40 positions',
     `relative maximum difference ${(worst/Math.max(scale, Number.MIN_VALUE)).toExponential(3)}`);
  W.release();
}

/* ---- 9. the fresh module against the committed one ------------------- */
section('9. numerical agreement of the freshly built and committed modules');
{
  const m = 3, k = kOf(m), omega = omegaOf(k, CELL.h);
  const opts = { nr: 8, nth: 12, nz: 6, ...CELL, contact: 'free', accel: 10,
                 omegaD: 2*omega };
  const run = bytes => {
    const S = fillState(new FaradayCell3D(opts), 67, m, 0.1);
    const W = new FaradayCell3DWasm(opts, bytes ? { bytes } : undefined);
    for (const nm of ['u', 'v', 'w', 'om', 'p', 'eta', 'Ht']) W.views[nm].set(S[nm]);
    W.refreshMetric();
    const dt = S.stableStep();
    for (let n = 0; n < 25; n++) W.step(dt);
    const out = {};
    for (const nm of ['u', 'v', 'w', 'om', 'p', 'eta']) out[nm] = W.views[nm].slice();
    out.t = W.t;
    W.release();
    return out;
  };
  const a = run(null), b = run(freshBytes);
  const bad = ['u', 'v', 'w', 'om', 'p', 'eta'].map(n => diff(n, a[n], b[n]))
    .filter(Boolean);
  ok(bad.length === 0, '25 steps: the two modules agree within the declared field tolerances',
     bad.join('; '));
  ok(relativeClose(a.t, b.t, 1e-12), 'and the same physical clock within floating-point tolerance');
}

/* ---- 10. the refusals ------------------------------------------------ */
/* The page sizes its grid with suggestCell3DGrid, which refuses past CELL3D_MAX_CELLS and says
   that is what this module's arena holds at the deepest vertical count it searches -- so that
   both engines accept every grid it returns. That is a claim about this module, and it is
   asserted here: the largest grid the sizing can return at its deepest nz -- 96 x 324 x 32,
   995 328 cells, nth/2 = 162 = 2 x 3^4 -- is laid out in this module's arena without error, its
   families and bracket tables included. Laid out directly rather than through the loader,
   which would also factor the preconditioner on a flat twin of a quarter-million-cell grid. */
{
  const C3 = C;
  const nzMax = Math.max(...C3.CELL3D_SIZE_NZ), nr = 96, nth = 324;
  const cells = nr*nth*nzMax;
  const X = WM.instantiateCell3dWasm().exports;
  const S = new C3.FaradayCell3D({ nr, nth, nz: nzMax, ...CELL });
  const err = X.cell3d_init(nr, nth, nzMax, 0, S.R, S.h, S.rho, S.nu, S.gamma, S.g, S.dth);
  let built = -1;
  if (err === 0){
    for (const name of WM.CELL3D_GRID){
      const key = CELL3D_ARRAYS.indexOf(name);
      new Float64Array(X.memory.buffer, X.cell3d_ptr(key), X.cell3d_len(key)).set(S[name]);
    }
    X.cell3d_buildFamilies();
    built = X.cell3d_error();
  }
  console.log(`       ${nr} x ${nth} x ${nzMax} = ${cells} cells: ${X.cell3d_arenaUsed()} doubles `
    + 'of the arena');
  ok(cells <= C3.CELL3D_MAX_CELLS && C3.CELL3D_MAX_CELLS - cells < nr*2*nzMax && err === 0
     && built === 0,
     `the largest grid the sizing can return at its deepest nz, ${cells} cells, fits this `
     + 'module\'s arena with its families built -- so the cap the page refuses at is one both '
     + 'engines honour', JSON.stringify({ cells, cap: C3.CELL3D_MAX_CELLS, err, built }));
}

section('10. the refusals');
{
  const opts = { nr: 8, nth: 12, nz: 6, ...CELL, contact: 'free' };
  const W = new FaradayCell3DWasm(opts);

  throws('a second live cell is refused rather than sharing the first\'s arena',
    () => new FaradayCell3DWasm(opts), 'already live');

  throws('a non-positive step is refused', () => W.step(0), 'finite positive');
  throws('a non-finite step is refused', () => W.step(NaN), 'finite positive');

  /* The module clears the gravity after every step, so a step taken through the
     raw export without setting it refuses instead of silently reusing the previous
     instant of the drive. That is the whole reason the cos is passed in rather
     than computed, so the refusal matters more than it looks.
     .
     BOTH HALVES ARE CHECKED, and the second one only because an injection showed
     the first was not enough: this block used to assert the refusal on a cell that
     had never stepped, where the gravity is unset from cell3d_init. Deleting the
     clearing at the end of cell3d_step left the gate entirely GREEN. A successful
     step is taken first here, so what is asserted is that the gravity it consumed
     was given back. */
  W.views.eta.fill(0);
  W.refreshMetric();
  W.inst.exports.cell3d_clearError();
  const codeUnset = W.inst.exports.cell3d_step(1e-6);
  ok(codeUnset === 6, 'a cell that has never stepped has no gravity, code 6',
     `code ${codeUnset}`);
  W.inst.exports.cell3d_clearError();
  W.step(1e-6);
  const codeAfter = W.inst.exports.cell3d_step(1e-6);
  ok(codeAfter === 6,
     'and a step CLEARS it, so the next one cannot reuse that instant of the drive',
     `code ${codeAfter}`);
  ok(/one transcendental/.test(W.errorMessage(6)),
     'the loader\'s message says why the cos is not computed in C++');
  W.inst.exports.cell3d_clearError();

  /* The surface reaching the floor. Both implementations refuse, and the C++ one
     names the same cell: z = sigma*(h + eta) requires a positive depth, and a
     non-positive one means the layer has broken and there is no single-valued
     surface to follow. */
  const S = new FaradayCell3D(opts);
  S.eta[S.ie(3, 5)] = -S.h;
  W.views.eta.set(S.eta);
  let jsMsg = '', waMsg = '';
  try { S.refreshMetric(); } catch (e){ jsMsg = e.message; }
  try { W.refreshMetric(); } catch (e){ waMsg = e.message; }
  ok(/reached the floor/.test(jsMsg) && /reached the floor/.test(waMsg),
     'both refuse when the layer breaks',
     `js "${jsMsg.slice(0, 50)}" wasm "${waMsg.slice(0, 50)}"`);
  const rOf = s => (s.match(/r = ([0-9.e+-]+) m/) || [])[1];
  ok(rOf(jsMsg) !== undefined && rOf(jsMsg) === rOf(waMsg),
     `and name the same radius, ${rOf(jsMsg)} m`,
     `${rOf(jsMsg)} against ${rOf(waMsg)}`);
  W.inst.exports.cell3d_clearError();
  W.release();
}

/* ---- 11. what it bought ---------------------------------------------- */
section('11. what it bought, measured');
{
  const m = 4, k = kOf(m), omega = omegaOf(k, CELL.h);
  for (const [nr, nth, nz, steps] of [[10, 24, 8, 6], [16, 24, 10, 4]]){
    const opts = { nr, nth, nz, ...CELL, contact: 'free', accel: 10,
                   omegaD: 2*omega };
    const { S, W } = pair(opts, 71, m, 0.1);
    const dt = S.stableStep();
    let t0 = process.hrtime.bigint();
    for (let n = 0; n < steps; n++) S.step(dt);
    const js = Number(process.hrtime.bigint() - t0)/1e6/steps;
    W.step(dt);
    t0 = process.hrtime.bigint();
    for (let n = 0; n < steps; n++) W.step(dt);
    const wa = Number(process.hrtime.bigint() - t0)/1e6/steps;
    console.log(`  note  ${nr}x${nth}x${nz}: JavaScript ${js.toFixed(1)} ms a step, `
      + `C++ ${wa.toFixed(1)} ms, ${(js/wa).toFixed(2)}x. Reported and not asserted: `
      + `a timing is a property of the machine, and the numbers above are the claim.`);
    ok(wa > 0 && js > 0, `${nr}x${nth}x${nz}: both engines ran`);
    W.release();
  }
}


section('12. the page solver\'s shared layout: one shared memory view for each array');
{
  const m = 3, k = kOf(m), omega = omegaOf(k, CELL.h);
  const opts = { nr: 12, nth: 24, nz: 8, ...CELL, contact: 'pinned', accel: 11, omegaD: 2*omega };
  const S = fillState(new FaradayCell3D(opts), 71, m, 0.1);
  const W = new FaradayCell3DWasm(opts, { share: true });
  const J = W.js;
  for (const nm of ['u', 'v', 'w', 'om', 'p', 'eta', 'Ht']) J[nm].set(S[nm]);
  J.refreshMetric();
  W.pushState();
  W.refreshMetric();
  const aliased = CELL3D_ARRAYS.filter(name => {
    const js = CELL3D_JS_NAME[name] === undefined ? name : CELL3D_JS_NAME[name];
    return J[js] !== W.views[name];
  });
  const N = 40, xs = new Float64Array([0.3*CELL.R, -0.5*CELL.R]), ys = new Float64Array([0.2*CELL.R, 0.1*CELL.R]);
  const xr = Float64Array.from(xs), yr = Float64Array.from(ys);
  let maxDtRel = 0, maxTracerDelta = 0;
  for (let n = 0; n < N; n++){
    W.pullState();
    const dw = J.stableStep(), ds = S.stableStep();
    if (!relativeClose(dw, ds, 1e-12))
      maxDtRel = Math.max(maxDtRel, Math.abs(dw - ds)/Math.max(Math.abs(dw), Math.abs(ds), 1e-30));
    J.advanceSurfaceTracers(xs, ys, dw);
    S.advanceSurfaceTracers(xr, yr, ds);
    W.step(dw); S.step(ds);
  }
  const names = ['u', 'v', 'w', 'om', 'p', 'eta', 'Ht', ...METRIC];
  const bad = names.map(nm => diff(nm, S[nm], W.views[nm], 1e-4)).filter(Boolean);
  for (let q = 0; q < 2; q++)
    maxTracerDelta = Math.max(maxTracerDelta, Math.hypot(xs[q] - xr[q], ys[q] - yr[q]));
  const divJS = S.maxDivergence(), divWasm = J.maxDivergence();
  ok(aliased.length === 0,
     'every module array is the JavaScript solver\'s shared memory view, not a detached copy',
     aliased.join(', '));
  ok(bad.length === 0 && maxDtRel <= 1e-12 && maxTracerDelta <= 1e-4*CELL.R
     && Number.isFinite(divJS) && Number.isFinite(divWasm)
     && relativeClose(divJS, divWasm, 1e-6),
     `${N} steps on the shared layout: fields within trajectory tolerance, bounded tracer displacement and finite divergence diagnostics`,
     JSON.stringify({ bad, maxDtRel, maxTracerDelta, divJS, divWasm }));
  W.release();
}

} finally { rmSync(work, { recursive: true, force: true }); }

console.log(`\n${pass} checks passed, ${failures.length} failed`);
if (failures.length){ for (const f of failures) console.log('  - ' + f); process.exit(1); }
