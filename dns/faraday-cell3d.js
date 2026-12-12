'use strict';

const CELL3D_G0 = 9.80665;

function requireFinitePositive(v, name){
  if (typeof v !== 'number' || !Number.isFinite(v) || !(v > 0)) throw new TypeError(
    `${name} = ${v}: a finite positive number is required.`);
  return v;
}
function requireFinite(v, name){
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new TypeError(
    `${name} = ${v}: a finite number is required.`);
  return v;
}

const TH_NODE = new Int8Array([-2, -1, 1, 2]);

/* Derivatives of the Lagrange interpolant through nodes, evaluated at x.
   The same loop and summation order is used in faraday_cell3d.cpp. */
function lagrangeDerivativeWeights(nodes, x, order){
  const n = nodes.length, weights = new Float64Array(n);
  if (order !== 1 && order !== 2) throw new RangeError('Lagrange derivative order must be 1 or 2.');
  for (let j = 0; j < n; j++){
    let den = 1;
    for (let m = 0; m < n; m++) if (m !== j) den *= nodes[j] - nodes[m];
    let num = 0;
    if (order === 1){
      for (let ell = 0; ell < n; ell++) if (ell !== j){
        let p = 1;
        for (let q = 0; q < n; q++) if (q !== j && q !== ell) p *= x - nodes[q];
        num += p;
      }
    } else {
      for (let ell = 0; ell < n; ell++) if (ell !== j)
        for (let m = ell + 1; m < n; m++) if (m !== j){
          let p = 1;
          for (let q = 0; q < n; q++)
            if (q !== j && q !== ell && q !== m) p *= x - nodes[q];
          num += 2*p;
        }
    }
    weights[j] = num/den;
  }
  return weights;
}

function polyDerivAt(xs, ys, n, x){
  let d = 0;
  for (let j = 0; j < n; j++){
    let den = 1;
    for (let m = 0; m < n; m++) if (m !== j) den *= xs[j] - xs[m];
    let num = 0;
    for (let i = 0; i < n; i++){
      if (i === j) continue;
      let prod = 1;
      for (let m = 0; m < n; m++) if (m !== j && m !== i) prod *= x - xs[m];
      num += prod;
    }
    d += ys[j]*num/den;
  }
  return d;
}

const GRADE = (function(){
  if (typeof require === 'function') return require('./faraday-disc.js');
  if (typeof globalThis !== 'undefined' && globalThis.FARADAY_DISC)
    return globalThis.FARADAY_DISC;
  throw new Error(
    'faraday-cell3d: the graded grid maps live in dns/faraday-disc.js. Load it '
    + 'before this file, or require it under node.');
})();

function cell3dFftFactors(L){
  const f = [];
  let n = L;
  while (n % 4 === 0){ f.push(4); n /= 4; }
  while (n % 2 === 0){ f.push(2); n /= 2; }
  for (let p = 3; n > 1; p += 2) while (n % p === 0){ f.push(p); n /= p; }
  return f;
}

function cell3dFft(xr, xi, yr, yi, L, nb, fac, C, S, sign, ar, ai){
  let n = L, s = 1;
  for (let f = 0; f < fac.length; f++){
    const p = fac[f], m = n/p, step = L/n, ist = s*m*nb, ost = s*nb, sub = L/p;
    for (let pp = 0; pp < m; pp++)
      for (let q = 0; q < s; q++){
        const ib = (q + s*pp)*nb, ob = (q + s*p*pp)*nb;
        if (p === 2){
          const tix = 2*pp*step, wr = C[tix], wi = sign*S[tix];
          for (let b = 0; b < nb; b++){
            const a0r = xr[ib + b], a0i = xi[ib + b];
            const a1r = xr[ib + ist + b], a1i = xi[ib + ist + b];
            yr[ob + b] = a0r + a1r; yi[ob + b] = a0i + a1i;
            const dr = a0r - a1r, di = a0i - a1i;
            if (pp === 0){ yr[ob + ost + b] = dr; yi[ob + ost + b] = di; }
            else { yr[ob + ost + b] = dr*wr - di*wi; yi[ob + ost + b] = dr*wi + di*wr; }
          }
        } else if (p === 4){
          const t1 = 2*pp*step, t2 = 4*pp*step, t3 = 6*pp*step;
          const w1r = C[t1], w1i = sign*S[t1], w2r = C[t2], w2i = sign*S[t2];
          const w3r = C[t3], w3i = sign*S[t3];
          for (let b = 0; b < nb; b++){
            const a0r = xr[ib + b], a0i = xi[ib + b];
            const a1r = xr[ib + ist + b], a1i = xi[ib + ist + b];
            const a2r = xr[ib + 2*ist + b], a2i = xi[ib + 2*ist + b];
            const a3r = xr[ib + 3*ist + b], a3i = xi[ib + 3*ist + b];
            const s0r = a0r + a2r, s0i = a0i + a2i, d0r = a0r - a2r, d0i = a0i - a2i;
            const s1r = a1r + a3r, s1i = a1i + a3i, d1r = a1r - a3r, d1i = a1i - a3i;

            const qr = sign < 0 ? d1i : -d1i, qi = sign < 0 ? -d1r : d1r;
            const y1r = d0r + qr, y1i = d0i + qi;
            const y2r = s0r - s1r, y2i = s0i - s1i;
            const y3r = d0r - qr, y3i = d0i - qi;
            yr[ob + b] = s0r + s1r; yi[ob + b] = s0i + s1i;
            if (pp === 0){
              yr[ob + ost + b] = y1r; yi[ob + ost + b] = y1i;
              yr[ob + 2*ost + b] = y2r; yi[ob + 2*ost + b] = y2i;
              yr[ob + 3*ost + b] = y3r; yi[ob + 3*ost + b] = y3i;
            } else {
              yr[ob + ost + b] = y1r*w1r - y1i*w1i; yi[ob + ost + b] = y1r*w1i + y1i*w1r;
              yr[ob + 2*ost + b] = y2r*w2r - y2i*w2i; yi[ob + 2*ost + b] = y2r*w2i + y2i*w2r;
              yr[ob + 3*ost + b] = y3r*w3r - y3i*w3i; yi[ob + 3*ost + b] = y3r*w3i + y3i*w3r;
            }
          }
        } else {
          for (let t = 0; t < p; t++){
            for (let b = 0; b < nb; b++){ ar[b] = xr[ib + b]; ai[b] = xi[ib + b]; }
            for (let r = 1; r < p; r++){
              const tix = 2*sub*((r*t) % p), wr = C[tix], wi = sign*S[tix], rb = ib + r*ist;
              for (let b = 0; b < nb; b++){
                const xr1 = xr[rb + b], xi1 = xi[rb + b];
                ar[b] += xr1*wr - xi1*wi; ai[b] += xr1*wi + xi1*wr;
              }
            }
            const o = ob + t*ost;
            if (pp === 0 || t === 0)
              for (let b = 0; b < nb; b++){ yr[o + b] = ar[b]; yi[o + b] = ai[b]; }
            else {
              const tix = 2*pp*t*step, wr = C[tix], wi = sign*S[tix];
              for (let b = 0; b < nb; b++){
                yr[o + b] = ar[b]*wr - ai[b]*wi; yi[o + b] = ar[b]*wi + ai[b]*wr;
              }
            }
          }
        }
      }
    n = m; s *= p;
    let tr = xr; xr = yr; yr = tr;
    tr = xi; xi = yi; yi = tr;
  }
  return [xr, xi];
}

function cell3dGridLimits(drMin, dzMin, Hmin, rc0, nth, dth, g, accel, gamma, rho, nu, maxAzimuthalMode){
  const kr2 = 4/(drMin*drMin), kz2 = 4/(dzMin*dzMin);
  const mMax = maxAzimuthalMode === undefined ? (nth >> 1)
    : Math.max(0, Math.min(nth >> 1, Math.floor(maxAzimuthalMode)));
  const ka2 = (mMax*mMax)/(rc0*rc0);
  const kSurf2 = kr2 + ka2, kSurf = Math.sqrt(kSurf2);
  const gEff = g + Math.abs(accel);
  const omegaSurf = Math.sqrt((gEff*kSurf + gamma*kSurf2*kSurf/rho)*Math.tanh(kSurf*Hmin));
  return { capillary: 2/omegaSurf, viscous: 2/(nu*(kr2 + kz2 + ka2)),
           gravity: Math.min(drMin, rc0*dth)/Math.sqrt(gEff*Hmin), kr2, kz2, ka2, maxAzimuthalMode: mMax };
}

const CELL3D_SIZE_NR = [24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256];
const CELL3D_SIZE_NZ = [12, 16, 20, 24, 32];
const CELL3D_SIZE_ZSTRETCH = [2.2, 3.0, 3.8];
const CELL3D_SIZE_RSTRETCH_RIM = [3.0, 3.8, 4.6];
const CELL3D_MAX_CELLS = 1000000;

function cell3dTransformFriendly(nth){
  let n = nth >> 1;
  for (const p of [2, 3, 5, 7]) while (n % p === 0) n /= p;
  return n === 1;
}

function suggestCell3DGrid(o){
  if (o.m !== undefined || o.k !== undefined) throw new TypeError(
    'suggestCell3DGrid: the modes to carry are given as modes: [{ m, k }, ...], not as m and k.');
  if (!(Array.isArray(o.modes) && o.modes.length > 0)) throw new RangeError(
    'suggestCell3DGrid: modes must list at least one { m, k } the grid has to carry.');
  const modes = o.modes.map((md, q) => {
    if (!(md && Number.isInteger(md.m) && md.m >= 0)) throw new RangeError(
      `suggestCell3DGrid: modes[${q}].m = ${md && md.m} is not a non-negative azimuthal order.`);
    return { m: md.m, k: requireFinitePositive(md.k, `modes[${q}].k`) };
  });
  let kMax = 0;
  for (const md of modes) if (md.k > kMax) kMax = md.k;
  const R = requireFinitePositive(o.R, 'R');
  const h = requireFinitePositive(o.h, 'h'), rho = requireFinitePositive(o.rho, 'rho');
  const nu = requireFinitePositive(o.nu, 'nu'), gamma = requireFinitePositive(o.gamma, 'gamma');
  const g = o.g === undefined ? CELL3D_G0 : requireFinite(o.g, 'g');
  if (g < 0) throw new RangeError('g must be non-negative.');
  const accel = o.accel === undefined ? 0 : requireFinite(o.accel, 'accel');
  const omegaResponse = requireFinitePositive(o.omegaResponse, 'omegaResponse');
  const omegaDrive = requireFinitePositive(o.omegaDrive, 'omegaDrive');
  const contact = o.contact === undefined ? 'free' : o.contact;
  if (typeof o.besselJ !== 'function') throw new TypeError(
    'suggestCell3DGrid: besselJ(m, x) is the caller\'s -- the Bessel functions live in '
    + 'faraday/kernel.js, which this solver does not depend on.');
  const errTol = o.errTol === undefined ? 1e-2 : requireFinitePositive(o.errTol, 'errTol');
  const layerCells = o.layerCells === undefined ? 2
    : requireFinitePositive(o.layerCells, 'layerCells');
  const maxCells = o.maxCells === undefined ? CELL3D_MAX_CELLS : o.maxCells;
  const delta = Math.sqrt(2*nu/omegaResponse), period = 2*Math.PI/omegaDrive;
  const zMin = CELL3D_SIZE_NZ[0];
  const tried = [];
  let best = null, closest = null;
  const search = stretchesOf => {
  for (const nr of CELL3D_SIZE_NR){
    if (nr*16*zMin > maxCells) break;
    const perLambdaUniform = (2*Math.PI/kMax)/(R/nr);
    for (const rStretch of stretchesOf(perLambdaUniform)){
    const P = new FaradayCell3D({ nr, nth: 8, nz: 4, R, h, rho, nu, gamma, g, contact,
                                  rStretch, zStretch: 2.2 });

    const amp = 1e-12*R;
    const probes = modes.map(md => {
      for (let i = 0; i < nr; i++){
        const v = amp*o.besselJ(md.m, md.k*P.rc[i]);
        for (let q = 0; q < 8; q++) P.eta[P.ie(i, q)] = v;
      }
      return { md, radial: P.curvature(new Float64Array(nr*8)), eta: Float64Array.from(P.eta) };
    });
    const errAt = nth => {
      const dth = 2*Math.PI/nth;
      let worstErr = -Infinity, worst = null;
      for (const { md, radial, eta } of probes){
        const lam = md.m === 0 ? 0 : 2*(1 - Math.cos(md.m*dth))/(dth*dth);
        let num = 0, den = 0;
        for (let i = 0; i < nr; i++){
          const e = P.ie(i, 0), w = P.rc[i]*P.drc[i];
          const got = radial[e] - lam*eta[e]/(P.rc[i]*P.rc[i]), want = -md.k*md.k*eta[e];
          num += (got - want)*(got - want)*w;
          den += want*want*w;
        }
        const e1 = Math.sqrt(num/den);
        if (!(e1 <= worstErr)){ worstErr = e1; worst = md; }
      }
      return { err: worstErr, worst };
    };
    let nth = null, err = Infinity, worst = null, lastErr = Infinity, lastNth = null, lastWorst = null;
    for (let n = 16; nr*n*zMin <= maxCells; n += 2){
      if (!cell3dTransformFriendly(n)) continue;
      const e = errAt(n);
      lastErr = e.err; lastNth = n; lastWorst = e.worst;
      if (e.err <= errTol){ nth = n; err = e.err; worst = e.worst; break; }
    }
    if (nth === null){
      const rec = { nr, nth: lastNth, rStretch, err: lastErr, worst: lastWorst, surfaceOk: false };
      tried.push(rec);
      if (!closest || (!closest.surfaceOk && rec.err < closest.err)) closest = rec;
      continue;
    }
    let drMin = Infinity;
    for (let i = 0; i < nr; i++) drMin = Math.min(drMin, P.drc[i]);
    for (const nz of CELL3D_SIZE_NZ){
      if (nr*nth*nz > maxCells) break;
      for (const zStretch of CELL3D_SIZE_ZSTRETCH){

        const sf = GRADE.gradeBothEnds(nz, 1, zStretch), dsc = new Float64Array(nz);
        for (let j = 0; j < nz; j++) dsc[j] = sf[j+1] - sf[j];
        let dzMin = Infinity;
        for (let j = 0; j < nz; j++) dzMin = Math.min(dzMin, h*dsc[j]);
        const layers = { floor: delta/(h*dsc[0]), surface: delta/(h*dsc[nz-1]),
                         rim: delta/P.drc[nr-1] };
        const thinnest = Math.min(layers.floor, layers.surface, layers.rim);
        const maxAzimuthalMode = modes.reduce((m, mode) => Math.max(m, mode.m), 0);
        const L = cell3dGridLimits(drMin, dzMin, h, P.rc[0], nth, 2*Math.PI/nth, g, accel,
                                   gamma, rho, nu, maxAzimuthalMode);
        const dt = 0.4*Math.min(L.capillary, L.viscous, L.gravity);
        const cells = nr*nth*nz, stepsPerPeriod = period/dt;
        const rec = { nr, nth, nz, rStretch, zStretch, err, worst, layers, thinnest,
                      layersOk: thinnest >= layerCells, surfaceOk: true, dt, cells,
                      maxAzimuthalMode, stepsPerPeriod, work: cells*stepsPerPeriod };
        tried.push(rec);
        if (rec.layersOk && (!best || rec.work < best.work)) best = rec;
        if (!closest || !closest.surfaceOk || (!closest.layersOk && thinnest > closest.thinnest))
          closest = rec;
      }
    }
    }
  }
  };
  search(perLambdaUniform => [perLambdaUniform > 16 ? 2.2 : perLambdaUniform > 8 ? 1.4 : 0.8]);
  if (!best) search(() => CELL3D_SIZE_RSTRETCH_RIM);
  if (best) return Object.assign({}, best, { modes, errTol, layerCells, maxCells, delta, tried });
  return { unreachable: true, modes, errTol, layerCells, maxCells, delta, closest, tried };
}

function cell3dRadialGrid(nr, R, rs){
  const rf = GRADE.gradeToEnd(nr, R, rs);
  const rc = new Float64Array(nr), drc = new Float64Array(nr);
  const drf = new Float64Array(nr + 1), rx = new Float64Array(nr + 2);
  for (let i = 0; i < nr; i++) rc[i] = 0.5*(rf[i] + rf[i+1]);
  for (let i = 0; i < nr; i++) drc[i] = rf[i+1] - rf[i];
  drf[0] = rc[0];
  for (let i = 1; i < nr; i++) drf[i] = rc[i] - rc[i-1];
  drf[nr] = R - rc[nr-1];
  rx[0] = -rc[0];
  for (let i = 0; i < nr; i++) rx[i+1] = rc[i];
  rx[nr+1] = R;
  return { rf, rc, drc, drf, rx };
}

class FaradayCell3D {
  constructor(o){

    this._options = Object.freeze({ ...o });
    const nr = this.nr = o.nr, nth = this.nth = o.nth, nz = this.nz = o.nz;
    if (!(Number.isInteger(nr) && nr >= 4)) throw new RangeError(
      `nr = ${o.nr}: at least four radial cells are needed for the surface stencil.`);
    if (!(Number.isInteger(nth) && nth >= 8 && nth % 2 === 0)) throw new RangeError(
      `nth = ${o.nth}: an even azimuthal count of at least eight is required. `
      + `Even, because the highest mode the grid carries is nth/2 and an odd count `
      + `leaves that mode without its conjugate; eight, because fewer cannot `
      + `represent the m = 4 patterns this cell shows at its lowest drives.`);
    if (!(Number.isInteger(nz) && nz >= 4)) throw new RangeError(
      `nz = ${o.nz}: at least four vertical cells are needed.`);

    this.R = requireFinitePositive(o.R, 'R');
    this.h = requireFinitePositive(o.h, 'h');
    this.rho = requireFinitePositive(o.rho, 'rho');
    this.nu = requireFinitePositive(o.nu, 'nu');
    this.gamma = requireFinitePositive(o.gamma, 'gamma');
    this.g = o.g === undefined ? CELL3D_G0 : requireFinite(o.g, 'g');
    if (this.g < 0) throw new RangeError('g must be non-negative.');
    this.accel = o.accel === undefined ? 0 : requireFinite(o.accel, 'accel');
    this.omegaD = o.omegaD === undefined ? 0 : requireFinite(o.omegaD, 'omegaD');
    this.maxAzimuthalMode = o.maxAzimuthalMode === undefined ? (nth >> 1) : o.maxAzimuthalMode;
    if (!(Number.isInteger(this.maxAzimuthalMode) && this.maxAzimuthalMode >= 0
          && this.maxAzimuthalMode <= (nth >> 1))) throw new RangeError(
      `maxAzimuthalMode = ${this.maxAzimuthalMode}: it must be an integer from 0 to the grid Nyquist mode ${nth >> 1}.`);
    this._bandPrepared = false;
    this.contact = o.contact === undefined ? 'free' : o.contact;
    if (this.contact !== 'free' && this.contact !== 'pinned') throw new TypeError(
      `contact = ${JSON.stringify(this.contact)}: the contact line is either `
      + `'free' or 'pinned'.`);

    const rs = o.rStretch === undefined ? 2.2 : requireFinite(o.rStretch, 'rStretch');
    const zs = o.zStretch === undefined ? 2.2 : requireFinite(o.zStretch, 'zStretch');
    if (rs < 0 || zs < 0) throw new RangeError(
      `rStretch = ${rs}, zStretch = ${zs}: a negative stretch would cluster cells `
      + `where the gradients are not.`);
    this.rStretch = rs; this.zStretch = zs;

    const RG = cell3dRadialGrid(nr, this.R, rs);
    this.rf = RG.rf;
    this.sf = GRADE.gradeBothEnds(nz, 1, zs);
    this.dth = 2*Math.PI/nth;

    this.rc = RG.rc;
    this.sc = new Float64Array(nz);
    for (let j = 0; j < nz; j++) this.sc[j] = 0.5*(this.sf[j] + this.sf[j+1]);
    this.drc = RG.drc;
    this.dsc = new Float64Array(nz);
    for (let j = 0; j < nz; j++) this.dsc[j] = this.sf[j+1] - this.sf[j];
    this.drf = RG.drf;
    this.dsf = new Float64Array(nz + 1);
    this.dsf[0] = this.sc[0];
    for (let j = 1; j < nz; j++) this.dsf[j] = this.sc[j] - this.sc[j-1];
    this.dsf[nz] = 1 - this.sc[nz-1];

    const NU = (nr + 1)*nth*nz, NV = nr*nth*nz, NW = nr*nth*(nz + 1),
          NP = nr*nth*nz, NE = nr*nth;
    this.NU = NU; this.NV = NV; this.NW = NW; this.NP = NP; this.NE = NE;

    this.t = 0;

    this.u   = new Float64Array(NU);
    this.v   = new Float64Array(NV);
    this.w   = new Float64Array(NW);
    this.om  = new Float64Array(NW);
    this.p   = new Float64Array(NP);
    this.eta = new Float64Array(NE);

    this.H    = new Float64Array(NE);
    this.Hr   = new Float64Array((nr + 1)*nth);
    this.Hth  = new Float64Array(nr*nth);
    this.Hdr  = new Float64Array(NE);
    this.Hdth = new Float64Array(NE);
    this.Ht   = new Float64Array(NE);

    this.Tr   = new Float64Array((nr + 1)*nth);
    this.Tth  = new Float64Array(nr*nth);
    this.Tdr  = new Float64Array(NE);
    this.Tdth = new Float64Array(NE);

    this.Er   = new Float64Array((nr + 1)*nth);
    this.Eth  = new Float64Array(nr*nth);
    this.Edr  = new Float64Array(NE);
    this.Edth = new Float64Array(NE);

    this._r = new Float64Array(NP);
    this._d = new Float64Array(NP);
    this._q = new Float64Array(NP);
    this._sur = new Float64Array(NE);
    this._tv = new Float64Array(2);
    this._sut = new Float64Array(NE);
    this._sux = new Float64Array(NE);
    this._suy = new Float64Array(NE);
    this._cth = new Float64Array(nth);
    this._sth = new Float64Array(nth);
    for (let k = 0; k < nth; k++){
      this._cth[k] = Math.cos((k + 0.5)*this.dth);
      this._sth[k] = Math.sin((k + 0.5)*this.dth);
    }
    this._z = new Float64Array(NP);
    this._div = new Float64Array(NP);
    this._gu = new Float64Array(NU);
    this._gv = new Float64Array(NV);
    this._gw = new Float64Array(NW);
    this._gom = new Float64Array(NW);

    {
      const M = (nth >> 1) + 1, n2 = nr*nz, L = nth >> 1;
      this.twc = new Float64Array(nth);
      this.tws = new Float64Array(nth);
      for (let j = 0; j <= L; j++){
        this.twc[j] = Math.cos(j*this.dth);
        this.tws[j] = Math.sin(j*this.dth);
      }

      this.twc[0] = 1; this.tws[0] = 0;
      this.twc[L] = -1; this.tws[L] = 0;
      if (nth % 4 === 0){ this.twc[nth >> 2] = 0; this.tws[nth >> 2] = 1; }
      for (let j = L + 1; j < nth; j++){
        this.twc[j] = this.twc[nth - j];
        this.tws[j] = -this.tws[nth - j];
      }
      this._pcFactors = cell3dFftFactors(L);
      this._pcBand = new Float64Array(M*n2*(nz + 1));
      this._pcHatC = new Float64Array(M*n2);
      this._pcHatS = new Float64Array(M*n2);
      this._pcXr = new Float64Array(L*nz);
      this._pcXi = new Float64Array(L*nz);
      this._pcYr = new Float64Array(L*nz);
      this._pcYi = new Float64Array(L*nz);
      this._pcAr = new Float64Array(nz);
      this._pcAi = new Float64Array(nz);
      this._pcReady = false;
    }

    this.rx = RG.rx;
    this.Hx = new Float64Array((nr + 2)*nth);

    this.Hxr = new Float64Array((nr + 2)*nth);
    this.Hxt = new Float64Array((nr + 2)*nth);

    this.Ex = new Float64Array((nr + 2)*nth);

    this.Tx  = new Float64Array((nr + 2)*nth);
    this.Txr = new Float64Array((nr + 2)*nth);
    this.Txt = new Float64Array((nr + 2)*nth);
    this.Exr = new Float64Array((nr + 2)*nth);
    this.Ext = new Float64Array((nr + 2)*nth);

    this.cgIters = 0; this.cgResidual = 0;
    this._es = new Float64Array(6);
    this._st = new Float64Array(6);
    this._sg = new Float64Array(9);
    this._sf3 = new Float64Array(3);
    this._sx = new Float64Array(4);
    this._sy = new Float64Array(4);
    this._rx4 = new Float64Array(4);
    this._ry4 = new Float64Array(4);
    this._tx4 = new Float64Array(4);
    this._ty4 = new Float64Array(4);
    /* Reusable packed-real FFT workspaces for the angular Galerkin projection. */
    const nBand = nth >> 1;
    this._bandXR = new Float64Array(nBand); this._bandXI = new Float64Array(nBand);
    this._bandYR = new Float64Array(nBand); this._bandYI = new Float64Array(nBand);
    this._bandAR = new Float64Array(1); this._bandAI = new Float64Array(1);
    this._bandHC = new Float64Array(nBand + 1); this._bandHS = new Float64Array(nBand + 1);
    this._hA = new Float64Array(3);
    this._hB = new Float64Array(3);

    this._fRlo = new Float64Array(nth*(nz + 1));
    this._fRhi = new Float64Array(nth*(nz + 1));
    this._fT = new Float64Array(nth*(nz + 1));
    this._fS = new Float64Array(nz + 2);
    this._kap = new Float64Array(NE);
    this._ps  = new Float64Array(NE);
    this._lu = new Float64Array(NU); this._au = new Float64Array(NU);
    this._lv = new Float64Array(NV); this._av = new Float64Array(NV);
    this._lw = new Float64Array(NW); this._aw = new Float64Array(NW);

    this._bcU = () => 0; this._bcV = () => 0; this._bcW = () => 0;
    this._fsr = new Float64Array(NE);
    this._fst = new Float64Array(NE);
    this._fsz = new Float64Array(NE);

    const rbU = new Float64Array(nr + 2);
    rbU[0] = 0;
    for (let i = 0; i < nr; i++) rbU[i+1] = this.rc[i];
    rbU[nr+1] = this.R;
    const sbW = new Float64Array(nz + 2);
    sbW[0] = 0;
    for (let j = 0; j < nz; j++) sbW[j+1] = this.sc[j];
    sbW[nz+1] = 1;

    this.FAM = {
      p: { idx: (i, k, j) => this.ip(i, k, j), axisSign: +1, thOff: 0.5, stride: nz,
           rn: this.rc, rb: this.rf, rLo: 0, rHi: nr - 1,
           sn: this.sc, sb: this.sf, sLo: 0, sHi: nz - 1 },
      u: { idx: (i, k, j) => this.iu(i, k, j), axisSign: -1, thOff: 0.5, stride: nz,
           rn: this.rf, rb: rbU, rLo: 1, rHi: nr - 1,
           sn: this.sc, sb: this.sf, sLo: 0, sHi: nz - 1 },
      v: { idx: (i, k, j) => this.iv(i, k, j), axisSign: -1, thOff: 0, stride: nz,
           rn: this.rc, rb: this.rf, rLo: 0, rHi: nr - 1,
           sn: this.sc, sb: this.sf, sLo: 0, sHi: nz - 1 },

      w: { idx: (i, k, j) => this.iw(i, k, j), axisSign: +1, thOff: 0.5, stride: nz + 1,
           rn: this.rc, rb: this.rf, rLo: 0, rHi: nr - 1,
           sn: this.sf, sb: sbW, sLo: 1, sHi: nz }
    };

    for (const key of ['p', 'u', 'v', 'w']){
      const fam = this.FAM[key], rn = fam.rn, br = new Int32Array(rn.length);
      for (let a = 0; a < rn.length; a++){
        let b = 0;
        while (b < nr && this.rx[b+1] < rn[a]) b++;
        br[a] = b > nr ? nr : b;
      }
      fam.hBr = br;
      fam.Hcol = new Float64Array(rn.length*nth);
    }

    this._hcolP = this.FAM.p.Hcol; this._hcolU = this.FAM.u.Hcol;
    this._hcolV = this.FAM.v.Hcol; this._hcolW = this.FAM.w.Hcol;
    this.refreshMetric();
  }

  kw(k){ const n = this.nth; return ((k % n) + n) % n; }
  iu(i, k, j){ return (i*this.nth + this.kw(k))*this.nz + j; }
  iv(i, k, j){ return (i*this.nth + this.kw(k))*this.nz + j; }
  iw(i, k, j){ return (i*this.nth + this.kw(k))*(this.nz + 1) + j; }
  ip(i, k, j){ return (i*this.nth + this.kw(k))*this.nz + j; }
  ie(i, k){ return i*this.nth + this.kw(k); }

  refreshSurfaceMetric(){
    const nr = this.nr, nth = this.nth, h = this.h;
    const H = this.H, eta = this.eta;
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const e = this.ie(i, k);
        H[e] = h + eta[e];
        if (!(H[e] > 0)) throw new Error(
          `the free surface has reached the floor: h + eta = ${H[e].toExponential(3)} `
          + `at r = ${this.rc[i].toExponential(3)} m, theta = `
          + `${(k*this.dth).toFixed(3)} rad, t = ${this.t.toExponential(3)} s. The `
          + `surface-following coordinate z = sigma*(h + eta) requires a positive `
          + `depth everywhere; a non-positive one means the layer has broken and `
          + `there is no single-valued surface to follow. Refusing rather than `
          + `continuing with an inverted cell, which would return a field.`);
      }

    for (let k = 0; k < nth; k++){
      this.Hr[0*nth + k] = H[this.ie(0, k)];
      for (let i = 1; i < nr; i++){
        const a = this.drc[i-1], b = this.drc[i];
        const lo = H[this.ie(i-1, k)], hi = H[this.ie(i, k)];

        this.Hr[i*nth + k] = lo + (a/(a + b))*(hi - lo);
      }
      this.Hr[nr*nth + k] = this.contact === 'pinned' ? h : H[this.ie(nr-1, k)];
    }

    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++)
        this.Hth[i*nth + k] = 0.5*(H[this.ie(i, k-1)] + H[this.ie(i, k)]);

    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const e = this.ie(i, k);
        this.Hdr[e] = (this.Hr[(i+1)*nth + this.kw(k)] - this.Hr[i*nth + this.kw(k)])
                      /this.drc[i];
        this.Hdth[e] = (this.Hth[i*nth + this.kw(k+1)] - this.Hth[i*nth + this.kw(k)])
                       /this.dth;
      }

    const half = nth >> 1;
    const free = this.contact === 'free';
    for (let k = 0; k < nth; k++){
      const ka = this.kw(k + half);
      this.Hx[0*nth + k]  =  H[this.ie(0, ka)];
      this.Hxr[0*nth + k] = -this.Hdr[this.ie(0, ka)];
      this.Hxt[0*nth + k] =  this.Hdth[this.ie(0, ka)];
      for (let i = 0; i < nr; i++){
        this.Hx[(i+1)*nth + k]  = H[this.ie(i, k)];
        this.Hxr[(i+1)*nth + k] = this.Hdr[this.ie(i, k)];
        this.Hxt[(i+1)*nth + k] = this.Hdth[this.ie(i, k)];
      }
      this.Hx[(nr+1)*nth + k]  = free ? H[this.ie(nr-1, k)] : h;
      this.Hxr[(nr+1)*nth + k] = free ? 0
        : (h - H[this.ie(nr-1, k)])/this.drf[nr];
      this.Hxt[(nr+1)*nth + k] = free ? this.Hdth[this.ie(nr-1, k)] : 0;
    }

    for (let k = 0; k < nth; k++){
      const ka = this.kw(k + half);
      this.Ex[0*nth + k] = eta[this.ie(0, ka)];
      for (let i = 0; i < nr; i++) this.Ex[(i+1)*nth + k] = eta[this.ie(i, k)];
      this.Ex[(nr+1)*nth + k] = free ? eta[this.ie(nr-1, k)] : 0;
    }

    for (let k = 0; k < nth; k++){
      this.Er[0*nth + k] = eta[this.ie(0, k)];
      for (let i = 1; i < nr; i++){
        const a = this.drc[i-1], b = this.drc[i];
        const lo = eta[this.ie(i-1, k)], hi = eta[this.ie(i, k)];
        this.Er[i*nth + k] = lo + (a/(a + b))*(hi - lo);
      }
      this.Er[nr*nth + k] = free ? eta[this.ie(nr-1, k)] : 0;
    }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++)
        this.Eth[i*nth + k] = 0.5*(eta[this.ie(i, k-1)] + eta[this.ie(i, k)]);
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const e = this.ie(i, k);
        this.Edr[e] = (this.Er[(i+1)*nth + this.kw(k)] - this.Er[i*nth + this.kw(k)])
                      /this.drc[i];
        this.Edth[e] = (this.Eth[i*nth + this.kw(k+1)] - this.Eth[i*nth + this.kw(k)])
                       /this.dth;
      }
    for (let k = 0; k < nth; k++){
      const ka = this.kw(k + half);
      this.Exr[0*nth + k] = -this.Edr[this.ie(0, ka)];
      this.Ext[0*nth + k] =  this.Edth[this.ie(0, ka)];
      for (let i = 0; i < nr; i++){
        this.Exr[(i+1)*nth + k] = this.Edr[this.ie(i, k)];
        this.Ext[(i+1)*nth + k] = this.Edth[this.ie(i, k)];
      }
      this.Exr[(nr+1)*nth + k] = free ? 0
        : (0 - eta[this.ie(nr-1, k)])/this.drf[nr];
      this.Ext[(nr+1)*nth + k] = free ? this.Edth[this.ie(nr-1, k)] : 0;
    }

    const Ht = this.Ht;
    for (let k = 0; k < nth; k++){
      this.Tr[0*nth + k] = Ht[this.ie(0, k)];
      for (let i = 1; i < nr; i++){
        const a = this.drc[i-1], b = this.drc[i];
        const lo = Ht[this.ie(i-1, k)], hi = Ht[this.ie(i, k)];
        this.Tr[i*nth + k] = lo + (a/(a + b))*(hi - lo);
      }
      this.Tr[nr*nth + k] = free ? Ht[this.ie(nr-1, k)] : 0;
    }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++)
        this.Tth[i*nth + k] = 0.5*(Ht[this.ie(i, k-1)] + Ht[this.ie(i, k)]);
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const e = this.ie(i, k);
        this.Tdr[e] = (this.Tr[(i+1)*nth + this.kw(k)] - this.Tr[i*nth + this.kw(k)])
                      /this.drc[i];
        this.Tdth[e] = (this.Tth[i*nth + this.kw(k+1)] - this.Tth[i*nth + this.kw(k)])
                       /this.dth;
      }
    for (let k = 0; k < nth; k++){
      const ka = this.kw(k + half);
      this.Tx[0*nth + k]  =  Ht[this.ie(0, ka)];
      this.Txr[0*nth + k] = -this.Tdr[this.ie(0, ka)];
      this.Txt[0*nth + k] =  this.Tdth[this.ie(0, ka)];
      for (let i = 0; i < nr; i++){
        this.Tx[(i+1)*nth + k]  = Ht[this.ie(i, k)];
        this.Txr[(i+1)*nth + k] = this.Tdr[this.ie(i, k)];
        this.Txt[(i+1)*nth + k] = this.Tdth[this.ie(i, k)];
      }
      this.Tx[(nr+1)*nth + k]  = free ? Ht[this.ie(nr-1, k)] : 0;
      this.Txr[(nr+1)*nth + k] = free ? 0
        : (0 - Ht[this.ie(nr-1, k)])/this.drf[nr];
      this.Txt[(nr+1)*nth + k] = free ? this.Tdth[this.ie(nr-1, k)] : 0;
    }

    return this;
  }

  refreshMetric(){
    this.refreshSurfaceMetric();
    const nth = this.nth;

    for (const key of ['p', 'u', 'v', 'w']){
      const fam = this.FAM[key], rn = fam.rn, Hc = fam.Hcol;
      for (let a = 0; a < rn.length; a++)
        for (let k = 0; k < nth; k++)
          Hc[a*nth + k] = this.HatHBr(fam.hBr[a], rn[a], (k + fam.thOff)*this.dth);
    }
    return this;
  }

  gravity(){ return this.g + this.accel*Math.cos(this.omegaD*this.t); }

  divergence(u, v, om, out){
    const nr = this.nr, nth = this.nth, nz = this.nz, dth = this.dth;
    const rf = this.rf, rc = this.rc, drc = this.drc, dsc = this.dsc;
    const Hr = this.Hr, Hth = this.Hth, nw = nz + 1;
    for (let i = 0; i < nr; i++){
      const rci = rc[i], dr = drc[i], rIn = rf[i], rOut = rf[i+1];
      for (let k = 0; k < nth; k++){
        const kp = k + 1 === nth ? 0 : k + 1;
        const HrIn = Hr[i*nth + k], HrOut = Hr[(i+1)*nth + k];
        const HthIn = Hth[i*nth + k], HthOut = Hth[i*nth + kp];
        const bIn = (i*nth + k)*nz, bOut = ((i+1)*nth + k)*nz, bK = (i*nth + kp)*nz;
        const bW = (i*nth + k)*nw;
        for (let j = 0; j < nz; j++){
          const radial = dth*dsc[j]*(
              rOut*HrOut*u[bOut + j]
            - rIn *HrIn *u[bIn + j]);
          const azim = dr*dsc[j]*(
              HthOut*v[bK + j]
            - HthIn *v[bIn + j]);
          const vert = rci*dr*dth*(
              om[bW + j + 1] - om[bW + j]);
          out[bIn + j] = radial + azim + vert;
        }
      }
    }
    return out;
  }

  gradient(q, gu, gv, gw, surfaceP = null){
    const nr = this.nr, nth = this.nth, nz = this.nz, dth = this.dth;
    const rf = this.rf, rc = this.rc, drc = this.drc, dsc = this.dsc,
          drf = this.drf, dsf = this.dsf;
    gu.fill(0); gv.fill(0); gw.fill(0);
    const Hrm = this.Hr, Hthm = this.Hth, nw = nz + 1;
    for (let i = 0; i < nr; i++){
      const rci = rc[i], dr = drc[i], rIn = rf[i], rOut = rf[i+1];
      for (let k = 0; k < nth; k++){
        const kp = k + 1 === nth ? 0 : k + 1;
        const HrIn = Hrm[i*nth + k], HrOut = Hrm[(i+1)*nth + k];
        const HthIn = Hthm[i*nth + k], HthOut = Hthm[i*nth + kp];
        const bIn = (i*nth + k)*nz, bOut = ((i+1)*nth + k)*nz, bK = (i*nth + kp)*nz;
        const bW = (i*nth + k)*nw;
        for (let j = 0; j < nz; j++){
          const qc = q[bIn + j];
          gu[bOut + j] += qc*dth*dsc[j]*rOut*HrOut;
          gu[bIn  + j] -= qc*dth*dsc[j]*rIn *HrIn;
          gv[bK  + j] += qc*dr*dsc[j]*HthOut;
          gv[bIn + j] -= qc*dr*dsc[j]*HthIn;
          gw[bW + j + 1] += qc*rci*dr*dth;
          gw[bW + j    ] -= qc*rci*dr*dth;
        }
      }
    }

    if (surfaceP !== null){
      if (surfaceP.length !== this.NE) throw new RangeError(
        'surfaceP must contain one pressure value per free-surface cell.');
      for (let i = 0; i < nr; i++)
        for (let k = 0; k < nth; k++)
          gw[(i*nth + k)*nw + nz] -= surfaceP[i*nth + k]*rc[i]*drc[i]*dth;
    }
    const Hdr = this.Hdr, Hdth = this.Hdth, sfa = this.sf;
    for (let i = 0; i < nr; i++){
      const ri = rc[i];
      for (let k = 0; k < nth; k++){
        const e = i*nth + k;
        const cr = -0.25*Hdr[e], ct = -0.25*Hdth[e]/ri;
        const kp = k + 1 === nth ? 0 : k + 1;
        const bIn = (i*nth + k)*nz, bOut = ((i+1)*nth + k)*nz, bK = (i*nth + kp)*nz;
        const bW = (i*nth + k)*nw;
        for (let j = 1; j <= nz; j++){
          const raw = gw[bW + j], s = sfa[j];
          const jm = j - 1, jp = j === nz ? nz - 1 : j;
          const du = cr*s*raw, dv = ct*s*raw;
          gu[bIn + jm] += du; gu[bOut + jm] += du;
          gu[bIn + jp] += du; gu[bOut + jp] += du;
          gv[bIn + jm] += dv; gv[bK + jm] += dv;
          gv[bIn + jp] += dv; gv[bK + jp] += dv;
        }
      }
    }

    const Hm = this.H;
    for (let k = 0; k < nth; k++)
      for (let j = 0; j < nz; j++){
        gu[k*nz + j] = 0;
        gu[(nr*nth + k)*nz + j] = 0;
      }
    for (let i = 1; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const Hf = Hrm[i*nth + k], b = (i*nth + k)*nz;
        for (let j = 0; j < nz; j++)
          gu[b + j] /= -(rf[i]*drf[i]*dth*Hf*dsc[j]);
      }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const Hf = Hthm[i*nth + k], b = (i*nth + k)*nz;
        for (let j = 0; j < nz; j++)
          gv[b + j] /= -(rc[i]*drc[i]*dth*Hf*dsc[j]);
      }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const H = Hm[i*nth + k], b = (i*nth + k)*nw;
        gw[b] = 0;                              // impermeable floor
        for (let j = 1; j <= nz; j++)
          gw[b + j] /= -(rc[i]*drc[i]*dth*H*dsf[j]);
      }
    return [gu, gv, gw];
  }

  applyL(q, out){
    this.gradient(q, this._gu, this._gv, this._gw);
    this.omegaOf(this._gu, this._gv, this._gw, this._gom);
    this.divergence(this._gu, this._gv, this._gom, out);
    return out;
  }

  buildPreconditioner(){
    const nr = this.nr, nth = this.nth, nz = this.nz, NP = this.NP;
    const n2 = nr*nz, bw = nz, W = bw + 1, M = (nth >> 1) + 1;
    const F = new FaradayCell3D(this._options);
    for (const name of ['rf', 'sf', 'rc', 'sc', 'drc', 'dsc', 'drf', 'dsf', 'rx'])
      for (let x = 0; x < this[name].length; x++)
        if (!Object.is(F[name][x], this[name][x])) throw new Error(
          `the flat twin built from this cell's own options has ${name}[${x}] = `
          + `${F[name][x]} against ${this[name][x]}: not the same grid.`);

    const probe = new Float64Array(NP), q = new Float64Array(NP);
    const kP = 1, kM = nth - 1;
    const assemble = space => {
      const T = { c0: new Float64Array(n2*W), cP: new Float64Array(n2*W), cM: new Float64Array(n2*W),
                  up: new Float64Array(n2*W), upP: new Float64Array(n2*W), upM: new Float64Array(n2*W) };
      for (let phase = 0; phase < space; phase++)
        for (let j = 0; j < nz; j++){
          probe.fill(0);
          for (let i = phase; i < nr; i += space) probe[this.ip(i, 0, j)] = 1;
          F.applyL(probe, q);
          for (let i2 = 0; i2 < nr; i2++){
            const near = i2 - phase - Math.round((i2 - phase)/space)*space, i = i2 - near;
            for (let k2 = 0; k2 < nth; k2++)
              for (let j2 = 0; j2 < nz; j2++){
                const val = q[this.ip(i2, k2, j2)];
                if (val === 0) continue;
                if (Math.abs(near) > 1 || i < 0 || i >= nr) throw new Error(
                  `the flat pressure operator couples radial row ${i2} to a probe ${Math.abs(near)} `
                  + `rows away: it reaches past the radial neighbours, so probes ${space} rows apart `
                  + 'overlap and the flat-cell preconditioner would not be its inverse.');
                const src = i*nz + j, dst = i2*nz + j2;
                if (k2 !== 0 && k2 !== kP && k2 !== kM) throw new Error(
                  `the flat pressure operator couples column 0 to column ${k2}: it reaches past `
                  + 'the two neighbouring columns, so its azimuthal Fourier modes do not decouple '
                  + 'and the flat-cell preconditioner would not be its inverse.');
                if (Math.abs(dst - src) > bw) throw new Error(
                  `the flat pressure operator couples cell (${i}, ${j}) to (${i2}, ${j2}): outside `
                  + `the band of half-width ${bw} the per-mode factor is built for.`);
                const lower = dst >= src;
                const at = lower ? dst*W + (dst - src) : src*W + (src - dst);
                const C = k2 === 0 ? (lower ? T.c0 : T.up) : k2 === kP ? (lower ? T.cP : T.upP)
                                                                      : (lower ? T.cM : T.upM);
                C[at] = val;
              }
          }
        }
      return T;
    };
    const A5 = assemble(5), A7 = assemble(7);
    for (const key of ['c0', 'cP', 'cM', 'up', 'upP', 'upM'])
      for (let x = 0; x < n2*W; x++)
        if (!Object.is(A5[key][x], A7[key][x])) throw new Error(
          `the flat pressure operator's ${key}[${x}] is ${A5[key][x]} from probes five rows apart and `
          + `${A7[key][x]} from probes seven rows apart: a coupling past the radial neighbours was `
          + 'attributed to the wrong probe, so the flat-cell preconditioner would not be its inverse.');
    const { c0, cP, cM, up, upP, upM } = A5;
    for (let x = 0; x < n2*W; x++){
      if (!Object.is(cP[x], cM[x]) || !Object.is(upP[x], upM[x])) throw new Error(
        'the flat pressure operator couples a column to its two azimuthal neighbours '
        + 'differently, so it is not symmetric under theta -> -theta; its cos and sin modes '
        + 'would couple and the flat-cell preconditioner would not be its inverse.');
    }

    const B = this._pcBand;
    for (let m = 0; m < M; m++){
      const cs = this.twc[m], base = m*n2*W;
      for (let a = 0; a < n2; a++)
        for (let d = 0; d <= bw && d <= a; d++){
          const lo = -(c0[a*W + d] + (cP[a*W + d] + cM[a*W + d])*cs);
          const hi = -(up[a*W + d] + (upP[a*W + d] + upM[a*W + d])*cs);
          B[base + a*W + d] = d === 0 ? lo : 0.5*(lo + hi);
        }
      for (let a = 0; a < n2; a++){
        const ra = base + a*W;
        for (let d = Math.min(a, bw); d >= 1; d--){
          const b = a - d, rb = base + b*W;
          let sum = B[ra + d];
          for (let p = Math.max(0, a - bw); p < b; p++) sum -= B[ra + (a - p)]*B[rb + (b - p)];
          B[ra + d] = sum/B[rb];
        }
        let sum = B[ra];
        for (let p = Math.max(0, a - bw); p < a; p++){ const l = B[ra + (a - p)]; sum -= l*l; }
        if (!(sum > 0)) throw new Error(
          `the flat-cell pressure operator's mode ${m} has a pivot of ${sum} at cell ${a} of `
          + `${n2}: it is negative definite by construction, so a non-positive pivot of its `
          + 'negation means a cell is decoupled and there is no factor to form.');
        B[ra] = Math.sqrt(sum);
      }
    }
    this._pcReady = true;
    return this;
  }

  applyPreconditioner(r, z){
    if (!this._pcReady) this.buildPreconditioner();
    const nr = this.nr, nth = this.nth, nz = this.nz;
    const n2 = nr*nz, bw = nz, W = bw + 1, M = (nth >> 1) + 1, L = nth >> 1;
    const C = this.twc, Sn = this.tws, B = this._pcBand, fac = this._pcFactors;
    const hc = this._pcHatC, hs = this._pcHatS;
    const xr = this._pcXr, xi = this._pcXi, yr = this._pcYr, yi = this._pcYi;
    const ar = this._pcAr, ai = this._pcAi;
    for (let i = 0; i < nr; i++){

      const rb = i*nth*nz;
      for (let n = 0; n < L; n++)
        for (let j = 0; j < nz; j++){
          xr[n*nz + j] = r[rb + 2*n*nz + j];
          xi[n*nz + j] = r[rb + (2*n + 1)*nz + j];
        }
      const [Zr, Zi] = cell3dFft(xr, xi, yr, yi, L, nz, fac, C, Sn, -1, ar, ai);

      for (let m = 0; m <= L; m++){
        const a = m === L ? 0 : m, b = m === 0 ? 0 : L - m;
        const c = C[m], sn = Sn[m], hb = m*n2 + i*nz;
        const real = m === 0 || m === L;
        for (let j = 0; j < nz; j++){
          const z1r = Zr[a*nz + j], z1i = Zi[a*nz + j], z2r = Zr[b*nz + j], z2i = Zi[b*nz + j];
          const er = (z1r + z2r)/2, ei = (z1i - z2i)/2;
          const or = (z1i + z2i)/2, oi = (z2r - z1r)/2;
          hc[hb + j] = er + (or*c + oi*sn);

          hs[hb + j] = real ? 0 : -(ei + (oi*c - or*sn));
        }
      }
    }
    for (let m = 0; m < M; m++){
      const base = m*n2*W, hb = m*n2;
      const both = !(m === 0 || 2*m === nth);
      for (const h of both ? [hc, hs] : [hc]){
        for (let a = 0; a < n2; a++){
          let sum = h[hb + a];
          for (let p = Math.max(0, a - bw); p < a; p++) sum -= B[base + a*W + (a - p)]*h[hb + p];
          h[hb + a] = sum/B[base + a*W];
        }
        for (let a = n2 - 1; a >= 0; a--){
          let sum = h[hb + a];
          const top = Math.min(n2 - 1, a + bw);
          for (let p = a + 1; p <= top; p++) sum -= B[base + p*W + (p - a)]*h[hb + p];
          h[hb + a] = sum/B[base + a*W];
        }
      }
    }
    for (let i = 0; i < nr; i++){

      for (let m = 0; m < L; m++){
        const b = L - m, c = C[m], sn = Sn[m], h1 = m*n2 + i*nz, h2 = b*n2 + i*nz;
        for (let j = 0; j < nz; j++){
          const x1r = hc[h1 + j], x1i = m === 0 ? 0 : -hs[h1 + j];
          const x2r = hc[h2 + j], x2i = b === L ? 0 : -hs[h2 + j];
          const er = (x1r + x2r)/2, ei = (x1i - x2i)/2;
          const dr = (x1r - x2r)/2, di = (x1i + x2i)/2;
          const or = dr*c - di*sn, oi = dr*sn + di*c;
          xr[m*nz + j] = er - oi;
          xi[m*nz + j] = ei + or;
        }
      }
      const [Zr, Zi] = cell3dFft(xr, xi, yr, yi, L, nz, fac, C, Sn, 1, ar, ai);
      const rb = i*nth*nz;
      for (let n = 0; n < L; n++)
        for (let j = 0; j < nz; j++){
          z[rb + 2*n*nz + j] = -(Zr[n*nz + j]/L);
          z[rb + (2*n + 1)*nz + j] = -(Zi[n*nz + j]/L);
        }
    }
    return z;
  }

  solveP(rhs, tol, maxIt){
    const n = rhs.length, p = this.p, r = this._r, d = this._d, q = this._q,
          z = this._z;
    this.applyL(p, q);
    let rr = 0;
    for (let i = 0; i < n; i++){ r[i] = rhs[i] - q[i]; rr += r[i]*r[i]; }
    const rr0 = rr;
    if (rr0 === 0){ this.cgIters = 0; this.cgResidual = 0; return 0; }
    this.applyPreconditioner(r, z);
    let rz = 0;
    for (let i = 0; i < n; i++){ d[i] = z[i]; rz += r[i]*z[i]; }
    let it = 0;
    for (; it < maxIt; it++){
      this.applyL(d, q);
      let dq = 0;
      for (let i = 0; i < n; i++) dq += d[i]*q[i];
      if (dq === 0) break;
      const alpha = rz/dq;
      let rr2 = 0;
      for (let i = 0; i < n; i++){ p[i] += alpha*d[i]; r[i] -= alpha*q[i]; rr2 += r[i]*r[i]; }
      if (Math.sqrt(rr2/rr0) < tol){ rr = rr2; it++; break; }
      this.applyPreconditioner(r, z);
      let rz2 = 0;
      for (let i = 0; i < n; i++) rz2 += r[i]*z[i];
      const beta = rz2/rz; rz = rz2; rr = rr2;
      for (let i = 0; i < n; i++) d[i] = z[i] + beta*d[i];
    }
    this.cgIters = it; this.cgResidual = Math.sqrt(rr/rr0);
    if (!(this.cgResidual < tol)) throw new Error(
      `three-dimensional pressure solve did not converge: residual `
      + `${this.cgResidual.toExponential(3)} after ${it} iterations against a `
      + `tolerance of ${tol.toExponential(0)} on a ${this.nr}x${this.nth}x${this.nz} `
      + `grid at t = ${this.t.toExponential(3)} s.`);
    return this.cgResidual;
  }

  maxDivergence(){
    this.divergence(this.u, this.v, this.om, this._div);
    let worst = 0;
    for (let i = 0; i < this.nr; i++)
      for (let k = 0; k < this.nth; k++){
        const vol = this.rc[i]*this.drc[i]*this.dth*this.H[this.ie(i, k)];
        for (let j = 0; j < this.nz; j++){
          const d = Math.abs(this._div[this.ip(i, k, j)])/(vol*this.dsc[j]);
          if (d > worst) worst = d;
        }
      }
    return worst;
  }

  Hat(r, th){
    const nth = this.nth, nr = this.nr, rx = this.rx, Hx = this.Hx, dth = this.dth;
    let a = 0;
    while (a < nr && rx[a+1] < r) a++;
    if (a > nr) a = nr;
    const r0 = rx[a], r1 = rx[a+1];
    const fr = (r - r0)/(r1 - r0);
    const tt = th/dth - 0.5;
    const kb = Math.floor(tt);
    const ft = tt - kb;
    const k0 = this.kw(kb), k1 = this.kw(kb + 1);
    const h00 = Hx[a*nth + k0], h01 = Hx[a*nth + k1];
    const h10 = Hx[(a+1)*nth + k0], h11 = Hx[(a+1)*nth + k1];
    const H = (1 - fr)*((1 - ft)*h00 + ft*h01) + fr*((1 - ft)*h10 + ft*h11);
    const Hr = (((1 - ft)*h10 + ft*h11) - ((1 - ft)*h00 + ft*h01))/(r1 - r0);
    const Hth = ((1 - fr)*(h01 - h00) + fr*(h11 - h10))/dth;
    return { H, Hr, Hth };
  }

  HatH(r, th){
    const nr = this.nr, rx = this.rx;
    let a = 0;
    while (a < nr && rx[a+1] < r) a++;
    if (a > nr) a = nr;
    return this.HatHBr(a, r, th);
  }

  HatHBr(a, r, th){
    const nth = this.nth, rx = this.rx, Hx = this.Hx, dth = this.dth;
    const r0 = rx[a], r1 = rx[a+1];
    const fr = (r - r0)/(r1 - r0);
    const tt = th/dth - 0.5;
    const kb = Math.floor(tt);
    const ft = tt - kb;
    const k0 = this.kw(kb), k1 = this.kw(kb + 1);
    const h00 = Hx[a*nth + k0], h01 = Hx[a*nth + k1];
    const h10 = Hx[(a+1)*nth + k0], h11 = Hx[(a+1)*nth + k1];
    return (1 - fr)*((1 - ft)*h00 + ft*h01) + fr*((1 - ft)*h10 + ft*h11);
  }
  HatInto(r, th, o){
    const nth = this.nth, nr = this.nr, rx = this.rx, Hx = this.Hx, dth = this.dth;
    let a = 0;
    while (a < nr && rx[a+1] < r) a++;
    if (a > nr) a = nr;
    const r0 = rx[a], r1 = rx[a+1];
    const fr = (r - r0)/(r1 - r0);
    const tt = th/dth - 0.5;
    const kb = Math.floor(tt);
    const ft = tt - kb;
    const k0 = this.kw(kb), k1 = this.kw(kb + 1);
    const h00 = Hx[a*nth + k0], h01 = Hx[a*nth + k1];
    const h10 = Hx[(a+1)*nth + k0], h11 = Hx[(a+1)*nth + k1];
    o[0] = (1 - fr)*((1 - ft)*h00 + ft*h01) + fr*((1 - ft)*h10 + ft*h11);
    o[1] = (((1 - ft)*h10 + ft*h11) - ((1 - ft)*h00 + ft*h01))/(r1 - r0);
    o[2] = ((1 - fr)*(h01 - h00) + fr*(h11 - h10))/dth;
    return o;
  }

  etaDotAt(r, th){
    const nth = this.nth, nr = this.nr, rx = this.rx, Tx = this.Tx, dth = this.dth;
    let a = 0;
    while (a < nr && rx[a+1] < r) a++;
    if (a > nr) a = nr;
    const r0 = rx[a], r1 = rx[a+1];
    const fr = (r - r0)/(r1 - r0);
    const tt = th/dth - 0.5;
    const kb = Math.floor(tt);
    const ft = tt - kb;
    const k0 = this.kw(kb), k1 = this.kw(kb + 1);
    const t00 = Tx[a*nth + k0], t01 = Tx[a*nth + k1];
    const t10 = Tx[(a+1)*nth + k0], t11 = Tx[(a+1)*nth + k1];
    return (1 - fr)*((1 - ft)*t00 + ft*t01) + fr*((1 - ft)*t10 + ft*t11);
  }

  etaSlopeAt(r, th){
    const nth = this.nth, nr = this.nr, rx = this.rx, dth = this.dth;
    let a = 0;
    while (a < nr && rx[a+1] < r) a++;
    if (a > nr) a = nr;
    const r0 = rx[a], r1 = rx[a+1];
    const fr = (r - r0)/(r1 - r0);
    const tt = th/dth - 0.5, kb = Math.floor(tt), ft = tt - kb;
    const k0 = this.kw(kb), k1 = this.kw(kb + 1);
    const lerp = A => (1 - fr)*((1 - ft)*A[a*nth + k0] + ft*A[a*nth + k1])
                    + fr*((1 - ft)*A[(a+1)*nth + k0] + ft*A[(a+1)*nth + k1]);
    return { Hr: lerp(this.Exr), Hth: lerp(this.Ext) };
  }

  etaDotSlopeAt(r, th){
    const nth = this.nth, nr = this.nr, rx = this.rx, dth = this.dth;
    let a = 0;
    while (a < nr && rx[a+1] < r) a++;
    if (a > nr) a = nr;
    const r0 = rx[a], r1 = rx[a+1];
    const fr = (r - r0)/(r1 - r0);
    const tt = th/dth - 0.5, kb = Math.floor(tt), ft = tt - kb;
    const k0 = this.kw(kb), k1 = this.kw(kb + 1);
    const lerp = A => (1 - fr)*((1 - ft)*A[a*nth + k0] + ft*A[a*nth + k1])
                    + fr*((1 - ft)*A[(a+1)*nth + k0] + ft*A[(a+1)*nth + k1]);
    return { Tr: lerp(this.Txr), Tth: lerp(this.Txt) };
  }

  etaAt(r, th){
    const nth = this.nth, nr = this.nr, rx = this.rx, Ex = this.Ex, dth = this.dth;
    let a = 0;
    while (a < nr && rx[a+1] < r) a++;
    if (a > nr) a = nr;
    const r0 = rx[a], r1 = rx[a+1];
    const fr = (r - r0)/(r1 - r0);
    const tt = th/dth - 0.5;
    const kb = Math.floor(tt);
    const ft = tt - kb;
    const k0 = this.kw(kb), k1 = this.kw(kb + 1);
    const e00 = Ex[a*nth + k0], e01 = Ex[a*nth + k1];
    const e10 = Ex[(a+1)*nth + k0], e11 = Ex[(a+1)*nth + k1];
    return (1 - fr)*((1 - ft)*e00 + ft*e01) + fr*((1 - ft)*e10 + ft*e11);
  }

  Hslope(r, th){
    const nth = this.nth, nr = this.nr, rx = this.rx, dth = this.dth;
    let a = 0;
    while (a < nr && rx[a+1] < r) a++;
    if (a > nr) a = nr;
    const r0 = rx[a], r1 = rx[a+1];
    const fr = (r - r0)/(r1 - r0);
    const tt = th/dth - 0.5, kb = Math.floor(tt), ft = tt - kb;
    const k0 = this.kw(kb), k1 = this.kw(kb + 1);
    const lerp = A => (1 - fr)*((1 - ft)*A[a*nth + k0] + ft*A[a*nth + k1])
                    + fr*((1 - ft)*A[(a+1)*nth + k0] + ft*A[(a+1)*nth + k1]);
    return { Hr: lerp(this.Hxr), Hth: lerp(this.Hxt) };
  }

  axisU(){
    const nr = this.nr, nth = this.nth, nz = this.nz, half = nth >> 1;
    const r1 = this.rf[1], r2 = this.rf[2];
    const ex = new Float64Array(nth);
    for (let j = 0; j < nz; j++){
      for (let k = 0; k < nth; k++){
        const a = this.u[this.iu(1, k, j)], b = this.u[this.iu(2, k, j)];
        ex[k] = a + (0 - r1)*(b - a)/(r2 - r1);
      }
      for (let k = 0; k < nth; k++)
        this.u[this.iu(0, k, j)] = 0.5*(ex[k] - ex[this.kw(k + half)]);
    }
    return this;
  }

  colValueAtZ(f, fam, a, k, z, lev, bracket){
    const sn = fam.sn, nJ = sn.length, half = this.nth >> 1;
    let aa = a, kk = k, sign = 1;
    if (a < 0){ aa = -1 - a; kk = k + half; sign = fam.axisSign; }
    const col = aa*this.nth + this.kw(kk);
    const H = fam.Hcol[col];
    const ss = z/H;
    const base = col*fam.stride;
    if (nJ === 1) return sign*f[base];
    const n = nJ < 4 ? nJ : 4;

    let j0;
    if (bracket){
      let lo = 0, hi = nJ - 1;
      while (hi - lo > 1){ const m = (lo + hi) >> 1; if (sn[m] <= ss) lo = m; else hi = m; }
      j0 = lo - 1;
    } else j0 = (lev === undefined ? 1 : lev) - 1;
    if (j0 + n > nJ) j0 = nJ - n;
    if (j0 < 0) j0 = 0;
    let v = 0;
    for (let i = 0; i < n; i++){
      let L = 1;
      for (let m = 0; m < n; m++)
        if (m !== i) L *= (ss - sn[j0 + m])/(sn[j0 + i] - sn[j0 + m]);
      v += f[base + j0 + i]*L;
    }
    return sign*v;
  }

  colDerivAtZ(f, fam, a, k, z, lev){
    const sn = fam.sn, nJ = sn.length, half = this.nth >> 1;
    let aa = a, kk = k, sign = 1;
    if (a < 0){ aa = -1 - a; kk = k + half; sign = fam.axisSign; }
    const H = fam.Hcol[aa*this.nth + this.kw(kk)];
    const ss = z/H;
    if (nJ === 1) return 0;
    const n = nJ < 4 ? nJ : 4;
    let j0 = (lev === undefined ? 1 : lev) - 1;
    if (j0 + n > nJ) j0 = nJ - n;
    if (j0 < 0) j0 = 0;
    const sx = this._sx, sy = this._sy;
    const base = (aa*this.nth + this.kw(kk))*fam.stride;
    for (let m = 0; m < n; m++){ sx[m] = sn[j0 + m]; sy[m] = f[base + j0 + m]; }
    return sign*polyDerivAt(sx, sy, n, ss)/H;
  }

  surfaceGradient(i, k, out){
    const nr = this.nr, dth = this.dth, rc = this.rc, R = this.R;
    const FU = this.FAM.u, FV = this.FAM.v, FW = this.FAM.w;
    const r = rc[i], z = this.H[this.ie(i, k)];
    const lu = FU.sn.length - 2, lw = FW.sn.length - 2;
    const uV = (a, kk) => this.colValueAtZ(this.u, FU, a, kk, z, lu);
    const uD = (a, kk) => this.colDerivAtZ(this.u, FU, a, kk, z, lu);
    const vV = (a, kk) => a > nr - 1 ? 0 : this.colValueAtZ(this.v, FV, a, kk, z, lu);
    const vD = (a, kk) => a > nr - 1 ? 0 : this.colDerivAtZ(this.v, FV, a, kk, z, lu);
    const wV = (a, kk) => a > nr - 1 ? 0 : this.colValueAtZ(this.w, FW, a, kk, z, lw);
    const wD = (a, kk) => a > nr - 1 ? 0 : this.colDerivAtZ(this.w, FW, a, kk, z, lw);
    const rcOf = a => a < 0 ? -rc[-1 - a] : (a > nr - 1 ? R : rc[a]);
    const span = rcOf(i + 1) - rcOf(i - 1);

    const uIn = uV(i, k), uOut = uV(i + 1, k);
    const ur = 0.5*(uIn + uOut);
    const vLo = vV(i, k), vHi = vV(i, k + 1);
    const ut = 0.5*(vLo + vHi);

    out[0] = (uOut - uIn)/this.drc[i];
    out[1] = 0.25*(uV(i, k+1) - uV(i, k-1) + uV(i+1, k+1) - uV(i+1, k-1))/(dth*r) - ut/r;
    out[2] = 0.5*(uD(i, k) + uD(i + 1, k));
    out[3] = 0.5*(vV(i+1, k) - vV(i-1, k) + vV(i+1, k+1) - vV(i-1, k+1))/span;
    out[4] = (vHi - vLo)/(dth*r) + ur/r;
    out[5] = 0.5*(vD(i, k) + vD(i, k+1));
    out[6] = (wV(i+1, k) - wV(i-1, k))/span;
    out[7] = 0.5*(wV(i, k+1) - wV(i, k-1))/(dth*r);
    out[8] = wD(i, k);
    return out;
  }

  surfaceStrain(i, k, out){
    const g = this.surfaceGradient(i, k, this._sg);
    out[0] = g[0];
    out[1] = g[4];
    out[2] = g[8];
    out[3] = 0.5*(g[1] + g[3]);
    out[4] = 0.5*(g[2] + g[6]);
    out[5] = 0.5*(g[5] + g[7]);
    return out;
  }

  surfaceLapFluxes(i, k, out){
    const g = this.surfaceGradient(i, k, this._sg);
    const n = this.surfaceNormal(this.rc[i], (k + 0.5)*this.dth);

    const Nr = -n.sr, Nt = -n.st, Nz = 1;
    const E0 = g[0], E1 = g[4], E2 = g[8];
    const E3 = 0.5*(g[1] + g[3]), E4 = 0.5*(g[2] + g[6]), E5 = 0.5*(g[5] + g[7]);

    const NEN = E0*Nr*Nr + E1*Nt*Nt + E2*Nz*Nz
              + 2*(E3*Nr*Nt + E4*Nr*Nz + E5*Nt*Nz);
    const lam = NEN/(n.len*n.len);
    for (let c = 0; c < 3; c++)
      out[c] = 2*lam*(c === 0 ? Nr : c === 1 ? Nt : Nz)
             - (g[c]*Nr + g[3 + c]*Nt + g[6 + c]*Nz);
    return out;
  }

  surfaceNormalStress(i, k){
    const e = this.ie(i, k);
    const n = this.surfaceNormal(this.rc[i], (k + 0.5)*this.dth);
    const E = this.surfaceStrain(i, k, this._st);
    const a = n.nr, b = n.nth, c = n.nz;
    const nEn = E[0]*a*a + E[1]*b*b + E[2]*c*c
              + 2*(E[3]*a*b + E[4]*a*c + E[5]*b*c);
    return 2*this.rho*this.nu*nEn;
  }

  famLaplacian(f, out, fam, bc, sFlux, i0, i1){
    const nth = this.nth, dth = this.dth;
    const rn = fam.rn, rb = fam.rb, sn = fam.sn, sb = fam.sb;
    const nI = rn.length, nJ = sn.length;
    const idx = fam.idx, sgn = fam.axisSign, thOff = fam.thOff;
    const half = nth >> 1;
    const thOf = k => (k + thOff)*dth;
    const at = (a, k, b) => f[idx(a, k, b)];

    const colR = a => a >= 0 ? rn[a] : -rn[-1 - a];

    const atZ = (a, k, z, lev) => this.colValueAtZ(f, fam, a, k, z, lev);

    const aHi = (bc && rn[nI-1] < this.R) ? nI : nI - 1;

    const aLo = rn[0] > 0 ? -nI : 0;
    const rx = this._rx4, ry = this._ry4;

    const rimValue = (k, z) => {
      const th = thOf(k);
      return bc('rim', this.R, th, z/this.HatH(this.R, th));
    };
    const dPhysR = (k, z, lev, x, a0) => {
      let j0 = a0;
      if (j0 + 3 > aHi) j0 = aHi - 3;
      if (j0 < aLo) j0 = aLo;
      for (let m = 0; m < 4; m++){
        const a = j0 + m;
        rx[m] = a > nI - 1 ? this.R : colR(a);
        ry[m] = a > nI - 1 ? rimValue(k, z) : atZ(a, k, z, lev);
      }
      return polyDerivAt(rx, ry, 4, x);
    };

    const dPhysThFace = (a, kL, kR, z, lev) =>
      (atZ(a, kR, z, lev) - atZ(a, kL, z, lev))/((kR - kL)*dth);
    const tx = this._tx4, ty = this._ty4;

    const sLoB = sb[0], sHiB = sb[nJ];
    const jLo = (bc && sn[0] > sLoB) ? -1 : 0;
    const jHi = (bc && !sFlux && sn[nJ-1] < sHiB) ? nJ : nJ - 1;
    if (jHi - jLo < 3) throw new Error(
      `famLaplacian: this family offers ${jHi - jLo + 1} values in sigma and the `
      + `face derivative needs four. nz >= 4 guarantees them, so this is a `
      + `descriptor error rather than a grid that is too coarse.`);
    const sAbs = j => j < 0 ? sLoB : (j > nJ - 1 ? sHiB : sn[j]);
    const sVal = (a, k, j, th) => j < 0 ? bc('floor', rn[a], th, sLoB)
                               : (j > nJ - 1 ? bc('surface', rn[a], th, sHiB)
                                             : at(a, k, j));
    const sx = this._sx, sy = this._sy;

    const sStencil = (b, side) => {
      let j0 = side < 0 ? b - 2 : b - 1;
      if (j0 < jLo) j0 = jLo;
      if (j0 + 3 > jHi) j0 = jHi - 3;
      return j0;
    };
    const loadS = (a, k, j0, th) => {
      for (let m = 0; m < 4; m++){
        sx[m] = sAbs(j0 + m);
        sy[m] = sVal(a, k, j0 + m, th);
      }
    };

    const atZB = (a, k, z) => this.colValueAtZ(f, fam, a, k, z, undefined, true);
    const dSigR = (a, k, z) => {
      let j = a - 1;
      if (j + 3 > aHi) j = aHi - 3;
      if (j < aLo) j = aLo;
      for (let m = 0; m < 4; m++){
        const a2 = j + m;
        rx[m] = a2 > nI - 1 ? this.R : colR(a2);
        ry[m] = a2 > nI - 1 ? rimValue(k, z) : atZB(a2, k, z);
      }
      return polyDerivAt(rx, ry, 4, rn[a]);
    };
    const dSigTh = (a, k, z) => {
      for (let m = 0; m < 4; m++){
        tx[m] = (k + TH_NODE[m])*dth;
        ty[m] = atZB(a, k + TH_NODE[m], z);
      }
      return polyDerivAt(tx, ty, 4, k*dth);
    };

    const sLo = fam.sLo, sHi = fam.sHi, nb = sHi - sLo + 1;

    const rSkip = A => rb[A] === 0 || (!bc && A > nI - 1);
    const sTop = B => B > nJ - 1 && !!sFlux;
    const sSkip = B => !sTop(B) && (B > nJ - 1 || B < 1) && !bc;
    const rFaces = (A, buf) => {
      if (rSkip(A)) return;
      const rface = rb[A];
      for (let k = 0; k < nth; k++){
        const g0 = this.HatH(rface, thOf(k));
        for (let b = sLo; b <= sHi; b++){
          const dsb = sb[b+1] - sb[b], sMid = 0.5*(sb[b] + sb[b+1]);
          const d = dPhysR(k, sMid*g0, b, rface, A - 2);
          buf[k*nb + b - sLo] = rface*dth*g0*dsb*d;
        }
      }
    };
    let fRlo = this._fRlo, fRhi = this._fRhi;
    const fT = this._fT, fS = this._fS;

    const aFirst = i0 === undefined ? fam.rLo : Math.max(fam.rLo, i0);
    const aLast = i1 === undefined ? fam.rHi : Math.min(fam.rHi, i1);
    if (aFirst > aLast) return out;
    rFaces(aFirst, fRlo);
    for (let a = aFirst; a <= aLast; a++){
      const dra = rb[a+1] - rb[a];
      rFaces(a + 1, fRhi);
      const loR = !rSkip(a), hiR = !rSkip(a + 1);

      for (let k = 0; k < nth; k++){
        const g0 = this.HatH(rn[a], thOf(k) - 0.5*dth);
        for (let b = sLo; b <= sHi; b++){
          const dsb = sb[b+1] - sb[b], sMid = 0.5*(sb[b] + sb[b+1]);
          const d = dPhysThFace(a, k - 1, k, sMid*g0, b);
          fT[k*nb + b - sLo] = dra*g0*dsb*d/rn[a];
        }
      }

      for (let k = 0; k < nth; k++){
        const th = thOf(k);
        const mid = this.HatInto(rn[a], th, this._hA);
        const midS = this.Hslope(rn[a], th);
        const proj = rn[a]*dra*dth;

        for (let B = sLo; B <= sHi + 1; B++){
          if (sTop(B)){

            fS[B - sLo] = proj*sFlux(a, k);
            continue;
          }
          if (sSkip(B)) continue;
          const sface = sb[B];
          loadS(a, k, sStencil(B, -1), th);
          const dsg = polyDerivAt(sx, sy, 4, sface);
          const z = sface*mid[0];
          fS[B - sLo] = proj*( dsg/mid[0]
                             - sface*midS.Hr*dSigR(a, k, z)
                             - (sface*midS.Hth/(rn[a]*rn[a]))*dSigTh(a, k, z) );
        }

        const kp = k + 1 === nth ? 0 : k + 1;
        for (let b = sLo; b <= sHi; b++){
          const dsb = sb[b+1] - sb[b], c = b - sLo;

          let flux = 0;
          if (loR) flux += -fRlo[k*nb + c];
          if (hiR) flux += fRhi[k*nb + c];
          flux += -fT[k*nb + c];
          flux += fT[kp*nb + c];
          if (!sSkip(b)) flux += -fS[c];
          if (!sSkip(b + 1)) flux += fS[c + 1];
          out[idx(a, k, b)] = flux/(rn[a]*dra*dth*mid[0]*dsb);
        }
      }
      const t = fRlo; fRlo = fRhi; fRhi = t;
    }
    return out;
  }

  refreshSurfaceFluxes(i0, i1){
    const t3 = this._sf3;
    const iFirst = i0 === undefined ? 0 : Math.max(0, i0);
    const iLast = i1 === undefined ? this.nr - 1 : Math.min(this.nr - 1, i1);
    for (let i = iFirst; i <= iLast; i++)
      for (let k = 0; k < this.nth; k++){
        this.surfaceLapFluxes(i, k, t3);
        const e = this.ie(i, k);
        this._fsr[e] = t3[0]; this._fst[e] = t3[1]; this._fsz[e] = t3[2];
      }
    return this;
  }

  surfaceFluxFace(which, a, k){
    if (which === 'v') return 0.5*(this._fst[this.ie(a, k - 1)] + this._fst[this.ie(a, k)]);
    if (which === 'w') return this._fsz[this.ie(a, k)];
    const lo = this._fsr[this.ie(a - 1, k)], hi = this._fsr[this.ie(a, k)];
    const wa = this.drc[a-1], wb = this.drc[a];
    return lo + (wa/(wa + wb))*(hi - lo);
  }

  viscous(outU, outV, outW, bcU, bcV, bcW, i0, i1){
    const nr = this.nr, nth = this.nth, nz = this.nz, half = nth >> 1;

    if (i0 === undefined && i1 === undefined) this.refreshSurfaceFluxes();
    else this.refreshSurfaceFluxes(i0 - 1, i1);
    this.famLaplacian(this.u, outU, this.FAM.u, bcU,
      (a, k) => this.surfaceFluxFace('u', a, k), i0, i1);
    this.famLaplacian(this.v, outV, this.FAM.v, bcV,
      (a, k) => this.surfaceFluxFace('v', a, k), i0, i1);
    this.famLaplacian(this.w, outW, this.FAM.w, bcW,
      (a, k) => this.surfaceFluxFace('w', a, k), i0, i1);
    const lo = rLo => i0 === undefined ? rLo : Math.max(rLo, i0);
    const hi = rHi => i1 === undefined ? rHi : Math.min(rHi, i1);

    const FU = this.FAM.u, FV = this.FAM.v;
    for (let i = lo(FU.rLo); i <= hi(FU.rHi); i++){
      const r = this.rf[i], inv = 1/(r*r);
      for (let k = 0; k < nth; k++){
        const Hu = this.HatH(r, (k + 0.5)*this.dth);
        for (let j = 0; j < nz; j++){
          const c = this.iu(i, k, j);
          const z = this.sc[j]*Hu;

          const vA = 0.5*(this.colValueAtZ(this.v, FV, i - 1, k, z, j)
                        + (i <= nr - 1 ? this.colValueAtZ(this.v, FV, i, k, z, j) : 0));
          const vB = 0.5*(this.colValueAtZ(this.v, FV, i - 1, k + 1, z, j)
                        + (i <= nr - 1 ? this.colValueAtZ(this.v, FV, i, k + 1, z, j) : 0));
          outU[c] += -inv*this.u[c] - 2*inv*(vB - vA)/this.dth;
        }
      }
    }
    for (let i = lo(FV.rLo); i <= hi(FV.rHi); i++){
      const r = this.rc[i], inv = 1/(r*r);
      for (let k = 0; k < nth; k++){
        const Hv = this.HatH(r, k*this.dth);
        for (let j = 0; j < nz; j++){
          const c = this.iv(i, k, j);
          const z = this.sc[j]*Hv;
          const uA = 0.5*(this.colValueAtZ(this.u, FU, i, k - 1, z, j)
                        + this.colValueAtZ(this.u, FU, i + 1, k - 1, z, j));
          const uB = 0.5*(this.colValueAtZ(this.u, FU, i, k, z, j)
                        + this.colValueAtZ(this.u, FU, i + 1, k, z, j));
          outV[c] += -inv*this.v[c] + 2*inv*(uB - uA)/this.dth;
        }
      }
    }
    return [outU, outV, outW];
  }

  fluxR(i, k, b){
    return this.dth*this.dsc[b]*this.rf[i]*this.Hr[i*this.nth + this.kw(k)]
         * this.u[this.iu(i, k, b)];
  }
  fluxTh(i, k, b){
    return this.drc[i]*this.dsc[b]*this.Hth[i*this.nth + this.kw(k)]
         * this.v[this.iv(i, k, b)];
  }
  fluxSabs(i, k, b){
    return this.rc[i]*this.drc[i]*this.dth*this.om[this.iw(i, k, b)];
  }
  fluxSmesh(i, k, b){
    return this.rc[i]*this.drc[i]*this.dth*this.sf[b]*this.Ht[this.ie(i, k)];
  }
  fluxS(i, k, b){ return this.fluxSabs(i, k, b) - this.fluxSmesh(i, k, b); }

  advectTransport(outU, outV, outW, i0, i1){
    const nr = this.nr, nth = this.nth, nz = this.nz, dth = this.dth;
    const rf = this.rf, rc = this.rc, drc = this.drc, drf = this.drf;
    const dsc = this.dsc, dsf = this.dsf;
    const u = this.u, v = this.v, w = this.w, half = nth >> 1;

    const Qr = (i, k, b) => this.fluxR(i, k, b);
    const Qt = (i, k, b) => this.fluxTh(i, k, b);
    const Qs = (i, k, b) => this.fluxS(i, k, b);
    const Qm = (i, k, b) => this.fluxSmesh(i, k, b);

    const lo = rLo => i0 === undefined ? rLo : Math.max(rLo, i0);
    const hi = rHi => i1 === undefined ? rHi : Math.min(rHi, i1);
    if (i0 === undefined && i1 === undefined){ outU.fill(0); outV.fill(0); outW.fill(0); }
    else {
      const rows = (arr, stride, a0, a1) => {
        if (a0 <= a1) arr.fill(0, a0*nth*stride, (a1 + 1)*nth*stride);
      };

      rows(outU, nz, lo(0), i1 >= nr - 1 ? nr : i1); rows(outV, nz, lo(0), hi(nr - 1));
      rows(outW, nz + 1, lo(0), hi(nr - 1));
    }

    for (let i = lo(1); i <= hi(nr - 1); i++){
      for (let k = 0; k < nth; k++){
        const Hf = this.Hr[i*nth + this.kw(k)];
        for (let b = 0; b < nz; b++){
          const c = this.iu(i, k, b);
          const V = rf[i]*drf[i]*dth*Hf*dsc[b];
          const QrIn  = 0.5*(Qr(i-1, k, b) + Qr(i, k, b));
          const QrOut = 0.5*(Qr(i, k, b)   + Qr(i+1, k, b));
          const QtLo  = 0.5*(Qt(i-1, k, b) + Qt(i, k, b));
          const QtHi  = 0.5*(Qt(i-1, k+1, b) + Qt(i, k+1, b));
          const QsLo  = 0.5*(Qs(i-1, k, b) + Qs(i, k, b));
          const QsHi  = 0.5*(Qs(i-1, k, b+1) + Qs(i, k, b+1));
          const QmLo  = 0.5*(Qm(i-1, k, b) + Qm(i, k, b));
          const QmHi  = 0.5*(Qm(i-1, k, b+1) + Qm(i, k, b+1));

          const uDn = b === 0      ? 0 : u[this.iu(i, k, b-1)];
          const uUp = b === nz - 1 ? u[c] : u[this.iu(i, k, b+1)];
          const f = QrOut*0.5*(u[c] + u[this.iu(i+1, k, b)])
                  - QrIn *0.5*(u[this.iu(i-1, k, b)] + u[c])
                  + QtHi *0.5*(u[c] + u[this.iu(i, k+1, b)])
                  - QtLo *0.5*(u[this.iu(i, k-1, b)] + u[c])
                  + QsHi *0.5*(u[c] + uUp)
                  - QsLo *0.5*(uDn + u[c]);
          outU[c] = -(f + u[c]*(QmHi - QmLo))/V;
        }
      }
    }

    for (let i = lo(0); i <= hi(nr - 1); i++){
      for (let k = 0; k < nth; k++){
        const Hf = this.Hth[i*nth + this.kw(k)];
        for (let b = 0; b < nz; b++){
          const c = this.iv(i, k, b);
          const V = rc[i]*drc[i]*dth*Hf*dsc[b];
          const QrIn  = 0.5*(Qr(i, k-1, b)   + Qr(i, k, b));
          const QrOut = 0.5*(Qr(i+1, k-1, b) + Qr(i+1, k, b));
          const QtLo  = 0.5*(Qt(i, k-1, b) + Qt(i, k, b));
          const QtHi  = 0.5*(Qt(i, k, b)   + Qt(i, k+1, b));
          const QsLo  = 0.5*(Qs(i, k-1, b) + Qs(i, k, b));
          const QsHi  = 0.5*(Qs(i, k-1, b+1) + Qs(i, k, b+1));
          const QmLo  = 0.5*(Qm(i, k-1, b) + Qm(i, k, b));
          const QmHi  = 0.5*(Qm(i, k-1, b+1) + Qm(i, k, b+1));

          const vIn  = i === 0      ? -v[this.iv(0, k + half, b)] : v[this.iv(i-1, k, b)];
          const vOut = i === nr - 1 ? 0 : v[this.iv(i+1, k, b)];
          const vDn  = b === 0      ? 0 : v[this.iv(i, k, b-1)];
          const vUp  = b === nz - 1 ? v[c] : v[this.iv(i, k, b+1)];
          const f = QrOut*0.5*(v[c] + vOut)
                  - QrIn *0.5*(vIn + v[c])
                  + QtHi *0.5*(v[c] + v[this.iv(i, k+1, b)])
                  - QtLo *0.5*(v[this.iv(i, k-1, b)] + v[c])
                  + QsHi *0.5*(v[c] + vUp)
                  - QsLo *0.5*(vDn + v[c]);
          outV[c] = -(f + v[c]*(QmHi - QmLo))/V;
        }
      }
    }

    for (let i = lo(0); i <= hi(nr - 1); i++){
      for (let k = 0; k < nth; k++){
        const Hc = this.H[this.ie(i, k)];
        for (let b = 1; b <= nz; b++){
          const c = this.iw(i, k, b);
          const V = rc[i]*drc[i]*dth*Hc*dsf[b];
          const top = b === nz;
          const QrIn  = 0.5*(Qr(i, k, b-1)   + (top ? 0 : Qr(i, k, b)));
          const QrOut = 0.5*(Qr(i+1, k, b-1) + (top ? 0 : Qr(i+1, k, b)));
          const QtLo  = 0.5*(Qt(i, k, b-1)   + (top ? 0 : Qt(i, k, b)));
          const QtHi  = 0.5*(Qt(i, k+1, b-1) + (top ? 0 : Qt(i, k+1, b)));
          const QsLo  = 0.5*(Qs(i, k, b-1) + Qs(i, k, b));
          const QsHi  = top ? Qs(i, k, nz) : 0.5*(Qs(i, k, b) + Qs(i, k, b+1));
          const QmLo  = 0.5*(Qm(i, k, b-1) + Qm(i, k, b));
          const QmHi  = top ? Qm(i, k, nz) : 0.5*(Qm(i, k, b) + Qm(i, k, b+1));

          const wIn  = i === 0      ? w[this.iw(0, k + half, b)] : w[this.iw(i-1, k, b)];
          const wOut = i === nr - 1 ? 0 : w[this.iw(i+1, k, b)];
          const wUp  = top ? w[c] : w[this.iw(i, k, b+1)];
          const f = QrOut*0.5*(w[c] + wOut)
                  - QrIn *0.5*(wIn + w[c])
                  + QtHi *0.5*(w[c] + w[this.iw(i, k+1, b)])
                  - QtLo *0.5*(w[this.iw(i, k-1, b)] + w[c])
                  + QsHi *0.5*(w[c] + wUp)
                  - QsLo *0.5*(w[this.iw(i, k, b-1)] + w[c]);
          outW[c] = -(f + w[c]*(QmHi - QmLo))/V;
        }
      }
    }
    return [outU, outV, outW];
  }

  advectCurvature(outU, outV, i0, i1){
    const nr = this.nr, nth = this.nth, nz = this.nz, dth = this.dth;
    const lo = rLo => i0 === undefined ? rLo : Math.max(rLo, i0);
    const hi = rHi => i1 === undefined ? rHi : Math.min(rHi, i1);
    const rf = this.rf, rc = this.rc, drc = this.drc, drf = this.drf, dsc = this.dsc;
    const u = this.u, v = this.v, H = this.H;

    const Vcell = (i, k, b) => rc[i]*drc[i]*dth*H[this.ie(i, k)]*dsc[b];
    const ucell = (i, k, b) => 0.5*(u[this.iu(i, k, b)] + u[this.iu(i+1, k, b)]);
    const vcell = (i, k, b) => 0.5*(v[this.iv(i, k, b)] + v[this.iv(i, k+1, b)]);

    const Gv = (i, k, b) => { const t = vcell(i, k, b); return t*t/rc[i]; };
    const Pu = (i, k, b) => ucell(i, k, b)*vcell(i, k, b)/rc[i];

    for (let i = lo(1); i <= hi(nr - 1); i++)
      for (let k = 0; k < nth; k++){
        const Hf = this.Hr[i*nth + this.kw(k)];
        for (let b = 0; b < nz; b++)
          outU[this.iu(i, k, b)] +=
            0.5*(Vcell(i-1, k, b)*Gv(i-1, k, b) + Vcell(i, k, b)*Gv(i, k, b))
            / (rf[i]*drf[i]*dth*Hf*dsc[b]);
      }
    for (let i = lo(0); i <= hi(nr - 1); i++)
      for (let k = 0; k < nth; k++){
        const Hf = this.Hth[i*nth + this.kw(k)];
        for (let b = 0; b < nz; b++)
          outV[this.iv(i, k, b)] -=
            0.5*(Vcell(i, k-1, b)*Pu(i, k-1, b) + Vcell(i, k, b)*Pu(i, k, b))
            / (rc[i]*drc[i]*dth*Hf*dsc[b]);
      }
    return [outU, outV];
  }

  advect(outU, outV, outW, i0, i1){
    this.advectTransport(outU, outV, outW, i0, i1);
    this.advectCurvature(outU, outV, i0, i1);
    return [outU, outV, outW];
  }

  etaSlopes(i, k, out){
    const nr = this.nr, eta = this.eta, drf = this.drf, rf = this.rf;
    const e = this.ie(i, k);
    const pinnedRim = i === nr - 1 && this.contact !== 'free';
    out[0] = i === 0 ? 0 : (eta[e] - eta[this.ie(i-1, k)])/drf[i];
    if (i < nr - 1) out[1] = (eta[this.ie(i+1, k)] - eta[e])/drf[i+1];
    else if (!pinnedRim) out[1] = 0;
    else out[1] = (0 - eta[e])/drf[nr];
    out[2] = (eta[e] - eta[this.ie(i, k-1)])/this.dth;
    out[3] = (eta[this.ie(i, k+1)] - eta[e])/this.dth;

    const w = rf[i] + rf[i+1];
    out[4] = rf[i]/w; out[5] = rf[i+1]/w;
    return out;
  }

  surfaceMetric(i, k){

    const s = this.etaSlopes(i, k, this._es);
    const rc = this.rc[i];
    return 1 + s[4]*s[0]*s[0] + s[5]*s[1]*s[1]
             + 0.5*(s[2]*s[2] + s[3]*s[3])/(rc*rc);
  }

  surfaceSlopeSquared(i, k){
    const s = this.etaSlopes(i, k, this._es);
    const rc = this.rc[i];
    return s[4]*s[0]*s[0] + s[5]*s[1]*s[1]
         + 0.5*(s[2]*s[2] + s[3]*s[3])/(rc*rc);
  }

  surfaceVelocity(outR, outT){
    const nr = this.nr, nth = this.nth, FU = this.FAM.u, FV = this.FAM.v;
    const lu = FU.sn.length - 2;
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const e = this.ie(i, k), z = this.H[e];
        outR[e] = 0.5*(this.colValueAtZ(this.u, FU, i, k, z, lu)
                     + this.colValueAtZ(this.u, FU, i + 1, k, z, lu));
        outT[e] = 0.5*(this.colValueAtZ(this.v, FV, i, k, z, lu)
                     + this.colValueAtZ(this.v, FV, i, k + 1, z, lu));
      }
    return this;
  }

  surfaceVelocityCartesian(){
    const nth = this.nth, ur = this._sur, ut = this._sut, ux = this._sux, uy = this._suy;
    this.surfaceVelocity(ur, ut);
    for (let i = 0; i < this.nr; i++)
      for (let k = 0; k < nth; k++){
        const e = i*nth + k, c = this._cth[k], sn = this._sth[k];
        ux[e] = ur[e]*c - ut[e]*sn;
        uy[e] = ur[e]*sn + ut[e]*c;
      }
    return this;
  }

  surfaceVelocityAtXY(x, y, out){
    const nr = this.nr, nth = this.nth, rc = this.rc, R = this.R, dth = this.dth;
    const ux = this._sux, uy = this._suy;
    const r = Math.hypot(x, y);
    if (!(r < R)) throw new RangeError(
      `surfaceVelocityAtXY: (${x}, ${y}) is ${r} m from the axis, not inside the cell of radius ${R} m.`);
    let th = Math.atan2(y, x);
    if (th < 0) th += 2*Math.PI;
    const s = th/dth - 0.5, kb = Math.floor(s), ft = s - kb;
    const k0 = this.kw(kb), k1 = this.kw(kb + 1);
    const along = (i, ka, kc) => {
      const a = i*nth + ka, b = i*nth + kc;
      out[0] = ux[a] + ft*(ux[b] - ux[a]);
      out[1] = uy[a] + ft*(uy[b] - uy[a]);
    };
    if (r < rc[0]){
      const half = nth >> 1;
      along(0, this.kw(k0 + half), this.kw(k1 + half));
      const ax = out[0], ay = out[1];
      along(0, k0, k1);
      const fr = (r + rc[0])/(2*rc[0]);
      out[0] = ax + fr*(out[0] - ax);
      out[1] = ay + fr*(out[1] - ay);
      return out;
    }
    if (r >= rc[nr - 1]){
      along(nr - 1, k0, k1);
      const keep = (R - r)/(R - rc[nr - 1]);
      out[0] *= keep; out[1] *= keep;
      return out;
    }
    let lo = 0, hi = nr - 1;
    while (hi - lo > 1){ const m = (lo + hi) >> 1; if (rc[m] <= r) lo = m; else hi = m; }
    const fr = (r - rc[lo])/(rc[hi] - rc[lo]);
    along(lo, k0, k1);
    const ix = out[0], iy = out[1];
    along(hi, k0, k1);
    out[0] = ix + fr*(out[0] - ix);
    out[1] = iy + fr*(out[1] - iy);
    return out;
  }

  advanceSurfaceTracers(x, y, dt){
    if (!(typeof dt === 'number' && Number.isFinite(dt) && dt > 0)) throw new TypeError(
      `dt = ${dt}: a finite positive time step is required.`);
    if (x.length !== y.length) throw new RangeError(
      `advanceSurfaceTracers: ${x.length} x positions against ${y.length} y positions.`);
    this.surfaceVelocityCartesian();
    const v = this._tv;
    for (let p = 0; p < x.length; p++){
      this.surfaceVelocityAtXY(x[p], y[p], v);
      const nx = x[p] + dt*v[0], ny = y[p] + dt*v[1];
      if (!(Math.hypot(nx, ny) < this.R)) throw new RangeError(
        `advanceSurfaceTracers: tracer ${p} would cross the wall at r = ${Math.hypot(nx, ny)} m `
        + `in a step of ${dt} s; the surface velocity there is (${v[0]}, ${v[1]}) m/s.`);
      x[p] = nx; y[p] = ny;
    }
    return this;
  }

  surfaceNormal(r, th){
    const g = this.Hslope(r, th);
    const sr = g.Hr, st = g.Hth/r;
    const len = Math.sqrt(1 + sr*sr + st*st);
    return { sr, st, len, nr: -sr/len, nth: -st/len, nz: 1/len };
  }

  surfaceArea(){
    let A = 0;
    for (let i = 0; i < this.nr; i++)
      for (let k = 0; k < this.nth; k++)
        A += this.rc[i]*this.drc[i]*this.dth*Math.sqrt(this.surfaceMetric(i, k));
    return A;
  }

  surfaceExcessArea(){
    let dA = 0;
    for (let i = 0; i < this.nr; i++)
      for (let k = 0; k < this.nth; k++){
        const q = this.surfaceSlopeSquared(i, k);
        dA += this.rc[i]*this.drc[i]*this.dth*(q/(1 + Math.sqrt(1 + q)));
      }
    return dA;
  }

  curvatureLoad(out){
    const nr = this.nr, nth = this.nth, dth = this.dth;
    const rf = this.rf, rc = this.rc, drc = this.drc, drf = this.drf;
    const free = this.contact === 'free';
    const s = this._es;
    out.fill(0);
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const e = this.ie(i, k);
        this.etaSlopes(i, k, s);
        const rr = rc[i]*rc[i];
        const X = 1 + s[4]*s[0]*s[0] + s[5]*s[1]*s[1]
                    + 0.5*(s[2]*s[2] + s[3]*s[3])/rr;
        const W = rc[i]*drc[i]*dth/(2*Math.sqrt(X));

        const cIn = W*2*s[4]*s[0], cOut = W*2*s[5]*s[1];
        if (i > 0){
          out[e] += cIn/drf[i];
          out[this.ie(i-1, k)] -= cIn/drf[i];
        }
        if (i < nr - 1){
          out[e] -= cOut/drf[i+1];
          out[this.ie(i+1, k)] += cOut/drf[i+1];
        } else if (!free){
          out[e] -= cOut/drf[nr];
        }

        const cLo = W*s[2]/rr, cHi = W*s[3]/rr;
        out[e] += (cLo - cHi)/dth;
        out[this.ie(i, k-1)] -= cLo/dth;
        out[this.ie(i, k+1)] += cHi/dth;
      }
    for (let i = 0; i < nr; i++){
      const vol = rc[i]*drc[i]*dth;
      for (let k = 0; k < nth; k++) out[this.ie(i, k)] /= -vol;
    }
    return out;
  }

  /* Pointwise mean curvature in the pinned boundary band. The variational derivative
     above is retained separately as curvatureLoad(): it is the exact discrete capillary
     load for surfaceArea(), and the pressure solver must use that load to preserve the
     discrete work identity. This strong-form recovery uses a degree-four radial
     interpolant on the outer ten per cent of the cell. Interior rows use five adjacent
     cell centres; the final four rows use the four nearest centres plus the exact pinned
     wall value eta(R)=0. Centred periodic differences supply the theta derivatives. */
  curvature(out){
    this.curvatureLoad(out);
    if (this.contact !== 'pinned') return out;
    const nr = this.nr, nth = this.nth, dth = this.dth, R = this.R;
    const rc = this.rc, eta = this.eta;
    const inv2dth = 1/(2*dth), invDth2 = 1/(dth*dth);
    for (let i = 0; i < nr; i++){
      const r = rc[i];
      if (!(r > 0.9*R)) continue;
      const wallStencil = i >= nr - 4;
      const start = wallStencil ? nr - 4 : Math.max(0, Math.min(i - 2, nr - 5));
      const nodes = new Float64Array(5);
      for (let m = 0; m < 5; m++)
        nodes[m] = wallStencil && m === 4 ? R : rc[start + m];
      const d1 = lagrangeDerivativeWeights(nodes, r, 1);
      const d2 = lagrangeDerivativeWeights(nodes, r, 2);
      for (let k = 0; k < nth; k++){
        const e = this.ie(i, k), km = this.kw(k - 1), kp = this.kw(k + 1);
        const etaTheta = (eta[this.ie(i, kp)] - eta[this.ie(i, km)])*inv2dth;
        const etaThetaTheta = (eta[this.ie(i, kp)] - 2*eta[e] + eta[this.ie(i, km)])*invDth2;
        let etaR = 0, etaRR = 0, etaRTheta = 0;
        for (let m = 0; m < 5; m++){
          if (wallStencil && m === 4) continue;
          const row = start + m, em = this.ie(row, k);
          const et = (eta[this.ie(row, kp)] - eta[this.ie(row, km)])*inv2dth;
          etaR += d1[m]*eta[em];
          etaRR += d2[m]*eta[em];
          etaRTheta += d1[m]*et;
        }
        const thetaSlope = etaTheta/r;
        const mixed = etaRTheta/r - etaTheta/(r*r);
        const den = 1 + etaR*etaR + thetaSlope*thetaSlope;
        const num = (1 + thetaSlope*thetaSlope)*etaRR
                  - 2*etaR*thetaSlope*mixed
                  + (1 + etaR*etaR)*(etaR/r + etaThetaTheta/(r*r));
        out[e] = num/(den*Math.sqrt(den));
      }
    }
    return out;
  }

  omegaFromW(){
    for (let i = 0; i < this.nr; i++)
      for (let k = 0; k < this.nth; k++)
        for (let j = 0; j <= this.nz; j++){
          const c = this.iw(i, k, j);
          this.om[c] = this.w[c] - this.slopeTerm(i, k, j);
        }
    return this;
  }
  wFromOmega(){
    for (let i = 0; i < this.nr; i++)
      for (let k = 0; k < this.nth; k++)
        for (let j = 0; j <= this.nz; j++){
          const c = this.iw(i, k, j);
          this.w[c] = this.om[c] + this.slopeTerm(i, k, j);
        }
    return this;
  }

  surfacePressure(out){
    const rho = this.rho, g = this.gravity();
    this.curvatureLoad(this._kap);
    for (let i = 0; i < this.nr; i++)
      for (let k = 0; k < this.nth; k++){
        const e = this.ie(i, k);
        out[e] = rho*g*this.eta[e] - this.gamma*this._kap[e]
               + this.surfaceNormalStress(i, k);
      }
    return out;
  }

  /* Project each radial/vertical line onto the angular Fourier band the grid was
     sized to resolve. Nonlinear products are formed on the oversampled theta grid;
     the state is returned to this Galerkin space before the next step. */
  projectAzimuthalModes(){
    const nth = this.nth, L = nth >> 1, M = this.maxAzimuthalMode;
    if (M >= L) return false;
    const XR = this._bandXR, XI = this._bandXI, YR = this._bandYR, YI = this._bandYI;
    const AR = this._bandAR, AI = this._bandAI, HC = this._bandHC, HS = this._bandHS;
    const fac = this._pcFactors, C = this.twc, Sn = this.tws;
    const filter = (A, nr, stride) => {
      for (let i = 0; i < nr; i++)
        for (let j = 0; j < stride; j++){
          const base = i*nth*stride + j;
          for (let n = 0; n < L; n++){
            XR[n] = A[base + (2*n)*stride];
            XI[n] = A[base + (2*n + 1)*stride];
          }
          const forward = cell3dFft(XR, XI, YR, YI, L, 1, fac, C, Sn, -1, AR, AI);
          const ZR = forward[0], ZI = forward[1];
          for (let m = 0; m <= L; m++){
            const a = m === L ? 0 : m, b = m === 0 ? 0 : L - m;
            const real = m === 0 || m === L;
            const er = (ZR[a] + ZR[b])/2, ei = (ZI[a] - ZI[b])/2;
            const or = (ZI[a] + ZI[b])/2, oi = (ZR[b] - ZR[a])/2;
            HC[m] = m <= M ? er + (or*C[m] + oi*Sn[m]) : 0;
            HS[m] = real || m > M ? 0 : -(ei + (oi*C[m] - or*Sn[m]));
          }
          for (let m = 0; m < L; m++){
            const b = L - m, c = C[m], sn = Sn[m];
            const x1r = HC[m], x1i = m === 0 ? 0 : -HS[m];
            const x2r = HC[b], x2i = b === L ? 0 : -HS[b];
            const er = (x1r + x2r)/2, ei = (x1i - x2i)/2;
            const dr = (x1r - x2r)/2, di = (x1i + x2i)/2;
            const or = dr*c - di*sn, oi = dr*sn + di*c;
            XR[m] = er - oi; XI[m] = ei + or;
          }
          const inverse = cell3dFft(XR, XI, YR, YI, L, 1, fac, C, Sn, 1, AR, AI);
          const FR = inverse[0], FI = inverse[1];
          for (let n = 0; n < L; n++){
            A[base + (2*n)*stride] = FR[n]/L;
            A[base + (2*n + 1)*stride] = FI[n]/L;
          }
        }
    };
    filter(this.u, this.nr + 1, this.nz);
    filter(this.v, this.nr, this.nz);
    filter(this.w, this.nr, this.nz + 1);
    filter(this.eta, this.nr, 1);
    return true;
  }

  prepareAzimuthalState(force = false){
    if (this._bandPrepared && !force) return this;
    if (this.projectAzimuthalModes()){
      this.refreshMetric();
      this.omegaFromW();
      for (let i = 0; i < this.nr; i++)
        for (let k = 0; k < this.nth; k++){
          const e = this.ie(i, k);
          this.Ht[e] = this.om[this.iw(i, k, this.nz)];
        }
    }
    this._bandPrepared = true;
    return this;
  }

  step(dt){
    this.prepareAzimuthalState();
    this.stepBegin(dt);
    this.stepExplicit();
    return this.stepFinish(dt);
  }

  stepBegin(dt){
    if (!(typeof dt === 'number' && Number.isFinite(dt) && dt > 0)) throw new TypeError(
      `dt = ${dt}: a finite positive time step is required.`);
    const nr = this.nr, nth = this.nth, nz = this.nz;
    if (!this._bandPrepared) this.prepareAzimuthalState();
    this._bandPrepared = false;
    this.omegaFromW();
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++) this.Ht[this.ie(i, k)] = this.om[this.iw(i, k, nz)];
    this.surfacePressure(this._ps);
    return this;
  }

  stepExplicit(i0, i1){
    this.viscous(this._lu, this._lv, this._lw, this._bcU, this._bcV, this._bcW, i0, i1);
    this.advect(this._au, this._av, this._aw, i0, i1);
    return this;
  }

  stepFinish(dt){
    if (!(typeof dt === 'number' && Number.isFinite(dt) && dt > 0)) throw new TypeError(
      `dt = ${dt}: a finite positive time step is required.`);
    const nr = this.nr, nth = this.nth, nz = this.nz, nu = this.nu, rho = this.rho;
    const u = this.u, v = this.v, w = this.w;
    const lu = this._lu, lv = this._lv, lw = this._lw;
    const au = this._au, av = this._av, aw = this._aw;

    for (let i = 1; i < nr; i++)
      for (let k = 0; k < nth; k++)
        for (let j = 0; j < nz; j++){
          const c = this.iu(i, k, j);
          u[c] += dt*(nu*lu[c] + au[c]);
        }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++)
        for (let j = 0; j < nz; j++){
          const c = this.iv(i, k, j);
          v[c] += dt*(nu*lv[c] + av[c]);
        }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++)
        for (let j = 1; j <= nz; j++){
          const c = this.iw(i, k, j);
          w[c] += dt*(nu*lw[c] + aw[c]);
        }

    for (let k = 0; k < nth; k++)
      for (let j = 0; j < nz; j++) u[this.iu(nr, k, j)] = 0;      // no penetration at the rim
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++) w[this.iw(i, k, 0)] = 0;      // no slip on the floor
    this.axisU();
    this.omegaFromW();

    this.divergence(u, v, this.om, this._div);
    const scale = rho/dt;
    for (let c = 0; c < this._div.length; c++) this._div[c] *= scale;
    this.p.fill(0);

    this.gradient(this.p, this._gu, this._gv, this._gw, this._ps);
    this.omegaOf(this._gu, this._gv, this._gw, this._gom);
    this.divergence(this._gu, this._gv, this._gom, this._q);
    for (let c = 0; c < this._div.length; c++) this._div[c] -= this._q[c];
    this.solveP(this._div, 1e-11, 400*(nr + nth + nz));

    this.gradient(this.p, this._gu, this._gv, this._gw, this._ps);

    const s2 = dt/rho;
    for (let i = 1; i < nr; i++)
      for (let k = 0; k < nth; k++)
        for (let j = 0; j < nz; j++){
          const c = this.iu(i, k, j);
          u[c] -= s2*this._gu[c];
        }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++)
        for (let j = 0; j < nz; j++){
          const c = this.iv(i, k, j);
          v[c] -= s2*this._gv[c];
        }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++)
        for (let j = 1; j <= nz; j++){
          const c = this.iw(i, k, j);
          w[c] -= s2*this._gw[c];
        }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++) w[this.iw(i, k, 0)] = 0;
    this.axisU();
    this.omegaFromW();

    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const e = this.ie(i, k);
        this.eta[e] += dt*this.om[this.iw(i, k, nz)];
        this.Ht[e] = this.om[this.iw(i, k, nz)];
      }
    this.t += dt;
    this.refreshMetric();
    return this;
  }

  stepLimits(){
    const nr = this.nr, nth = this.nth, nz = this.nz;
    let drMin = Infinity, dzMin = Infinity, Hmin = Infinity;
    for (let i = 0; i < nr; i++) drMin = Math.min(drMin, this.drc[i]);
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const H = this.H[this.ie(i, k)];
        Hmin = Math.min(Hmin, H);
        for (let j = 0; j < nz; j++) dzMin = Math.min(dzMin, H*this.dsc[j]);
      }
    const L = cell3dGridLimits(drMin, dzMin, Hmin, this.rc[0], nth, this.dth, this.g,
                               this.accel, this.gamma, this.rho, this.nu, this.maxAzimuthalMode);

    let adv = 0;
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const r = this.rc[i], H = this.H[this.ie(i, k)];
        for (let j = 0; j < nz; j++){
          const uu = Math.max(Math.abs(this.u[this.iu(i, k, j)]),
                              Math.abs(this.u[this.iu(i+1, k, j)]));
          const vv = Math.max(Math.abs(this.v[this.iv(i, k, j)]),
                              Math.abs(this.v[this.iv(i, k+1, j)]));
          const ww = Math.max(Math.abs(this.w[this.iw(i, k, j)]),
                              Math.abs(this.w[this.iw(i, k, j+1)]));
          adv = Math.max(adv, uu/this.drc[i] + vv/(r*this.dth)
                            + ww/(H*this.dsc[j]));
        }
      }
    return { capillary: L.capillary, viscous: L.viscous,
             advective: adv > 0 ? 1/adv : Infinity,
             gravity: L.gravity,
             kRadial: Math.sqrt(L.kr2), kVertical: Math.sqrt(L.kz2),
             kAzimuthal: Math.sqrt(L.ka2) };
  }

  stableStep(safety){
    const s = safety === undefined ? 0.4 : requireFinitePositive(safety, 'safety');
    const L = this.stepLimits();
    return s*Math.min(L.capillary, L.viscous, L.advective, L.gravity);
  }

  energy(){
    const nr = this.nr, nth = this.nth, nz = this.nz, rho = this.rho, dth = this.dth;
    let ke = 0;
    for (let i = 1; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const vol = this.rf[i]*this.drf[i]*dth*this.Hr[i*nth + this.kw(k)];
        for (let j = 0; j < nz; j++){
          const a = this.u[this.iu(i, k, j)];
          ke += 0.5*rho*a*a*vol*this.dsc[j];
        }
      }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const vol = this.rc[i]*this.drc[i]*dth*this.Hth[i*nth + this.kw(k)];
        for (let j = 0; j < nz; j++){
          const a = this.v[this.iv(i, k, j)];
          ke += 0.5*rho*a*a*vol*this.dsc[j];
        }
      }
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const vol = this.rc[i]*this.drc[i]*dth*this.H[this.ie(i, k)];
        for (let j = 1; j <= nz; j++){
          const a = this.w[this.iw(i, k, j)];
          ke += 0.5*rho*a*a*vol*this.dsf[j];
        }
      }
    const g = this.gravity();
    let hyd = 0;
    for (let i = 0; i < nr; i++)
      for (let k = 0; k < nth; k++){
        const e = this.eta[this.ie(i, k)];
        hyd += 0.5*rho*g*e*e*this.rc[i]*this.drc[i]*dth;
      }
    const cap = this.gamma*this.surfaceExcessArea();
    return { kinetic: ke, hydrostatic: hyd, capillary: cap, total: ke + hyd + cap };
  }

  slopeTerm(i, k, j){ return this.slopeTermOf(this.u, this.v, i, k, j); }
  slopeTermOf(u, v, i, k, j){
    const e = this.ie(i, k), s = this.sf[j];
    if (s === 0) return 0;
    const jm = j === 0 ? 0 : j - 1, jp = j === this.nz ? this.nz - 1 : j;
    const uu = 0.25*(u[this.iu(i, k, jm)] + u[this.iu(i+1, k, jm)]
                   + u[this.iu(i, k, jp)] + u[this.iu(i+1, k, jp)]);
    const vv = 0.25*(v[this.iv(i, k, jm)] + v[this.iv(i, k+1, jm)]
                   + v[this.iv(i, k, jp)] + v[this.iv(i, k+1, jp)]);
    return s*(uu*this.Hdr[e] + (vv/this.rc[i])*this.Hdth[e]);
  }

  omegaOf(u, v, w, out){

    const nr = this.nr, nth = this.nth, nz = this.nz, nw = nz + 1;
    const Hdr = this.Hdr, Hdth = this.Hdth, sfa = this.sf, rc = this.rc;
    for (let i = 0; i < nr; i++){
      const rci = rc[i];
      for (let k = 0; k < nth; k++){
        const e = i*nth + k;
        const hr = Hdr[e], hth = Hdth[e];
        const kp = k + 1 === nth ? 0 : k + 1;
        const bIn = e*nz, bOut = ((i+1)*nth + k)*nz, bK = (i*nth + kp)*nz;
        const bW = e*nw;
        for (let j = 0; j <= nz; j++){
          const c = bW + j, s = sfa[j];
          if (s === 0){ out[c] = w[c]; continue; }
          const jm = j === 0 ? 0 : j - 1, jp = j === nz ? nz - 1 : j;
          const uu = 0.25*(u[bIn + jm] + u[bOut + jm]
                         + u[bIn + jp] + u[bOut + jp]);
          const vv = 0.25*(v[bIn + jm] + v[bK + jm]
                         + v[bIn + jp] + v[bK + jp]);
          out[c] = w[c] - s*(uu*hr + (vv/rci)*hth);
        }
      }
    }
    return out;
  }

}

class FaradayCell3DSurface {
  constructor(o){
    const nr = this.nr = o.nr, nth = this.nth = o.nth;
    if (!(Number.isInteger(nr) && nr >= 4)) throw new RangeError(
      `nr = ${o.nr}: at least four radial cells are needed for the surface stencil.`);
    if (!(Number.isInteger(nth) && nth >= 8 && nth % 2 === 0)) throw new RangeError(
      `nth = ${o.nth}: an even azimuthal count of at least eight is required.`);
    this.R = requireFinitePositive(o.R, 'R');
    this.h = requireFinitePositive(o.h, 'h');
    this.contact = o.contact === undefined ? 'free' : o.contact;
    if (this.contact !== 'free' && this.contact !== 'pinned') throw new TypeError(
      `contact = ${JSON.stringify(this.contact)}: the contact line is either 'free' or 'pinned'.`);
    const rs = o.rStretch === undefined ? 2.2 : requireFinite(o.rStretch, 'rStretch');
    if (rs < 0) throw new RangeError(`rStretch = ${rs}: a negative stretch would cluster cells where the gradients are not.`);
    this.rStretch = rs;
    const RG = cell3dRadialGrid(nr, this.R, rs);
    this.rf = RG.rf; this.rc = RG.rc; this.drc = RG.drc; this.drf = RG.drf; this.rx = RG.rx;
    this.dth = 2*Math.PI/nth;
    const NE = this.NE = nr*nth;
    this.t = 0;
    for (const name of ['eta', 'H', 'Ht', 'Hdr', 'Hdth', 'Edr', 'Edth', 'Tdr', 'Tdth'])
      this[name] = new Float64Array(NE);
    for (const name of ['Hr', 'Er', 'Tr']) this[name] = new Float64Array((nr + 1)*nth);
    for (const name of ['Hth', 'Eth', 'Tth']) this[name] = new Float64Array(nr*nth);
    for (const name of ['Hx', 'Hxr', 'Hxt', 'Ex', 'Exr', 'Ext', 'Tx', 'Txr', 'Txt'])
      this[name] = new Float64Array((nr + 2)*nth);
  }
}
for (const name of ['kw', 'ie', 'refreshSurfaceMetric', 'etaAt', 'etaSlopeAt', 'etaDotSlopeAt', 'Hslope', 'surfaceVelocityAtXY'])
  FaradayCell3DSurface.prototype[name] = FaradayCell3D.prototype[name];

const FARADAY_CELL3D = { CELL3D_G0, FaradayCell3D, FaradayCell3DSurface, cell3dRadialGrid, polyDerivAt, TH_NODE, cell3dFft,
                         cell3dFftFactors, cell3dGridLimits, suggestCell3DGrid,
                         CELL3D_MAX_CELLS, CELL3D_SIZE_NR, CELL3D_SIZE_NZ,
                         CELL3D_SIZE_ZSTRETCH };
if (typeof module !== 'undefined' && module.exports) module.exports = FARADAY_CELL3D;
if (typeof globalThis !== 'undefined') globalThis.FARADAY_CELL3D = FARADAY_CELL3D;
