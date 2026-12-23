'use strict';

const { FaradayCell3D } = require('../../dns/faraday-cell3d.js');
const { CELL3D_ARRAYS, CELL3D_GRID, CELL3D_STATE } = require('../../dns/faraday-cell3d-wasm.js');
const native = require('./native.node');
const momentum = require('../../dns/cell3d-cuda.node');
const particles = require('./tracer-cuda.cjs');

class LiveCell extends FaradayCell3D {
  polynomialStepMeasure() {
    return native.measure();
  }
}

function copy(target, source, name) {
  if (
    !(source instanceof Float64Array) ||
    !(target instanceof Float64Array) ||
    target.length !== source.length
  )
    throw new Error('Incompatible field in the native solver: ' + name);
  target.set(source);
}

function packMoments(S) {
  const values = [];
  for (const { start, plan } of S.polynomialOperators.entries) {
    if (plan.n !== 4 || plan.massFactors.length !== plan.n)
      throw new Error('Expected a full-rank four-node depth polynomial.');
    values.push(start, plan.massFactors.length);
    for (const factor of plan.massFactors) {
      if (factor.coefficients.length !== plan.n) throw new Error('Invalid mass factor size.');
      values.push(factor.weight, ...factor.coefficients);
    }
  }
  return Float64Array.from(values);
}

class Accelerator {
  static get device() {
    return native.device;
  }

  constructor(options) {
    const S = (this.js = new LiveCell(options));
    this.t = S.t;
    this.cgIters = 0;
    this.steps = 0;
    this.momentumMs = 0;
    this.viscosityMs = 0;
    this.tracerMs = 0;
    this.projectionMs = 0;
    this.maxResidual = 0;
    const { nr, nth, nz, R, h, rho, nu, gamma, g, dth } = S;
    const { arrays, polynomialData, transportData } = native.open({
      nr,
      nth,
      nz,
      R,
      h,
      rho,
      nu,
      gamma,
      g,
      dth,
      pinned: Number(S.contact === 'pinned'),
      stencilRows: S.polynomialTable.data.length / 35,
      transportRows: S.polynomialTransport.data.length / 35,
    });
    if (arrays.length !== CELL3D_ARRAYS.length)
      throw new Error('Native and browser field tables differ.');
    this.views = Object.fromEntries(CELL3D_ARRAYS.map((key, i) => [key, arrays[i]]));
    for (const key of CELL3D_GRID) copy(this.views[key], S[key], key);
    copy(polynomialData, S.polynomialTable.data, 'stencils');
    copy(transportData, S.polynomialTransport.data, 'transport');
    this.polynomialData = polynomialData;
    this.transportData = transportData;
    S.buildPreconditioner();
    copy(this.views.pcband, S._pcBand, 'pressure preconditioner');
    native.commit(packMoments(S));
    this.device = momentum.open({ ...this.views, nr, nth, nz, dth, table: transportData });
    if (this.device !== native.device)
      throw new Error('The viscosity and momentum CUDA devices differ.');
  }

  pushState() {
    const S = this.js;
    for (const name of CELL3D_STATE) copy(this.views[name], S[name], name);
    for (const name of [
      ...CELL3D_STATE,
      'H',
      'Hr',
      'Hth',
      'Hdr',
      'Hdth',
      'Hx',
      'Hxr',
      'Hxt',
      'Ex',
      'Er',
      'Eth',
      'Edr',
      'Edth',
      'Exr',
      'Ext',
      'Tx',
      'Txr',
      'Txt',
      'Tr',
      'Tth',
      'Tdr',
      'Tdth',
    ]) {
      if (S[name].length !== this.views[name].length)
        throw new Error('Invalid state field ' + name);
      S[name] = this.views[name];
    }
    for (const component of ['P', 'U', 'V', 'W']) {
      const field = 'hcol' + component;
      S['_' + field] = S.FAM[component.toLowerCase()].Hcol = this.views[field];
    }
  }

  refreshMetric() {
    native.refresh();
  }

  startTracers(cloud, observation) {
    this.tracers = particles.open(cloud, observation);
    if (this.tracers.device !== this.device)
      throw new Error('The tracer and momentum CUDA devices differ.');
  }

  step(dt) {
    const S = this.js;
    if (!(dt > 0 && Number.isFinite(dt))) throw new RangeError('Invalid live time step.');
    native.begin(dt, S.g + S.accel * Math.cos(S.omegaD * this.t));
    momentum.launch(this.views);
    const start = performance.now();
    native.viscosity();
    this.viscosityMs += performance.now() - start;
    const ms = momentum.finish(this.views);
    if (!(ms >= 0 && Number.isFinite(ms))) throw new Error('Missing CUDA event timing.');
    this.momentumMs += ms;
    const projectionStart = performance.now();
    const { cgIters, cgResidual } = native.finish();
    this.projectionMs += performance.now() - projectionStart;
    this.cgIters = cgIters;
    this.maxResidual = Math.max(this.maxResidual, cgResidual);
    this.t += dt;
    S.t = this.t;
    S.assertFiniteState('CUDA projection');
  }

  advanceTracers(cloud, observation, nextObservation, dt) {
    const start = performance.now();
    this.tracers.step(cloud, observation, nextObservation, dt);
    this.tracerMs += performance.now() - start;
    this.steps++;
  }

  stats() {
    return {
      device: this.device,
      revision: process.env.FARADAY_REVISION,
      steps: this.steps,
      momentumKernelMs: this.momentumMs,
      viscosityWallMs: this.viscosityMs,
      tracerWallMs: this.tracerMs,
      projectionWallMs: this.projectionMs,
      maxPressureResidual: this.maxResidual,
    };
  }

  release() {
    try {
      this.tracers?.close();
    } finally {
      try {
        momentum.close();
      } finally {
        native.close();
      }
    }
  }
}
module.exports = Accelerator;
