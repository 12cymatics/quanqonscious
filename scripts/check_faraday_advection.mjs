import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { verifyAdvectionConvergence } from '../dns/cell3d-advection-convergence.mjs';
const require = createRequire(import.meta.url);
const { FaradayCell3D } = require('../dns/faraday-cell3d.js');
const { FaradayCell3DWasm, CELL3D_STATE } = require('../dns/faraday-cell3d-wasm.js');
const args = process.argv.slice(2);
if (args.length && (args.length !== 1 || args[0] !== '--cuda'))
  throw new Error('Expected --cuda or no arguments.');
const cuda = args.length ? require(process.env.FARADAY_CUDA_ADDON || '../dns/cell3d-cuda.node') : null;
const cell = {
  R: 0.012125,
  h: 0.003,
  rho: 998.2041322005837,
  nu: 1.0035510043427237e-6,
  gamma: 0.07273614042160757,
  g: 9.80665,
};
const errors = [];
function compare(s, au, av, aw) {
  s.advect(au, av, aw);
  const native = new FaradayCell3DWasm(s._options);
  try {
    for (const name of CELL3D_STATE) native.js[name].set(s[name]);
    native.pushState();
    native.refreshMetric();
    const fields = native.advect();
    const reference = [au, av, aw];
    const components = ['radial', 'azimuthal', 'vertical'];
    for (let c = 0; c < 3; c++)
      assert.deepStrictEqual(fields[c], reference[c], 'WebAssembly ' + components[c] + ' advection');
    if (cuda) {
      const { nr, nth, nz, dth } = s;
      cuda.open({ nr, nth, nz, dth, ...native.views, table: native.transportData });
      try {
        const gpu = fields.map((field) => new Float64Array(field.length));
        cuda.launch(native.views);
        cuda.finish({ advU: gpu[0], advV: gpu[1], advW: gpu[2] });
        for (let c = 0; c < 3; c++)
          assert.deepStrictEqual(gpu[c], reference[c], 'CUDA ' + components[c] + ' advection');
      } finally {
        cuda.close();
      }
    }
  } finally {
    native.release();
  }
}
verifyAdvectionConvergence(
  FaradayCell3D,
  cell,
  (passed, label, detail) => {
    if (!passed) errors.push(label + ' ' + detail);
  },
  compare,
);
assert.deepEqual(errors, []);
console.log(
  'Analytic advection refinement and all component arrays agree for ' +
    (cuda ? 'JS, WebAssembly and CUDA' : 'JS and WebAssembly'),
);
