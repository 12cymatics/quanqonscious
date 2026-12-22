import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";

const require = createRequire(import.meta.url);
const api = require("faraday-cell");

test("package entrypoint and public subpaths expose the simulator modules", () => {
  assert.strictEqual(api.cell3d, require("faraday-cell/cell3d"));
  assert.strictEqual(api.cell3dWasm, require("faraday-cell/cell3d/wasm"));
  assert.strictEqual(api.observation, require("faraday-cell/observation"));
  assert.strictEqual(api.tracers, require("faraday-cell/tracers"));
  assert.strictEqual(api.scene3d, require("faraday-cell/scene3d"));
  assert.strictEqual(api.kernel, require("faraday-cell/kernel"));
  assert.strictEqual(api.disc, require("faraday-cell/disc"));
  assert.strictEqual(api.polynomial, require("faraday-cell/polynomial"));
  assert.strictEqual(api.operators, require("faraday-cell/operators"));
  assert.strictEqual(api.fluid, require("faraday-cell/fluid"));
  const standalone = readFileSync(require.resolve("faraday-cell/standalone.html"), "utf8");
  assert.match(standalone, /<html\b/i);
});

test("the exported nonlinear solver advances a seeded physical surface", () => {
  const { FaradayCell3D } = api.cell3d;
  const simulation = new FaradayCell3D({
    nr: 4,
    nth: 8,
    nz: 4,
    R: 0.01,
    h: 0.003,
    rho: 998,
    nu: 1e-6,
    gamma: 0.072,
    g: 9.80665,
    m: 2
  });

  for (let i = 0; i < simulation.nr; i++) {
    for (let k = 0; k < simulation.nth; k++) {
      simulation.eta[simulation.ie(i, k)] =
        1e-5 *
        (simulation.rc[i] / simulation.R) ** 2 *
        Math.cos(2 * (k + 0.5) * simulation.dth);
    }
  }
  simulation.refreshMetric();

  const initialSurface = Float64Array.from(simulation.eta);
  const dt = simulation.stableStep();
  simulation.step(dt);

  assert.ok(simulation.t > 0);
  assert.ok(simulation.eta.some((value, index) => !Object.is(value, initialSurface[index])));
  assert.ok(Number.isFinite(simulation.maxDivergence()));
  assert.ok(simulation.polynomialBalance());
});
