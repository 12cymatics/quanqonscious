"use strict";

module.exports = Object.freeze({
  cell3d: require("./dns/faraday-cell3d.js"),
  cell3dWasm: require("./dns/faraday-cell3d-wasm.js"),
  observation: require("./dns/cell3d-observation.js"),
  tracers: require("./dns/cell3d-tracers.js"),
  scene3d: require("./faraday/scene3d.js"),
  kernel: require("./faraday/kernel.js"),
  disc: require("./dns/faraday-disc.js"),
  polynomial: require("./dns/vedic-polynomial.js"),
  operators: require("./dns/vedic-operators.js"),
  fluid: require("./dns/vedic-fluid.js")
});
