'use strict';

const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { compileFunction } = require('node:vm');

const file = join(__dirname, '../../cymatic.html');
const html = readFileSync(file, 'utf8');
const begin = html.indexOf('function solverWorker(){');
const end = html.indexOf('\nfunction ensureWorker(', begin);
if (begin < 0 || end <= begin || html.lastIndexOf('function solverWorker(){') !== begin)
  throw new Error('The basin solver could not be identified in cymatic.html.');
const self = {
  FARADAY_LIVE: require('./accelerator.cjs'),
  postMessage(message) {
    if (process.connected) process.send(message);
  },
};
const modules = {
  self,
  FARADAY_KERNEL: require('../../faraday/kernel.js'),
  FARADAY_CELL3D: require('../../dns/faraday-cell3d.js'),
  FARADAY_CELL3D_OBSERVATION: require('../../dns/cell3d-observation.js'),
  FARADAY_CELL3D_TRACERS: require('../../dns/cell3d-tracers.js'),
  VEDIC_FLUID: require('../../dns/vedic-fluid.js'),
  VEDIC_STENCILS: require('../../dns/vedic-stencils.js'),
};
const start = compileFunction(
  '"use strict";\n' + html.slice(begin, end) + '\nsolverWorker();',
  Object.keys(modules),
  { filename: file },
);
start(...Object.values(modules));
process.on('message', (data) => self.onmessage({ data }));
process.once('disconnect', () => {
  self.release?.();
  process.exit(0);
});
if (typeof self.onmessage !== 'function')
  throw new Error('The basin worker did not install its message handler.');
process.send({ ok: true, kind: 'online', device: self.FARADAY_LIVE.device });
