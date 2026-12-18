import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const html = readFileSync(new URL('../cymatic.html', import.meta.url), 'utf8');
const block = html.match(/<script id="startup">([\s\S]*?)<\/script>/);
assert(block, 'startup diagnostics script exists');
assert(html.includes('Not started. Open index.html in a full browser'), 'static preview explains why nothing runs');
assert(html.includes('<noscript>'), 'JavaScript-disabled browsers receive an explicit notice');
assert(html.includes('name="viewport"'), 'mobile viewport is declared');
assert(html.includes('id="runSolverPrimary"'), 'the primary run action is visible above the simulation');
assert(html.includes("$('runSolverPrimary').addEventListener('click', startNonlinearSolver)"),
  'the primary action invokes the same real nonlinear solver as the deck action');
assert(html.includes('let experimentMode = \'general\''), 'general SI mode is the initial experiment');
assert(html.includes('let useSolver = true;'), 'the nonlinear solver path is selected initially');
assert.match(html, /<button data-s="dnscpp" aria-pressed="true">3D Navier–Stokes \(C\+\+\/WASM\)<\/button>/,
  'the exact-parity C++/WebAssembly Navier–Stokes engine is selected initially');
assert.match(html, /let cell3dEngine = 'cpp';/, 'the solver engine state agrees with the selected C++ control');
assert.match(html, /let cell3dThreads = Math\.min\(2, CELL3D_CORES\);/,
  'the default solver thread count is capped at two workers, or one on a single-core browser');
assert.match(html, /<button data-r="pinned" aria-pressed="true">pinned<\/button>/,
  'the supported pinned contact line is selected initially');
const initStart = html.lastIndexOf("$('configurationMode').value");
const initEnd = html.indexOf('requestAnimationFrame(loop)', initStart);
const initialization = html.slice(initStart, initEnd);
assert.match(initialization, /value = 'general'/, 'boot remains in general SI mode');
assert.doesNotMatch(initialization, /data-s="modal".*click|data-r="free".*click|data-v="sand".*click/s,
  'boot does not silently switch to the modal, free-rim, sand diagnostic');
const status = { textContent: '', style: {} }, handlers = new Map();
const context = vm.createContext({
  document: { getElementById: id => { assert.equal(id, 'startupStatus'); return status; } },
  window: { addEventListener: (name, callback) => handlers.set(name, callback) }
});
vm.runInContext(block[1], context);
assert.equal(status.textContent, 'Starting the simulator…');
assert.equal(context.FARADAY_STARTUP.drawn, false);
context.FARADAY_STARTUP.ready();
assert.match(status.textContent, /Interface ready/);
assert.equal(context.FARADAY_STARTUP.drawn, true);
assert.match(html, /updateRunStatus\(clock, inputError\)/, 'solver status is updated from actual worker clocks');
assert.match(html, /Modal diagnostic selected\. This is a reference visualization, not a nonlinear Navier–Stokes result\./,
  'modal-only output is labelled as a diagnostic');
handlers.get('error')({ message: 'required kernel missing' });
assert.match(status.textContent, /required kernel missing/);
assert.match(status.textContent, /No substitute/);
assert.equal(context.FARADAY_STARTUP.failed, true);
context.FARADAY_STARTUP.ready();
assert.match(status.textContent, /required kernel missing/, 'a subsequent frame does not hide the error');
handlers.get('unhandledrejection')({ reason: new Error('worker unavailable') });
assert.match(status.textContent, /worker unavailable/);
assert.equal(context.FARADAY_STARTUP.failed, true);
context.FARADAY_STARTUP.ready();
assert.match(status.textContent, /worker unavailable/, 'the rejected worker remains visible');
const render = html.indexOf('  renderSurface(state);', html.indexOf('function loop(now)'));
const ready = html.indexOf('  FARADAY_STARTUP.ready();', render);
assert(render >= 0 && ready > render, 'ready status follows the draw call');
console.log('Startup diagnostics checks passed, 0 failed');
