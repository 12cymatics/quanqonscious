/* Browser gate for cymatic.html.

   Every other suite here runs the physics under node. Nothing ran the PAGE,
   and the page is where it is used. That gap cost exactly what a missing gate
   costs: wiring the Navier-Stokes panel in, I left it calling config() at
   construction time, before the renderer's first recompute() had resolved a
   state. config() dereferenced a null state, the TypeError left the top-level
   script, and the three calls at the end of the file -- sprinkle(),
   recompute(), requestAnimationFrame(loop) -- never ran. The page loaded to a
   blank canvas. Every node suite stayed green, because none of them opens the
   page. Two measurements from that run, kept because they are what this file
   exists to notice:

     before the fix   state === null, canvases blank, one uncaught TypeError
     after the fix    k = 1149.1654751695562 m^-1, both canvases drawn,
                      |mu| = 1.02787755, Floquet growth 3.0521 s^-1 against
                      the renderer's Mathieu 3.2397 s^-1, in 8.3 s

   The same run found a second defect neither of us would have seen from the
   source: the page declared no character set. Served or opened without one a
   browser decodes it as windows-1252, and every micron, s^-1, epsilon and mu
   on the deck came back mangled -- the panel's own heading read "|I^1/4|". One
   <meta charset> fixed it, and the check below is what keeps it fixed.

   It drives a real Chromium over the DevTools protocol. Node 22 has a global
   WebSocket and a built-in http server, so this needs no dependency and no
   install -- but it does need a browser, and it REFUSES rather than skipping
   when there is none. A gate that quietly passes on the machine without the
   binary is the bypass this repository's testing rules forbid.

   Run: node dns/check-page.mjs
   Env: CHROME=/path/to/chrome  overrides binary discovery.
   PAGE_GATE_STANDALONE_TRANSPORT=http explicitly runs the same standalone and
   clean-build assertions over loopback HTTP when browser policy blocks file://.
   It does not validate file://; the default remains file and refuses on denial.
*/
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { createReadStream, existsSync, readFileSync, statSync, mkdtempSync,
         rmSync, writeFileSync } from 'node:fs';
import { dirname, join, normalize, extname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { tmpdir } from 'node:os';
import { createRequire } from 'node:module';

const here = dirname(fileURLToPath(import.meta.url));
const REPO = join(here, '..');
const require = createRequire(import.meta.url);
const STANDALONE_TRANSPORT = process.env.PAGE_GATE_STANDALONE_TRANSPORT || 'file';
if (!['file','http'].includes(STANDALONE_TRANSPORT))
  throw new Error('PAGE_GATE_STANDALONE_TRANSPORT must be file or http');
const generatedPages = new Map();

let pass = 0; const failures = [];
function ok(cond, label, detail){
  if (cond){ pass++; console.log('  ok   ' + label); }
  else { failures.push(`${label}${detail ? '  -- ' + detail : ''}`);
         console.log('  FAIL ' + label + (detail ? '  -- ' + detail : '')); }
}
function rel(got, want, decades, label){
  if (!Number.isFinite(got)) return ok(false, label, `got ${got}`);
  const denom = Math.abs(want) > 0 ? Math.abs(want) : 1;
  const err = Math.abs(got - want)/denom;
  ok(err <= Math.pow(10, -decades), label,
     `got ${got}, want ${want}, relative error ${err.toExponential(3)} > 1e-${decades}`);
}
const section = t => console.log('\n' + t);

/* ---- the browser ------------------------------------------------------- */
const CANDIDATES = [
  process.env.CHROME, process.env.CHROMIUM,
  '/opt/pw-browsers/chromium-1194/chrome-linux/chrome',
  '/usr/bin/google-chrome', '/usr/bin/google-chrome-stable',
  '/usr/bin/chromium', '/usr/bin/chromium-browser',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
].filter(Boolean);
const BROWSER = CANDIDATES.find(p => { try { return statSync(p).isFile(); } catch { return false; } });
if (!BROWSER) throw new Error(
  'check-page: no Chromium or Chrome binary found. Tried:\n  '
  + CANDIDATES.join('\n  ')
  + '\nSet CHROME=/path/to/chrome. This refuses rather than skipping: the page '
  + 'defects this file exists to catch are invisible to every other suite here, '
  + 'so a pass without a browser would be a pass that checked nothing.');

/* ---- the repository, over http ----------------------------------------- */
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
                '.json': 'application/json; charset=utf-8', '.css': 'text/css; charset=utf-8' };
/* No charset is sent for .html on purpose. The page must declare its own: a
   header supplied here would mask exactly the mojibake measured above, which
   is what a reader opening the file from disk sees. */
const HTML_TYPE = 'text/html';
function serve(root){
  const srv = createServer((req, res) => {
    const rel = decodeURIComponent(req.url.split('?')[0]);
    if (generatedPages.has(rel)){
      res.writeHead(200, { 'Content-Type': HTML_TYPE });
      return res.end(generatedPages.get(rel));
    }
    const p = join(root, normalize(rel).replace(/^(\.\.[/\\])+/, ''));
    /* The browser asks for /favicon.ico unprompted. Answering 204 keeps the
       harness from manufacturing a resource error the page did not cause. */
    if (rel === '/favicon.ico'){ res.writeHead(204); return res.end(); }
    if (!p.startsWith(root) || !existsSync(p) || !statSync(p).isFile()){
      res.writeHead(404); return res.end('not found');
    }
    const e = extname(p);
    res.writeHead(200, { 'Content-Type': e === '.html' ? HTML_TYPE : (TYPES[e] || 'application/octet-stream') });
    createReadStream(p).pipe(res);
  });
  return new Promise(r => srv.listen(0, '127.0.0.1', () => r({ srv, port: srv.address().port })));
}

/* ---- DevTools protocol ------------------------------------------------- */
class Browser {
  static async launch(){
    const profile = mkdtempSync(join(tmpdir(), 'checkpage-'));
    const port = 9400 + Math.floor(Math.random()*400);
    /* THE GPU IS ENABLED, and --disable-gpu is gone, because the page now has a GPU
       renderer and a browser with no GPU could not test it: with --disable-gpu,
       WebGL2 is simply absent. Measured in this container -- --disable-gpu gives no
       webgl2 context at all; without it, one is there.

       Chrome has no working --enable-gpu switch: using the GPU is the default, and
       what has to be done is to stop disabling it. --enable-unsafe-swiftshader is
       there for the machines with no GPU at all -- GitHub's runners, and the
       container this was written in. On those Chrome no longer falls back to its
       software GPU, SwiftShader, for WebGL unless told it may, so without this flag
       CI would have no WebGL2 and the GPU section would refuse. On a machine WITH a
       GPU the flag changes nothing and the real one is used. The section reports
       which renderer it got, so a pass on SwiftShader is never mistaken for a pass
       on hardware. */
    const proc = spawn(BROWSER, [
      '--headless=new', '--no-sandbox', '--disable-dev-shm-usage', '--enable-unsafe-swiftshader',
      '--hide-scrollbars', '--window-size=1400,1100', '--force-device-scale-factor=1',
      `--user-data-dir=${profile}`, `--remote-debugging-port=${port}`, 'about:blank'
    ], { stdio: ['ignore', 'pipe', 'pipe'] });
    let err = '';
    proc.stderr.on('data', d => { err += d; });
    let wsUrl = null;
    for (let i = 0; i < 160 && !wsUrl; i++){
      try {
        const r = await fetch(`http://127.0.0.1:${port}/json/version`);
        if (r.ok) wsUrl = (await r.json()).webSocketDebuggerUrl;
      } catch { /* not listening yet */ }
      if (!wsUrl) await new Promise(r => setTimeout(r, 250));
    }
    if (!wsUrl) throw new Error(`check-page: ${BROWSER} never opened a debugging port.\n${err}`);
    const ws = new WebSocket(wsUrl);
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = e => rej(new Error('ws: ' + e.message)); });
    return new Browser(proc, ws, profile);
  }
  constructor(proc, ws, profile){
    this.proc = proc; this.ws = ws; this.profile = profile;
    this.n = 0; this.pending = new Map(); this.listeners = [];
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.id !== undefined){
        const p = this.pending.get(m.id); this.pending.delete(m.id);
        if (m.error) p.rej(new Error(JSON.stringify(m.error))); else p.res(m.result);
      } else for (const f of this.listeners) f(m);
    };
  }
  send(method, params = {}, sessionId){
    const id = ++this.n;
    return new Promise((res, rej) => {
      this.pending.set(id, { res, rej });
      this.ws.send(JSON.stringify({ id, method, params, sessionId }));
    });
  }
  close(){
    try { this.ws.close(); } catch {}
    try { this.proc.kill('SIGKILL'); } catch {}
    try { rmSync(this.profile, { recursive: true, force: true }); } catch {}
  }
}

class Page {
  static async open(browser, url){
    const { targetId } = await browser.send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await browser.send('Target.attachToTarget', { targetId, flatten: true });
    const page = new Page(browser, sessionId);
    browser.listeners.push(m => {
      if (m.sessionId !== sessionId) return;
      if (m.method === 'Runtime.consoleAPICalled')
        page.console.push(m.params.type + ': ' + m.params.args
          .map(a => a.value ?? a.description ?? a.type).join(' '));
      if (m.method === 'Runtime.exceptionThrown')
        page.errors.push(m.params.exceptionDetails.exception?.description
          || m.params.exceptionDetails.text);
      if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error')
        page.logErrors.push(m.params.entry.text + ' @' + (m.params.entry.url || ''));
    });
    await page.cmd('Runtime.enable');
    await page.cmd('Log.enable');
    await page.cmd('Page.enable');
    const navigation = await page.cmd('Page.navigate', { url });
    if (navigation.errorText) throw new Error(
      `check-page: navigation to ${url} failed: ${navigation.errorText}. No page assertions ran for this URL.`);
    return page;
  }
  constructor(browser, sessionId){
    this.browser = browser; this.sessionId = sessionId;
    this.console = []; this.errors = []; this.logErrors = [];
  }
  cmd(m, p){ return this.browser.send(m, p, this.sessionId); }
  async eval(expression, awaitPromise = false){
    const r = await this.cmd('Runtime.evaluate',
      { expression, returnByValue: true, awaitPromise });
    if (r.exceptionDetails) throw new Error('page eval threw: '
      + (r.exceptionDetails.exception?.description || r.exceptionDetails.text));
    return r.result.value;
  }
  json(expression){ return this.eval(`JSON.stringify(${expression})`).then(JSON.parse); }
  async waitFor(expression, ms, what){
    const t0 = Date.now();
    for (;;){
      if (await this.eval(expression)) return (Date.now() - t0)/1000;
      if (Date.now() - t0 > ms) throw new Error(`check-page: timed out after ${ms} ms waiting for ${what}`);
      await new Promise(r => setTimeout(r, 250));
    }
  }
  async shot(path){
    const r = await this.cmd('Page.captureScreenshot', { format: 'png' });
    writeFileSync(path, Buffer.from(r.data, 'base64'));
  }
}

/* ---- the panel's solver settings, pinned -------------------------------
   The node reference below must solve the SAME problem the page does, without
   asking the page what that is -- otherwise it would agree with a wrong
   mapping. The grid is no longer a constant to pin: the panel sizes it to the
   mode, so what is pinned is the SIZING CALL, and the node side runs the same
   search on the same arguments and must land on the same grid. The physical
   numbers (k, depth, drive, acceleration, water) come from the renderer's own
   resolved state and are mapped here independently. */
const GRID_SRC = 'FARADAY_DISC.suggestGrid({';
const GRID_SRC2 = 'omegaResponse: c.omegaD/2, omegaDrive: c.omegaD';
const PAGE_SRC = readFileSync(join(REPO, 'cymatic.html'), 'utf8');

/* the drive period must divide into a whole number of steps at this dt for the
   node and browser runs to be the same map; floquet() rounds, so both round
   identically and this is only asserted to have a sane value. */
const FLOQUET = require(join(REPO, 'dns', 'faraday-floquet.js'));
const DISC = require(join(REPO, 'dns', 'faraday-disc.js'));
const KERNEL = require(join(REPO, 'faraday', 'kernel.js'));

/* The box the panel would solve, mapped here from the renderer's own resolved
   state rather than read back off the page. If the page's own mapping were wrong
   the two would disagree, which is the point. */
function configFrom(s){
  const c = { R: s.cellDiameterMm/2000, h: s.depthMm/1000,
              rho: s.rho, nu: s.nu, gamma: s.sigma,
              m: s.modeM, k: s.modeK,
              omegaD: 2*Math.PI*s.freq, accel: s.accelAssumed,
              contact: s.rim === 'pinned' ? 'pinned' : 'free' };
  /* The same search the panel runs, on the same arguments. If the page sized its
     grid differently the two would solve different problems, and the |mu|
     comparison below would fail rather than quietly comparing them. */
  const g = DISC.suggestGrid({
    m: c.m, k: c.k, R: c.R, h: c.h, rho: c.rho, nu: c.nu, gamma: c.gamma,
    contact: c.contact, omegaResponse: c.omegaD/2, omegaDrive: c.omegaD,
    profile: r => KERNEL.besselJ(c.m, c.k*r) });
  if (g.unreachable) throw new Error(
    'check-page: no grid on the ladder carries the renderer default mode, so the '
    + 'panel will refuse and there is nothing to compare. That is a change in the '
    + 'default state or in the gates, not a browser problem.');
  c.nr = g.nr; c.nz = g.nz; c.rStretch = g.rStretch; c.zStretch = g.zStretch;
  c.grid = g;
  return c;
}

function seedFor(c){
  const rf = DISC.gradeToEnd(c.nr, c.R, c.rStretch);
  const eta0 = new Float64Array(c.nr);
  for (let i = 0; i < c.nr; i++)
    eta0[i] = KERNEL.besselJ(c.m, c.k*0.5*(rf[i] + rf[i+1]));
  return eta0;
}

/* ---- run --------------------------------------------------------------- */
const { srv, port } = await serve(REPO);
const browser = await Browser.launch();
const built = join(tmpdir(), 'cymatic-standalone-checkpage.html');
const cleanBuilt = join(tmpdir(), 'cymatic-clean-checkpage.html');
const generatedUrl = (path, file) => STANDALONE_TRANSPORT === 'file'
  ? `file://${file}` : `http://127.0.0.1:${port}${path}`;
console.log(`standalone/clean transport: ${STANDALONE_TRANSPORT}`
  + (STANDALONE_TRANSPORT === 'http' ? ' (explicit HTTP scope; file:// is not validated)' : ''));
let nodeRef = null;          // {muMax, growth} from the node solver
let servedMu = null;         // |mu| the served page reported

async function checkGeneralPending(page){
  const opened = await page.json(`({ experimentMode, useSolver, rim, view,
    overlay: getComputedStyle(document.getElementById('solverOverlay')).display !== 'none' })`);
  ok(opened.experimentMode === 'general' && opened.useSolver && opened.rim === 'pinned'
     && opened.view === 'sand' && opened.overlay,
     'the page opens on the nonlinear NS sand view with its pinned rim and pending-frame overlay',
     JSON.stringify(opened));
  await page.eval(`document.querySelector('#viewSeg [data-v="height"]').click();
    document.getElementById('configurationMode').value = 'general';
    document.getElementById('configurationMode').dispatchEvent(new Event('change', {bubbles:true}));
    document.querySelector('#rimSeg [data-r="pinned"]').click();
    document.querySelector('#srcSeg [data-s="dnscpp"]').click();
    recompute(); true`);
  const pending = await page.json(`({ experimentMode, experiment: !!state.experiment,
    rim, useSolver, solverRequested, have: CELL3D.clocks().have,
    comparePaper, signature: 'visualSignature' in state,
    empty: [ETA, IMF, NX, NY].every(a => a.every(v => v === 0)),
    overlay: getComputedStyle(document.getElementById('solverOverlay')).display !== 'none' })`);
  ok(pending.experimentMode === 'general' && pending.experiment,
     'the default experiment uses independent physical inputs', JSON.stringify(pending));
  ok(pending.rim === 'pinned' && pending.useSolver,
     'the default surface is the nonlinear solver with a pinned rim', JSON.stringify(pending));
  ok(!pending.solverRequested && !pending.have && pending.empty && pending.overlay,
     'before an explicit run no worker frame or substitute modal surface is displayed', JSON.stringify(pending));
  ok(!pending.comparePaper && pending.signature === false,
     'the pending nonlinear field has no reference-atlas texture or comparator enabled', JSON.stringify(pending));
  const exportError = await page.eval(`(async () => {
    try { await exportImage(129, () => {}); return ''; }
    catch (e){ return e.message; }
  })()`, true);
  ok(/No nonlinear solver frame/.test(exportError),
     'export refuses a nonlinear run without a frame instead of exporting a modal substitute', exportError);

  const physical = await page.json(`(() => {
    globalThis.__savedPhysicalInputs = [...document.querySelectorAll('#generalInputs input')]
      .map(e => [e.id, e.value]);
    globalThis.__savedPhysicalFrequency = freq;
    for (const [id, value] of [['expDiameter',35],['expDepth',5],['expRho',1100],
      ['expMu',.0022],['expSigma',.05],['expGravity',1.62],['expAccel',.3]])
      document.getElementById(id).value = String(value);
    document.getElementById('expAccel').dispatchEvent(new Event('change', {bubbles:true}));
    setFreq(23.75); recompute();
    return { diameter: state.cellDiameterMm, depth: state.depthMm, rho: state.water.rho,
      nu: state.water.nu, sigma: state.water.sigma, gravity: state.gravity,
      acceleration: state.accelAssumed, frequency: freq, error: document.getElementById('experimentError').textContent };
  })()`);
  for (const [key, want] of Object.entries({diameter:35, depth:5, rho:1100,
    nu:.0022/1100, sigma:.05, gravity:1.62, acceleration:.3, frequency:23.75}))
    rel(physical[key], want, 14, `general ${key} reaches the physical configuration without preset clamping`);
  ok(physical.error === '', 'valid independent SI inputs are accepted', physical.error);
  const invalid = await page.json(`(() => {
    const e = document.getElementById('expRho'); e.value = '-1';
    e.dispatchEvent(new Event('change', {bubbles:true}));
    setFreq(24.25);
    document.getElementById('runSolver').click();
    return {input:e.value, accepted:generalInput.rho, error:document.getElementById('experimentError').textContent,
      requested:solverRequested, have:CELL3D.clocks().have};
  })()`);
  ok(invalid.input === '-1' && invalid.accepted === 1100 && invalid.error.length > 0
     && !invalid.requested && !invalid.have,
     'an invalid density still prevents a run after editing frequency, with no clamp or replacement value', JSON.stringify(invalid));
  await page.eval(`for (const [id,value] of __savedPhysicalInputs) document.getElementById(id).value = value;
    document.getElementById('expRho').dispatchEvent(new Event('change', {bubbles:true}));
    setFreq(__savedPhysicalFrequency); recompute(); true`);
}

async function checkPage(url, name, expectInline, clean = false){
  section(`${name}  (${url.replace(/^http:\/\/127\.0\.0\.1:\d+/, '')})`);
  const page = await Page.open(browser, url);
  try {
    await page.waitFor('typeof state === "object" && state !== null', 30000,
                       'the renderer to resolve a state');
  } catch (error){
    throw new Error(`${error.message}\nBrowser exceptions: ${JSON.stringify(page.errors)}\n`
      + `Resource failures: ${JSON.stringify(page.logErrors)}\nConsole: ${JSON.stringify(page.console)}`);
  }

  await checkGeneralPending(page);
  /* The retained Floquet and modal drawing fixtures explicitly select their
     reference apparatus and free linear contact condition. Those diagnostics
     are separate from the default pinned nonlinear experiment. */
  await selectReferenceModal(page);

  /* 1. the page declares its own character set */
  const cs = await page.json(`{
    characterSet: document.characterSet,
    deck: document.body.innerText,
    label: document.querySelector('#dnsRun') ? document.querySelector('#dnsRun')
             .closest('.pnl, section, div').textContent.slice(0, 200) : '' }`);
  ok(cs.characterSet === 'UTF-8',
     'the page declares UTF-8 rather than leaving the browser to guess',
     `document.characterSet = ${cs.characterSet}`);
  ok(cs.deck.includes('µm') && !cs.deck.includes('Âµ'),
     'micron survives decoding', `no clean µm in the rendered text`);
  ok(cs.deck.includes('s⁻¹') && !cs.deck.includes('sâ'),
     'inverse seconds survives decoding');

  /* 2. the top-level script ran to the end */
  const s = await page.json(`{
    wavenumber: state.wavenumber, onsetGrowth: state.onset.growth,
    accelAssumed: state.accelAssumed, responseHz: state.responseHz,
    rho: state.water.rho, nu: state.water.nu, sigma: state.water.sigma,
    freq: freq, depthMm: depth, cellDiameterMm: state.cellDiameterMm,
    rim: rim,
    modeM: state.nearestTheoryModes[0].m, modeK: state.nearestTheoryModes[0].k,
    modeN: state.nearestTheoryModes[0].n,
    grains: (() => { let n = 0; for (let i = 0; i < NP; i++) if (PX[i] !== 0) n++; return n; })(),
    grainTotal: NP,
    frames: typeof lastBuild === 'number' ? lastBuild : null }`);
  for (const [k, v] of Object.entries(s))
    if (k !== 'grains' && k !== 'grainTotal' && k !== 'frames' && k !== 'rim')
      ok(Number.isFinite(v) && v !== 0, `state.${k} is a finite nonzero number`, `${k} = ${v}`);
  ok(s.rim === 'free' || s.rim === 'pinned', 'the contact line control has a value',
     String(s.rim));
  /* PX is a Float32Array of zeros until sprinkle() places the grains, and
     sprinkle() is the first of the three statements that follow the panel at
     the end of the file. If the panel throws, PX is still all zeros. */
  ok(s.grains === s.grainTotal,
     'sprinkle() ran, so the statements after the panel were reached',
     `${s.grains} of ${s.grainTotal} grains placed`);
  ok(s.frames >= 0, 'the animation loop is running', `lastBuild = ${s.frames}`);

  /* 3. both canvases actually drew.
     NAMED, not every canvas on the page -- and that is load bearing. Taking a 2D
     context is not a read: it CLAIMS the canvas for good, and a canvas holds one kind
     of context for its whole life. This used to walk every canvas, and when the GPU
     canvas #cgl arrived the walk took a 2D context on it before the GPU renderer
     could take WebGL2, so "choosing GPU" then found no WebGL2 context at all and the
     GPU section failed for a reason that was the test's own. #cgl is checked by the
     GPU section instead, through WebGL's own readPixels. */
  const px = await page.json(`['c', 'sc'].map(id => document.getElementById(id)).filter(Boolean).map(cv => {
    const g = cv.getContext('2d');
    const d = g.getImageData(0, 0, cv.width, cv.height).data;
    let nz = 0; const seen = new Set();
    for (let i = 0; i < d.length; i += 4){
      if (d[i] || d[i+1] || d[i+2]) nz++;
      seen.add((d[i] << 16) | (d[i+1] << 8) | d[i+2]);
    }
    return { id: cv.id, w: cv.width, h: cv.height, nz, distinct: seen.size };
  })`);
  ok(px.length >= 2, `the page has both canvases`, `found ${px.length}`);
  for (const c of px){
    ok(c.nz > 0.02*c.w*c.h, `canvas #${c.id} is not blank`,
       `${c.nz} non-black of ${c.w*c.h} pixels`);
    ok(c.distinct > 8, `canvas #${c.id} carries a field, not a flat fill`,
       `${c.distinct} distinct colours`);
  }

  /* 4. the panel's inputs are the renderer's state, mapped */
  ok(PAGE_SRC.includes(GRID_SRC) && PAGE_SRC.includes(GRID_SRC2),
     'the page still uses the discretisation this gate solves against',
     `cymatic.html must contain "${GRID_SRC}" and "${GRID_SRC2}"`);
  const c = configFrom(s);
  const cells = await page.json(`(() => {
    const o = {};
    for (const d of document.querySelectorAll('#dnsInput > div'))
      o[d.querySelector('.k').textContent] = d.querySelector('.v').textContent;
    return o; })()`);
  ok(Object.keys(cells).length === 9, 'the panel shows its nine inputs',
     `${Object.keys(cells).length} cells: ${Object.keys(cells).join(' | ')}`);
  rel(parseFloat(cells['cell radius R']), c.R*1000, 4,
      'the radius shown is half the cell diameter, in mm');
  rel(parseFloat(cells['depth h']), c.h*1000, 3, 'the depth shown is the layer depth in mm');
  rel(parseFloat(cells['drive ω_d']), c.omegaD/(2*Math.PI), 3, 'the drive shown is ω_d/2π');
  rel(parseFloat(cells['acceleration a']), c.accel, 3, 'the acceleration shown is the assumed drive');
  rel(parseFloat(cells['ν']), c.nu, 3, 'the viscosity shown is the water model’s ν');
  rel(parseFloat(cells['γ surface tension']), c.gamma, 4,
      'the surface tension shown is the water model’s σ');
  ok(parseInt(cells['azimuthal mode m'], 10) === c.m,
     'the azimuthal mode shown is the renderer’s own dominant mode',
     `${cells['azimuthal mode m']} against m = ${c.m}`);
  ok(cells['azimuthal mode m'].includes(`${2*c.m}-fold`),
     'and it is labelled with the fold count that mode produces',
     cells['azimuthal mode m']);
  ok(cells['contact line'] === c.contact,
     'the contact line shown is the one the control selects', cells['contact line']);
  if (clean)
    ok(cells['grid'] === '—',
       'before a run the clean panel shows no grid, rather than naming one it has not '
       + 'measured', cells['grid']);
  else
    ok(/sized to the mode when you press run/.test(cells['grid']),
       'before a run the panel says the grid is sized to the mode, rather than '
       + 'naming one it has not measured', cells['grid']);

  /* 5. inline versus fetched solver source */
  const tags = await page.json(`[...document.querySelectorAll('script')].map(t => ({
    id: t.id, src: t.getAttribute('src') || '', inline: t.textContent.trim().length }))`);
  const dns = tags.filter(t =>
    ['dnsSolver', 'dnsDisc', 'dnsDiscWasm', 'dnsFloquet'].includes(t.id));
  ok(dns.length === 4, 'all four solver scripts are present and carry their ids',
     dns.map(t => t.id).join(','));
  /* The compiled period map. Inline base64 in the single-file build; fetched
     beside the page in the checkout, where the tag is empty. */
  const b64 = tags.filter(t => t.id === 'dnsWasmBase64');
  ok(b64.length === 1, 'the page has the tag the compiled period map lands in',
     `${b64.length} tags with id dnsWasmBase64`);
  if (expectInline)
    ok(b64[0].inline > 20000,
       'the single-file build carries the compiled period map inline',
       `${b64[0].inline} characters`);
  else
    ok(b64[0].inline === 0,
       'the checkout leaves it empty and fetches dns/faraday_disc.wasm',
       `${b64[0].inline} characters`);
  for (const t of dns){
    if (expectInline)
      ok(t.inline > 1000 && t.src === '',
         `#${t.id} carries its source inline in the single-file build`,
         `src=${t.src} inline=${t.inline}`);
    else
      ok(t.src !== '' && t.inline === 0,
         `#${t.id} is loaded from ${t.src} in the checkout`,
         `src=${t.src} inline=${t.inline}`);
  }
  if (expectInline)
    ok(tags.every(t => t.src === ''), 'the single-file build fetches no script at all',
       tags.filter(t => t.src).map(t => t.src).join(','));

  /* 6. the panel solves, and its answer is the solver's answer */
  await page.eval(`document.getElementById('dnsRun').click(), true`);
  const secs = await page.waitFor(
    `document.getElementById('dnsOut').innerHTML !== '' `
    + `|| /did not run/.test((document.getElementById('dnsNote') || {}).textContent)`,
    420000, 'the Floquet solve to finish');
  const res = await page.json(`(() => {
    const o = {};
    for (const d of document.querySelectorAll('#dnsOut > div'))
      o[d.querySelector('.k').textContent] = d.querySelector('.v').textContent;
    /* the clean build has no note: a refusal there is the verdict cell's */
    const n = document.getElementById('dnsNote');
    return { cells: o, note: n ? n.textContent : (o.verdict || ''),
             btn: document.getElementById('dnsRun').textContent }; })()`);
  ok(!/did not run/.test(res.note), 'the worker ran rather than refusing', res.note.slice(0, 200));
  ok(res.btn === 'run', 'the button returns to rest afterwards', res.btn);
  const mu = parseFloat(res.cells['|μ| largest Floquet multiplier']);
  const growth = parseFloat(res.cells['Floquet growth (disc)']);
  ok(Number.isFinite(mu) && mu > 0, 'the panel reports a positive multiplier', String(mu));

  if (!nodeRef){
    /* computed here, from the state probed out of the page and the mapping
       written in configFrom -- not by asking the page what to solve. */
    const t0 = Date.now();
    /* Engine 'wasm' here too: dns/check-disc.mjs compares the JavaScript and
       WebAssembly period maps under normalized field-error tolerances. This gate
       checks that the page and Node solve the same Floquet input with the same
       engine, not that independently evaluated floating-point trajectories are
       identical. */
    nodeRef = FLOQUET.floquetDisc({ ...c, eta0: seedFor(c), krylov: 16,
                                    engine: 'wasm', grid: undefined });
    console.log(`       node reference: |mu| = ${nodeRef.muMax.toFixed(10)} +/- `
      + `${nodeRef.muSpread.toExponential(2)}, growth ${nodeRef.growth.toFixed(6)} `
      + `s^-1, krylov ${nodeRef.krylov}, ${((Date.now()-t0)/1000).toFixed(1)} s`);
  }
  /* Eight decimals is what the panel prints, so that is what can be compared;
     the underlying agreement is tighter. Any real disagreement -- a different
     cell, a different mode number, a dropped factor -- moves the first digits.
     This is NOT the cluster width: both sides run the same code on the same
     inputs, so they must agree to rounding, whatever the width of the physical
     answer. */
  rel(mu, nodeRef.muMax, 7, `the panel's |μ| is the solver's |μ| (${mu})`);
  rel(growth, nodeRef.growth, 4, `the panel's growth rate is ln|μ| over the drive period`);
  ok(Math.abs(growth - Math.log(mu)/(2*Math.PI/c.omegaD)) < 5e-4*Math.abs(growth),
     'the growth shown is ln|μ| over one drive period, recomputed from the |μ| shown',
     `${growth} vs ${Math.log(mu)/(2*Math.PI/c.omegaD)}`);
  /* The grid the panel actually solved on, now that it has one, against the grid
     the same search picks here. A page that sized differently would have solved a
     different problem, and the |mu| comparison above would have caught it -- this
     says WHICH way it went wrong when it does. */
  const shownGrid = await page.json(`(() => {
    for (const d of document.querySelectorAll('#dnsInput > div'))
      if (/^grid/.test(d.querySelector('.k').textContent))
        return d.querySelector('.v').textContent;
    return null; })()`);
  ok(shownGrid !== null && shownGrid.startsWith(`${c.nr} × ${c.nz}`),
     `after the run the grid shown is the grid the sizing picks (${c.nr} × ${c.nz})`,
     String(shownGrid));
  ok(/graded r /.test(String(shownGrid)) && String(shownGrid).includes(`z ${c.zStretch}`),
     'and it names the grading it was sized with', String(shownGrid));
  ok(/C\+\+/.test(res.cells['period map ran in'] || ''),
     'the panel says the period map ran in C++, because that is what it asked for',
     String(res.cells['period map ran in']));
  ok(/drift /.test(res.cells['Krylov dimension used'] || ''),
     'and reports how far the leading modulus was still moving',
     String(res.cells['Krylov dimension used']));
  const opErr = await page.json(`(() => {
    for (const d of document.querySelectorAll('#dnsInput > div'))
      if (/surface operator error/.test(d.querySelector('.k').textContent))
        return parseFloat(d.querySelector('.v').textContent);
    return null; })()`);
  ok(Number.isFinite(opErr) && opErr <= 1.0,
     'the surface operator error it reports is within the one per cent it gates on',
     `${opErr} %`);

  const mathieu = parseFloat(res.cells['deck (Mathieu) growth']);
  rel(mathieu, s.onsetGrowth, 4, 'the Mathieu figure beside it is the deck’s own onset growth');
  const diff = parseFloat(res.cells['the two disagree by']);
  rel(diff, nodeRef.growth - s.onsetGrowth, 2,
      `the disagreement shown is the difference of the two growth rates (${diff} s^-1)`);
  ok(res.cells['the two disagree by'].includes('in sign')
       === (Math.sign(nodeRef.growth) !== Math.sign(s.onsetGrowth)),
     'and it says so when the two disagree in sign, which at the default state they do',
     res.cells['the two disagree by']);
  ok(res.cells['verdict'].includes('stable'),
     'the verdict names a side', res.cells['verdict']);
  const layers = res.cells['cells inside δ'];
  ok(/floor [\d.]+ · surface [\d.]+ · rim [\d.]+/.test(layers),
     'the panel reports how much of each Stokes layer the grid actually resolved, '
     + 'rather than claiming the damping without it', layers);
  console.log(`       panel: |mu| ${mu}, growth ${growth} s^-1 against the deck's `
    + `Mathieu ${mathieu} s^-1, ${diff} s^-1 apart, in ${secs.toFixed(1)} s`);
  console.log(`       ${layers}`);
  if (servedMu === null) servedMu = mu;
  else ok(mu === servedMu,
    'the single-file build and the checkout report the same multiplier to the digit',
    `${mu} vs ${servedMu}`);

  /* 7. the panel's inputs follow the controls
     This is what the construction-time call could not do: showInput ran once,
     at load, so every cell went stale the moment the drive moved. */
  const before = parseFloat(cells['drive ω_d']);
  await page.eval(`freq = ${Math.round(s.freq) + 40}; dirty = true; true`);
  await page.waitFor(
    `parseFloat([...document.querySelectorAll('#dnsInput > div')]`
    + `.find(d => d.querySelector('.k').textContent === 'drive ω_d')`
    + `.querySelector('.v').textContent) !== ${before}`, 15000,
    'the panel to follow the drive control');
  const after = await page.eval(
    `parseFloat([...document.querySelectorAll('#dnsInput > div')]`
    + `.find(d => d.querySelector('.k').textContent === 'drive ω_d')`
    + `.querySelector('.v').textContent)`);
  rel(after, Math.round(s.freq) + 40, 3,
      'moving the drive moves the box the panel would solve', `${before} then ${after}`);

  /* 7b. the drive amplitude reads in the unit it is in. Above 1000 mV it read "1.41 k mV", a
     kilo-millivolt; it is a volt. The slider is logarithmic, so these four positions are 32 mV,
     180 mV, 1.41 V and 63.10 V, and the page is put back where it was. */
  const ampRead = await page.json(`(() => {
    const a = document.getElementById('a'), was = a.value, out = [];
    for (const v of [0, 229, 500, 1000]){
      a.value = String(v); a.dispatchEvent(new Event('input', { bubbles: true }));
      out.push(document.getElementById('av').parentElement.textContent.trim());
    }
    a.value = was; a.dispatchEvent(new Event('input', { bubbles: true }));
    out.push(document.getElementById('av').parentElement.textContent.trim());
    return out;
  })()`);
  ok(JSON.stringify(ampRead) === JSON.stringify(['32 mV', '180 mV', '1.41 V', '63.10 V', '180 mV']),
     'the drive amplitude reads in millivolts below a volt and in volts above, never "k mV", '
     + 'and goes back to 180 mV', JSON.stringify(ampRead));

  /* 8. nothing threw
     The font stylesheet is the one allowed failure: it is a remote Google
     Fonts request, this suite runs with no network by design, and a missing
     webfont changes no number on the page. Every other error counts. */
  const fontOnly = t => /fonts\.(googleapis|gstatic)\.com/.test(t);
  ok(page.errors.length === 0, 'no uncaught exception reached the page',
     page.errors.join(' | ').slice(0, 400));
  ok(page.console.filter(t => /^error/.test(t)).length === 0,
     'nothing logged an error to the console',
     page.console.filter(t => /^error/.test(t)).join(' | ').slice(0, 400));
  ok(page.logErrors.filter(t => !fontOnly(t)).length === 0,
     'no resource failed to load but the webfont',
     page.logErrors.filter(t => !fontOnly(t)).join(' | ').slice(0, 400));
  if (clean){
    /* Read here, after the load and the Floquet run and before any section below
       breaks something on purpose: a lost GPU context or a killed thread is a
       failure the box is right to show. */
    const st = await page.json(`(s => ({ hidden: s.hidden, text: s.textContent,
      drawn: FARADAY_STARTUP.drawn, failed: FARADAY_STARTUP.failed }))(document.getElementById('startupStatus'))`);
    ok(st.hidden && st.text === '' && st.drawn && !st.failed,
       'the clean page drew, and its startup box is there, empty and hidden, with no failure to show',
       JSON.stringify(st));
  }

  await page.shot(join(tmpdir(), `check-page-${name.replace(/\W+/g, '-')}.png`));
  return page;
}

async function selectReferenceModal(page){
  await page.eval(`document.getElementById('configurationMode').value = 'reference';
    document.getElementById('configurationMode').dispatchEvent(new Event('change', {bubbles:true}));
    document.querySelector('#srcSeg [data-s="modal"]').click();
    document.querySelector('#rimSeg [data-r="free"]').click();
    document.getElementById('comparePaper').checked=true;
    document.getElementById('comparePaper').dispatchEvent(new Event('change',{bubbles:true}));
    recompute(); true`);
}

/* ---- the solver actually draws, which loading the page does not prove -------
   Everything above establishes that the page comes up and logs nothing. This turns
   the surface source over to dns/faraday-cell3d.js, waits for the worker's first
   frame, and then checks the thing that matters: that the raster the page renders IS
   the solver's surface and not a leftover modal pattern that happens to be on screen.

   The comparison is made in the page, against the page's own resampling vessel, at
   pixel positions chosen across the disc. If buildSurface had run instead of the
   solver path -- or if the solver path had silently fallen back -- ETA would hold a
   normalised modal sum and the residual would be of order one, not of order the
   normalisation's own rounding. */
async function checkSolverDraws(page){
  section('the surface drawn from the three-dimensional solver');

  const before = await page.json('({ src: document.querySelector("#srcSeg [data-s=\'modal\']")'
    + '.getAttribute("aria-pressed"), useSolver })');
  ok(before.src === 'true' && before.useSolver === false,
     'the preceding diagnostic fixture explicitly selected modal superposition',
     JSON.stringify(before));

  await selectGeneralSolverFixture(page,'dnscpp');
  const selected = await page.json(`({ requested:solverRequested, have:CELL3D.clocks().have,
    empty:ETA.every(v => v === 0), rim })`);
  ok(!selected.requested && !selected.have && selected.empty && selected.rim === 'pinned',
     'selecting a nonlinear engine clears the modal raster and waits for an explicit run', JSON.stringify(selected));
  await page.eval('document.getElementById("runSolver").click()');
  const waited = await page.waitFor('CELL3D.clocks().have === true', 60000,
                                    "the worker's first frame");
  const c = await page.json('CELL3D.clocks()');
  console.log(`       first frame after ${waited.toFixed(1)} s: ${c.grid.nr} x ${c.grid.nth} `
    + `x ${c.grid.nz}, ${c.stepsDone} steps, ${c.perStep.toFixed(0)} ms a step, `
    + `physics ${(c.physT*1e3).toFixed(2)} ms in ${c.wall.toFixed(1)} s wall`);
  ok(!c.err, 'the worker starts, steps and posts a frame without erroring',
     String(c.err));
  ok(c.stepsDone > 0 && c.physT > 0,
     'and it advanced the physics clock, so the solver is integrating and not idling',
     `${c.stepsDone} steps, t = ${c.physT}`);
  await page.eval('globalThis.__firstNSFrame = Float64Array.from(CELL3D.lastFrame().eta);');

  /* Recompute the first pinned J_m root and the grid from the independent SI
     controls in node. The seed is an explicit initial condition; no modal or
     paper prediction supplies the nonlinear configuration. */
  {
    const K = require(join(REPO, 'faraday', 'kernel.js'));
    const C3 = require(join(REPO, 'dns', 'faraday-cell3d.js'));
    const ctl = await page.json('({ ...generalInput, freq, rim })');
    const m = ctl.seedMode, R = ctl.diameterMm/2000;
    const kTest = K.jZeroNear(m,Math.max(.02,m-2))/R;
    const band = [];
    for (const hz of [ctl.freq/2, ctl.freq]){
      const kF = K.kOfOmega(2*Math.PI*hz, ctl.sigma, ctl.rho, ctl.depthMm/1000, ctl.gravity);
      for (let q = 0; K.jZeroNear(q, Math.max(.02, q - 2)) <= kF*R; q++){
        let z = K.jZeroNear(q, Math.max(.02, q - 2));
        while (z < kF*R) z = K.jZeroAfter(q, z);
        band.push({ m: q, k: z/R });
      }
    }
    const want = C3.suggestCell3DGrid({ modes: [{ m, k: kTest }, ...band], R, h: ctl.depthMm/1000,
      rho: ctl.rho, nu: ctl.mu/ctl.rho, gamma: ctl.sigma, g: ctl.gravity,
      accel: ctl.acceleration, contact: 'pinned',
      omegaResponse: 2*Math.PI*ctl.freq, omegaDrive: 2*Math.PI*ctl.freq,
      besselJ: K.besselJ });
    const run = await page.json('(() => { const r = CELL3D.lastRun(); return r && r.opts; })()');
    const same = !want.unreachable && run && run.nr === want.nr && run.nth === want.nth
      && run.nz === want.nz && run.rStretch === want.rStretch && run.zStretch === want.zStretch;
    console.log(`       sized for m = ${m}, kR = ${(kTest*R).toFixed(3)} and ${band.length} Faraday-band modes `
      + `to m = ${Math.max(...band.map(b => b.m))}, worst m = ${want.worst.m}, kR = ${(want.worst.k*R).toFixed(3)}: `
      + `${want.nr} x ${want.nth} x ${want.nz}, surface operator `
      + `${(want.err*100).toFixed(2)}%, thinnest Stokes layer ${want.thinnest.toFixed(2)} cells`);
    ok(same && want.err <= 0.01 && want.thinnest >= 2
       && c.grid.err === want.err && c.grid.thinnest === want.thinnest,
       'the solver runs on the grid the explicit pinned seed and every pinned mode of both Faraday tongues need, '
       + 'recomputed here from the page\'s controls: within 1% on the surface operator and two cells in every Stokes layer',
       JSON.stringify({ run, want: { nr: want.nr, nth: want.nth, nz: want.nz,
         rStretch: want.rStretch, zStretch: want.zStretch, err: want.err }, grid: c.grid }));
  }

  /* force one build with the solver on, then compare the raster against the vessel */
  await page.eval('recompute()');
  const cmp = await page.json(`(() => {
    const V = CELL3D.vesselFor ? CELL3D.vesselFor() : null;
    let worst = 0, scale = 0, n = 0;
    for (let y = 4; y < GR - 4; y += 17)
      for (let x = 4; x < GR - 4; x += 17){
        const i = y*GR + x; if (COVER[i] <= 0) continue;
        const rho = Math.min(1, RAD[i]);
        const th = ANG[i] < 0 ? ANG[i] + 2*Math.PI : ANG[i];
        const want = CELL3D.etaAtPixel(rho, th);
        worst = Math.max(worst, Math.abs(ETA[i] - want));
        scale = Math.max(scale, Math.abs(want));
        n++;
      }
    return { worst, scale, n, rel: scale > 0 ? worst/scale : Infinity };
  })()`);
  console.log(`       page raster against the solver's own surface at ${cmp.n} pixels: `
    + `worst ${cmp.worst.toExponential(3)} of ${cmp.scale.toExponential(3)}, `
    + `${cmp.rel.toExponential(2)} relative`);
  ok(cmp.n > 50, 'the comparison covers the disc rather than a handful of pixels',
     `${cmp.n} pixels`);
  /* The bound is 1e-6 and the residual is 5.52e-8, which is NOT interpolation error: ETA is
     a Float32Array, and Float32 epsilon is 1.19e-7. What is being measured is the raster's own
     storage precision, so a tighter bound would be asserting something about f32 that f32
     cannot deliver. Anything that drew a different surface would be of order one here. */
  ok(cmp.rel < 1e-6,
     "the page's field IS the solver's surface, normalised -- not a modal pattern left "
     + 'on screen while the deck claims otherwise',
     `${cmp.rel.toExponential(3)} relative over ${cmp.n} pixels`);

  const deck = await page.eval('document.getElementById("ro").textContent');
  ok(/3D nonlinear free-surface Navier[–-]Stokes/.test(deck),
     'and the deck says so, so what is drawn and what is claimed cannot disagree',
     deck.slice(0, 160));
  ok(/simulated time/.test(deck) && /steps/.test(deck) && !/slower than real time/.test(deck),
     'the deck reports the evolving physical clock and integration count',
     deck.slice(0, 200));

  ok(/C\+\+.*faraday_cell3d\.wasm/.test(deck),
     'the deck identifies the compiled solver that produced the frame',
     deck.slice(0, 220));
  ok(/sized for\s*initial m \d+, kR [\d.]+.*surface operator [\d.]+%.*Stokes layer/.test(deck),
     'and it states what the grid was sized to: the mode, its surface-operator error and '
     + 'its thinnest Stokes layer', deck.slice(0, 400));

  await page.waitFor('CELL3D.clocks().stepsDone >= 3', 120000, 'three solver steps, so the tracers have met a nonzero velocity');
  const motion = await page.json(`(() => {
    const a = globalThis.__firstNSFrame, b = CELL3D.lastFrame().eta;
    let maxDelta = 0;
    for (let i = 0; i < a.length; i++) maxDelta = Math.max(maxDelta, Math.abs(a[i] - b[i]));
    return { maxDelta, steps: CELL3D.clocks().stepsDone, physT: CELL3D.clocks().physT };
  })()`);
  ok(motion.steps >= 3 && motion.physT > 0 && motion.maxDelta > 0,
     'successive nonlinear frames contain a changing physical free surface',
     JSON.stringify(motion));
  await page.eval(`document.querySelector('#viewSeg [data-v="sand"]').click(); true`);
  const sand = await page.json(`(() => {
    recompute();
    const G = CELL3D.snapshot().grains, T = CELL3D.tracers(), run = CELL3D.lastRun();
    let drawn = 0, inside = 0, copiedMarkers = 0;
    for (let p = 0; p < NP; p++){
      if (PX[p] === Math.fround(CC + 0.5 + RR*G.x[p]/G.R) && PY[p] === Math.fround(CC + 0.5 + RR*G.y[p]/G.R)) drawn++;
      if (Math.hypot(G.x[p], G.y[p]) < G.R) inside++;
      if (PX[p] === Math.fround(CC + 0.5 + RR*T.x[p]/T.R)
          && PY[p] === Math.fround(CC + 0.5 + RR*T.y[p]/T.R)) copiedMarkers++;
    }
    return { view, NP, n: G.x.length, seeds: run.grainSeedX.length, drawn, inside, copiedMarkers,
      transport: state.transport, grainDiameterM: G.diameterM, model: G.model };
  })()`);
  const quality = await inspectRunFrame(page);
  console.log(`       NS-coupled granular layer: ${sand.n} independent grains, ${sand.drawn} drawn at their own positions; `
    + `fluid-marker coincidences ${sand.copiedMarkers}; inspected ${quality.steps} fluid steps`);
  ok(sand.view === 'sand' && sand.n === sand.NP && sand.seeds === sand.NP
     && sand.drawn === sand.NP && sand.inside === sand.NP && sand.copiedMarkers < sand.NP/10
     && sand.grainDiameterM > 0 && /discrete-element model/.test(sand.model),
     'every visible sand grain is an independently evolved DEM particle, not a solver tracer',
     JSON.stringify(sand));
  const sandFieldResponse = await page.json(`(() => {
    const savedEta = Float32Array.from(ETA), savedBin = Uint16Array.from(BIN);
    const oldBinGrains = binGrains, oldView = view, oldSolver = useSolver;
    const flat = new Float64Array(GR*GR*4), waved = new Float64Array(GR*GR*4);
    try {
      view = 'sand'; useSolver = true; binGrains = () => {};
      BIN.fill(0);
      ETA.fill(0);
      renderSurfaceCpu(state, flat);
      ETA.fill(0.75);
      renderSurfaceCpu(state, waved);
      let changed = 0, covered = 0;
      for (let i = 0; i < NSZ; i++) if (COVER[i] > 0){
        const p = 4*i;
        if (flat[p] !== waved[p] || flat[p+1] !== waved[p+1] || flat[p+2] !== waved[p+2]) changed++;
        covered++;
      }
      return { changed, covered };
    } finally {
      ETA.set(savedEta); BIN.set(savedBin); binGrains = oldBinGrains;
      view = oldView; useSolver = oldSolver;
      renderSurface(state);
    }
  })()`);
  ok(sandFieldResponse.covered > 0 && sandFieldResponse.changed > 0.95*sandFieldResponse.covered,
     'sand shading responds across the covered disc to ETA even when grain occupancy is unchanged',
     JSON.stringify(sandFieldResponse));
  ok(quality.steps >= 3 && quality.seededAt === 0 && quality.finiteSurface && quality.surfaceRms > 0
     && quality.finiteMarkers && quality.markerCountMatches && quality.markersInside === quality.markers
     && quality.moved > 0.9*quality.markers,
     'the live NS surface remains finite and the fluid tracers move while staying inside the cell',
     JSON.stringify(quality));
  const s0 = await page.json('CELL3D.clocks().stepsDone');
  await page.eval(`document.getElementById('sprinkleBtn').click(); true`);
  await page.waitFor(`CELL3D.lastFrame().seededAt > 0 && CELL3D.lastFrame().steps > CELL3D.lastFrame().seededAt + 1`, 120000,
                     'two solver steps after the re-sprinkle');
  const resown = await inspectRunFrame(page);
  ok(resown.seededAt >= s0 && resown.steps > resown.seededAt + 1
     && resown.finiteSurface && resown.finiteMarkers && resown.markerCountMatches
     && resown.markersInside === resown.markers,
     're-sprinkling reseeds the diagnostic tracers and the live solver continues with a valid surface and in-cell tracers',
     JSON.stringify(resown));
  const still = await page.eval(`(async () => {
    CELL3D.stop();
    let s = -1;
    while (s !== CELL3D.clocks().stepsDone){ s = CELL3D.clocks().stepsDone; await new Promise(r => setTimeout(r, 800)); }
    running = true; recompute();
    const held = Float32Array.from(PX);
    for (let k = 0; k < 30; k++) await new Promise(r => requestAnimationFrame(r));
    return { view, unchanged: PX.every((v, p) => Object.is(v, held[p])), transport: state.transport,
             disabled: document.getElementById('sprinkleBtn').disabled };
  })()`, true);
  ok(still.view === 'sand' && still.unchanged && /discrete-element model/.test(still.transport.model),
     'with the solver stopped, the independently integrated granular bed also stops',
     JSON.stringify(still));
  ok(still.disabled, 'and with no run to carry them there is nothing to re-sprinkle', JSON.stringify(still));
  await page.eval(`document.querySelector('#viewSeg [data-v="height"]').click(); recompute(); true`);

  await page.shot(join(tmpdir(), 'check-page-solver.png'));
  await checkSolverExport(page);
}

async function selectGeneralSolverFixture(page,engine){
  await page.eval(`(() => {
    // Retain the preceding diagnostic's fluid and geometry as explicit numerical
    // test inputs. They are not claimed to be measured apparatus calibration.
    if (experimentMode !== 'general'){
      const values={expDiameter:state.cellDiameterMm,expDepth:state.depthMm,
        expRho:state.water.rho,expMu:state.water.mu,expSigma:state.water.sigma,
        expGravity:state.gravity,expAccel:state.accelAssumed,
        expSeedM:state.nearestTheoryModes[0].m,expSeedFraction:.0001};
      document.getElementById('configurationMode').value='general';
      document.getElementById('configurationMode').dispatchEvent(new Event('change',{bubbles:true}));
      for(const [id,value] of Object.entries(values)) document.getElementById(id).value=String(value);
      document.getElementById('expAccel').dispatchEvent(new Event('change',{bubbles:true}));
      setFreq(40);
    }
    document.querySelector('#rimSeg [data-r="pinned"]').click();
    document.querySelector('#srcSeg [data-s="${engine}"]').click();
    document.getElementById('comparePaper').checked=false;
    document.getElementById('comparePaper').dispatchEvent(new Event('change',{bubbles:true})); recompute();
    return true;
  })()`);
}

/* Export must sample the actual frozen solver frame. Reconstruct the height
   image from that frame independently at every covered export pixel: a modal
   export can have plausible metadata and still cannot satisfy this comparison. */
async function checkSolverExport(page, changeControls = false){
  const result = await page.eval(`(async () => {
    const originalSnapshot = CELL3D.snapshot, originalView = view, originalFrequency = freq;
    let frozen = null, snapshots = 0, changed = false;
    CELL3D.snapshot = () => { snapshots++; frozen = originalSnapshot(); return frozen; };
    try {
      view = 'height';
      const size = 129, exported = await exportImage(size, message => {
        if (${JSON.stringify(changeControls)} && !changed && message === 'painting'){
          changed = true; setFreq(originalFrequency + 1); view = 'optical';
        }
      });
      const pixels = exported.canvas.getContext('2d').getImageData(0,0,size,size).data;
      const cc = (size-1)/2, radius = cc-3, values = new Float64Array(size*size);
      let scale = 0, count = 0, mismatch = 0;
      for (let y=0;y<size;y++) for (let x=0;x<size;x++){
        const dx=x-cc, dy=y-cc, r=Math.hypot(dx,dy);
        if (r>radius) continue;
        const value=frozen.at(r/radius,Math.atan2(dy,dx)).Re;
        values[y*size+x]=value; scale=Math.max(scale,Math.abs(value)); count++;
      }
      for (let y=0;y<size;y++) for (let x=0;x<size;x++){
        const r=Math.hypot(x-cc,y-cc); if(r>radius) continue;
        const h=values[y*size+x]/scale, coverage=Math.min(1,radius-r+.5);
        const rgb=h>=0?[8+70*h,12+190*h,18+220*h]:[8-224*h,12-128*h,18-78*h];
        const expected=new Uint8ClampedArray(rgb.map((v,j)=>tone([5,7,10][j]+(v-[5,7,10][j])*coverage)));
        for(let j=0;j<3;j++) if(pixels[(y*size+x)*4+j]!==expected[j]) mismatch++;
      }
      return {snapshots,count,mismatch,scale,modes:exported.modes,source:exported.source,
        changed,label:exported.label,originalFrequency,
        sameProvenance:JSON.stringify(exported.source)===JSON.stringify(frozen.provenance)};
    } finally { CELL3D.snapshot=originalSnapshot; view=originalView;
      if (changed){ setFreq(originalFrequency); recompute(); }
    }
  })()`, true);
  ok(result.snapshots === 1 && result.count > 10000 && result.scale > 0,
     'export freezes one real nonzero nonlinear frame and samples the full covered image', JSON.stringify(result));
  ok(result.mismatch === 0,
     'every covered height-export pixel matches the actual solver snapshot, without modal substitution', `${result.mismatch} mismatched channels`);
  ok(result.modes === 0 && result.sameProvenance && result.source.steps > 0
     && result.source.parameters.contact === 'pinned'
     && result.source.model === 'nonlinear-incompressible-free-surface-navier-stokes',
     'export identifies its nonlinear frame, integration step, physical parameters and pinned rim', JSON.stringify(result.source));
  ok(result.label.view === 'height' && result.label.frequencyHz === result.originalFrequency
     && result.label.model === 'navier-stokes'
     && (!changeControls || result.changed),
     changeControls ? 'export keeps its captured field, view and filename labels when controls change during rendering'
       : 'export labels describe the captured nonlinear field and view', JSON.stringify(result.label));
  if (changeControls) return;
  const sand = await page.eval(`(async () => {
    const prev = view, T = CELL3D.snapshot().grains;
    view = 'sand';
    try {
      const size = 257, ex = await exportImage(size, () => {});
      const px = ex.canvas.getContext('2d').getImageData(0, 0, size, size).data;
      const cc = (size - 1)/2, rr = cc - 3, bare = tone(14) + tone(16) + tone(20);
      let dark = 0, lit = 0, beyond = 0;
      for (let p = 0; p < T.x.length; p++){
        const x = Math.floor(cc + 0.5 + rr*T.x[p]/T.R), y = Math.floor(cc + 0.5 + rr*T.y[p]/T.R);
        if (Math.hypot(x - cc, y - cc) > rr){ beyond++; continue; }
        const i = (y*size + x)*4;
        if (px[i] + px[i+1] + px[i+2] > bare) lit++; else dark++;
      }
      return { grains: ex.sand.grains, n: T.x.length, model: ex.sand.model, lit, dark, beyond,
               steps: ex.sand.steps, source: ex.source.steps };
    } finally { view = prev; }
  })()`, true);
  ok(sand.grains === sand.n && sand.dark === 0 && sand.lit + sand.beyond === sand.n && sand.beyond < sand.n/100
     && /discrete-element model/.test(sand.model)
     && sand.steps === sand.source,
     'the sand view exports the independently evolved DEM grain layer at the captured NS physical time, '
     + 'with the captured grain population and circular wall clipping',
     JSON.stringify(sand));
}

async function checkGeneralSolver(page){
  section('a nonlinear run from independent SI inputs and an explicit pinned seed');
  await page.eval(`document.getElementById('configurationMode').value='general';
    document.getElementById('configurationMode').dispatchEvent(new Event('change',{bubbles:true}));
    document.querySelector('#srcSeg [data-s="dnscpp"]').click();
    document.querySelector('#thrSeg [data-t="1"]').click();
    for(const [id,value] of [['expDiameter',35],['expDepth',5],['expRho',1100],
      ['expMu',.022],['expSigma',.05],['expGravity',1.62],['expAccel',.3],
      ['expSeedM',2],['expSeedFraction',.0001]])
      document.getElementById(id).value=String(value);
    document.getElementById('expAccel').dispatchEvent(new Event('change',{bubbles:true}));
    setFreq(23.75); document.getElementById('runSolver').click(); true`);
  await page.waitFor('CELL3D.clocks().have || !!CELL3D.clocks().err',90000,
    'a frame from the independent SI experiment');
  const run=await page.json(`({clocks:CELL3D.clocks(),opts:CELL3D.lastRun()&&CELL3D.lastRun().opts,
    modes:state.states.length,signature:'visualSignature' in state})`);
  ok(run.clocks.have && !run.clocks.err && run.clocks.stepsDone>0 && run.clocks.engine==='cpp',
    'the independent SI experiment advances real nonlinear physics in the requested engine',JSON.stringify(run.clocks));
  if(!run.clocks.have || run.clocks.err) return;
  for(const [key,want] of Object.entries({R:.0175,h:.005,rho:1100,nu:.022/1100,
    gamma:.05,g:1.62,accel:.3,omegaD:2*Math.PI*23.75}))
    rel(run.opts[key],want,14,`the worker receives independently specified ${key}`);
  ok(run.opts.contact==='pinned' && run.modes===0 && run.signature===false,
    'the general nonlinear run uses its pinned boundary without modal selection or atlas shaping',JSON.stringify(run));
  ok(run.clocks.grid.err<=.01 && run.clocks.grid.thinnest>=2,
    'the general run satisfies the original measured grid-resolution gates',JSON.stringify(run.clocks.grid));
  const comparison=await page.json(`(() => {
    const before=CELL3D.lastRun();
    document.getElementById('comparePaper').checked=true;
    document.getElementById('comparePaper').dispatchEvent(new Event('change',{bubbles:true})); recompute();
    const unchanged=CELL3D.lastRun()===before && CELL3D.clocks().have && !('visualSignature' in state);
    document.getElementById('comparePaper').checked=false;
    document.getElementById('comparePaper').dispatchEvent(new Event('change',{bubbles:true})); recompute();
    return {unchanged,modes:state.states.length};
  })()`);
  ok(comparison.unchanged && comparison.modes===0,
    'enabling the optional paper comparator leaves the general solver run and field source unchanged',JSON.stringify(comparison));
  const runQuality=await inspectRunFrame(page);
  ok(runQuality.steps>0 && runQuality.finiteSurface && runQuality.surfaceRms>0
    && runQuality.finiteMarkers && runQuality.markerCountMatches
    && runQuality.markersInside===runQuality.markers,
    'the general C++ SI run produces a finite evolving surface and valid in-cell diagnostic tracers',
    JSON.stringify(runQuality));
  await checkSolverExport(page, true);
  await page.eval(`document.getElementById('expSeedFraction').value='0';
    document.getElementById('expSeedFraction').dispatchEvent(new Event('change',{bubbles:true}));
    document.getElementById('runSolver').click(); true`);
  await page.waitFor('CELL3D.clocks().have || !!CELL3D.clocks().err',90000,
    'the exactly flat initial-condition run');
  const flat=await page.eval(`(async()=>{
    recompute(); const clocks=CELL3D.clocks();
    if(clocks.err || !clocks.have) return {clocks};
    const frame=CELL3D.lastFrame(), snapshot=CELL3D.snapshot();
    const exported=await exportImage(129,()=>{});
    return {clocks,flat:frame.eta.every(v=>v===0),raster:ETA.every(v=>v===0),
      sample:snapshot.at(.5,.7).Re,normalized:CELL3D.etaAtPixel(.5,.7),
      exported:exported.source.model==='nonlinear-incompressible-free-surface-navier-stokes'};
  })()`,true);
  ok(flat.clocks.have && !flat.clocks.err && flat.clocks.stepsDone>0 && flat.flat && flat.raster
     && flat.sample===0 && flat.normalized===0 && flat.exported,
    'an exactly zero seed stays physically flat and renders/exports without a synthetic amplitude floor',JSON.stringify(flat));
  await page.eval('CELL3D.stop(); true');
}

/* The surface drawn on the GPU, held to the CPU's bytes.
   .
   THE BOUND IS ONE LEVEL, AND IT IS DERIVED, NOT TUNED. Both renderers read the same
   Float32Array rasters, so their inputs are identical. The CPU evaluates the shading
   in double precision and the GPU in single, and the two results differ by parts in
   ten million. Each is then quantised to an 8-bit level. A difference that small
   changes the stored byte only when the value sits within it of a rounding boundary,
   and then by exactly one level -- it cannot reach two. So the assertion is that no
   channel anywhere differs by more than one, and the count of channels that differ
   by one is REPORTED, not bounded: it is a property of where boundaries happen to
   fall, and bounding it would be a tolerance with nothing behind it.
   .
   It is checked at the page's own amplitude and then at full amplitude in both
   phases, because at a low amplitude most pixels sit at the base colour and agree
   trivially; with the texture noise off and on, because the noise is the one input
   the GPU does not read from the same array -- it rebuilds the CPU's per-frame
   random sequence once, as a table; and again after the field is rebuilt, because a
   renderer that uploaded the field once and never again would agree on the first
   frame and draw a stale surface on every one after. */
/* THE VALUES BEFORE ROUNDING, and the bound they are held to.
   .
   The byte bound above cannot see an error smaller than one level. Measured: with one
   shading coefficient changed from 168 to 169 -- a wrong transcription, every optical
   pixel off by up to half a level -- that check stayed GREEN, the one-level count
   rising from about 180 to 106 887 while nothing exceeded one. So the shader also
   writes its values before the 8-bit rounding to a float target, the CPU loop hands
   back the same values in double precision, and the two are compared directly.
   .
   RAW_BOUND IS DERIVED FROM THE GLSL ES 3.00 PRECISION REQUIREMENTS, not from what
   this GPU happens to do. The largest legitimate error is the optical view's specular
   term, pow(Nz, 30) = exp2(30 log2 Nz): log2 is allowed 2^-21 absolute error near 1,
   which times 30 is 1.4e-5 in the exponent, and exp2 of an argument down to -30 is
   allowed (3 + 2*30) ulp; together about 1.4e-5 relative, times the coefficient 96 is
   1.3e-3 before the tone curve. The ring, exp(-s^2) with s^2 up to 39.5, is allowed 82
   ulp, 4.9e-6 relative, times 170 is 8.3e-4. The tone curve's slope is at most 255/132,
   so the two reach 4.1e-3 of a level, and the tone curve's own exp adds 1.4e-4. About
   5e-3 in all, so the bound is 2e-2: four times the worst case the precision rules
   permit any conformant GPU, and twenty-five times below the half level the 168 -> 169
   transcription error moves a pixel. */
const RAW_BOUND = 2e-2;

/* This reducer runs IN THE BROWSER, before JSON can turn NaN/Infinity into null.
   Check both operands and their difference: finite operands can still overflow
   subtraction. Count invalid channels explicitly instead of putting a NaN in a
   maximum, where the next finite value could replace it. Alpha is validated too,
   although only RGB contributes to the existing before-rounding bound. */
function summarizeRawParity(rawCpu, rawGpu){
  if (!rawCpu || !rawGpu || !Number.isSafeInteger(rawCpu.length)
      || rawCpu.length <= 0 || rawCpu.length % 4 || rawCpu.length !== rawGpu.length)
    throw new Error('raw GPU parity requires equal, nonempty RGBA arrays');
  let maxRaw = 0, invalidCount = 0;
  for (let i = 0; i < rawCpu.length; i++){
    const cpu = rawCpu[i], gpu = rawGpu[i], difference = Math.abs(cpu - gpu);
    if (!Number.isFinite(cpu) || !Number.isFinite(gpu) || !Number.isFinite(difference)){
      invalidCount++;
      continue;
    }
    if ((i & 3) !== 3 && difference > maxRaw) maxRaw = difference;
  }
  return { status: invalidCount === 0 ? 'finite' : 'invalid', invalidCount,
    checkedCount: rawCpu.length, maxRaw: invalidCount === 0 ? maxRaw : null };
}

/* Do not coerce a transported null to zero, or trust the status alone. A broken
   producer or transport must fail the same gate as a non-finite raw channel. */
function finiteRawParitySummary(row, expectedCount){
  return !!row && row.status === 'finite' && row.invalidCount === 0
    && Number.isSafeInteger(expectedCount) && expectedCount > 0 && expectedCount % 4 === 0
    && row.checkedCount === expectedCount && Number.isFinite(row.maxRaw) && row.maxRaw >= 0;
}

async function checkRawParityGuards(page, label){
  const cases = await page.json(`(() => {
    const summarize = ${summarizeRawParity.toString()};
    const cpu = new Float64Array(GR*GR*4);
    renderSurfaceCpu(state, cpu);
    const gpu = GPU_SURFACE.readRaw(state);
    const cases = [{ name: 'unchanged rendered field', summary: summarize(cpu, gpu), valid: true }];
    const positions = [['beginning', 0], ['middle', Math.floor(cpu.length / 2)], ['end', cpu.length - 1]];
    for (const side of ['CPU', 'GPU'])
      for (const [valueName, value] of [['NaN', NaN], ['+Infinity', Infinity], ['-Infinity', -Infinity]])
        for (const [position, i] of positions){
          const a = new Float64Array(cpu), b = new Float64Array(gpu);
          (side === 'CPU' ? a : b)[i] = value;
          cases.push({ name: side + ' ' + valueName + ' at ' + position,
            summary: summarize(a, b), valid: false });
        }
    const a = new Float64Array(cpu), b = new Float64Array(gpu);
    a[0] = Number.MAX_VALUE; b[0] = -Number.MAX_VALUE;
    cases.push({ name: 'finite operands whose difference overflows',
      summary: summarize(a, b), valid: false });
    return { count: cpu.length, cases };
  })()`);
  for (const { name, summary, valid } of cases.cases){
    ok(valid ? finiteRawParitySummary(summary, cases.count)
             : summary.status === 'invalid' && summary.invalidCount === 1
               && summary.checkedCount === cases.count && summary.maxRaw === null
               && !finiteRawParitySummary(summary, cases.count),
       `raw GPU parity ${valid ? 'accepts' : 'rejects'} ${name}${label}`, JSON.stringify(summary));
  }
  const good = { status: 'finite', invalidCount: 0, checkedCount: 4, maxRaw: 0 };
  for (const [name, change] of [
    ['null maximum after JSON', { maxRaw: null }],
    ['NaN maximum', { maxRaw: NaN }], ['infinite maximum', { maxRaw: Infinity }],
    ['negative infinite maximum', { maxRaw: -Infinity }], ['string maximum', { maxRaw: '0' }],
    ['missing maximum', { maxRaw: undefined }], ['negative maximum', { maxRaw: -1 }],
    ['invalid status', { status: 'invalid' }], ['missing status', { status: undefined }],
    ['nonzero invalid count', { invalidCount: 1 }], ['null invalid count', { invalidCount: null }],
    ['missing invalid count', { invalidCount: undefined }],
    ['wrong channel count', { checkedCount: 8 }], ['null channel count', { checkedCount: null }]
  ]) ok(!finiteRawParitySummary({ ...good, ...change }, 4),
        `raw GPU parity rejects transported ${name}${label}`);
  ok(!finiteRawParitySummary(null, 4), `raw GPU parity rejects a null summary${label}`);
}

async function gpuParity(page, label){
  const r = await page.json(`(() => {
    const summarizeRawParity = ${summarizeRawParity.toString()};
    const vs0 = state.visualSignature, e0 = state.expression, ps0 = phaseSign, v0 = view;
    const rows = [];
    const rawCpu = new Float64Array(GR*GR*4);
    try {
      for (const amp of ['as is', 'full, phase I', 'full, phase II'])
        for (const texOn of [false, true])
          for (const v of ['sand', 'optical', 'height', 'nodal']){
            if (amp !== 'as is'){ state.expression = 1; phaseSign = amp.endsWith('II') ? -1 : 1; }
            state.visualSignature = vs0 ? Object.assign({}, vs0, { textureConc: texOn ? 0.5 : 0 }) : null;
            view = v;
            renderSurfaceCpu(state, rawCpu);
            const cpu = new Uint8Array(pxl);
            GPU_SURFACE.draw(state);
            const gpu = GPU_SURFACE.readRGBA();
            const rawGpu = GPU_SURFACE.readRaw(state);
            let maxd = 0, n1 = 0, lit = 0;
            for (let i = 0; i < cpu.length; i++){
              const d = Math.abs(cpu[i] - gpu[i]);
              if (d > maxd) maxd = d;
              if (d) n1++;
              if ((i & 3) === 0 && cpu[i] > 40) lit++;
            }
            rows.push({ amp, tex: texOn, view: v, maxd, n1, n: cpu.length, lit,
              ...summarizeRawParity(rawCpu, rawGpu) });
            state.expression = e0; phaseSign = ps0;
          }
    } finally { state.visualSignature = vs0; state.expression = e0; phaseSign = ps0; view = v0; }
    return rows;
  })()`);
  const worst = Math.max(...r.map(x => x.maxd));
  const ones = r.reduce((a, x) => a + x.n1, 0), all = r.reduce((a, x) => a + x.n, 0);
  const invalidRaw = r.filter(x => !finiteRawParitySummary(x, x.n));
  const rawWorst = invalidRaw.length ? null : Math.max(...r.map(x => x.maxRaw));
  console.log(`       ${r.length} renderings ${label}: worst channel difference ${worst}, `
    + `${ones} of ${all} channels one level apart; before rounding, worst `
    + `${rawWorst === null ? 'INVALID' : rawWorst.toExponential(2)} of a level against a bound of ${RAW_BOUND}`);
  for (const x of r.filter(x => x.maxd > 1))
    console.log(`       ${x.amp} / tex ${x.tex} / ${x.view}: max ${x.maxd}`);
  ok(r.length === 24, `twenty-four renderings compared ${label}`, `${r.length}`);
  ok(worst <= 1,
     `the GPU's bytes are the CPU's to within one level in every channel of every view ${label}`,
     `worst ${worst}: ${r.filter(x => x.maxd > 1).map(x => `${x.amp}/${x.tex}/${x.view}=${x.maxd}`).join(', ')}`);
  ok(invalidRaw.length === 0,
     `every CPU/GPU raw value and difference is finite before JSON transport ${label}`,
     JSON.stringify(invalidRaw));
  ok(invalidRaw.length === 0 && Number.isFinite(rawWorst) && rawWorst <= RAW_BOUND,
     `before rounding, the GPU's values are the CPU's to within ${RAW_BOUND} of a level ${label}`
     + ' -- the bound the GLSL precision rules permit, which catches what rounding hides',
     `worst ${rawWorst}: ${r.filter(x => !finiteRawParitySummary(x, x.n) || x.maxRaw > RAW_BOUND).map(x =>
        `${x.amp}/${x.tex}/${x.view}=${String(x.maxRaw)} (${x.status}, invalid ${x.invalidCount})`).join(', ')}`);
  /* And the comparison is not of two blank canvases. */
  const lit = Math.min(...r.filter(x => x.amp !== 'as is').map(x => x.lit));
  ok(lit > 1000, `at full amplitude every view lights more than a thousand pixels ${label}`,
     `fewest ${lit}`);
  return r;
}

async function checkGpuBoundary(page, label){
  const results = await page.json(`(() => {
    const surface = new FARADAY_RENDER_GL.SurfaceGL(document.createElement('canvas'), 2);
    const field = new Float32Array([.1,.2,.3,.4]);
    surface.uploadStatic(new Float32Array(4).fill(1), new Float32Array(4));
    surface.uploadField(field, field, field); surface.uploadBins(new Uint16Array(4));
    const options = {view:'optical',k:1,contrast:1,tex:0,slope:.8}, cases = [];
    const rejects = (name, action) => {
      let reason = ''; try { action(); } catch (e){ reason = String(e.message); }
      cases.push({name,reason,glError:surface.gl.getError()});
    };
    for (const raster of ['uCover','uNoise','uEta','uNx','uNy'])
      for (const [position,i] of [['beginning',0],['middle',2],['end',3]])
        for (const [kind,value] of [['NaN',NaN],['+Infinity',Infinity],['-Infinity',-Infinity]]){
          const data = new Float32Array(field); data[i] = value;
          rejects(raster+' '+kind+' at '+position, () => surface.upload(raster,data));
        }
    for (const uniform of ['k','contrast','tex','slope'])
      for (const [kind,value] of [['NaN',NaN],['+Infinity',Infinity],['-Infinity',-Infinity],['float32 overflow',Number.MAX_VALUE]])
        rejects(uniform+' '+kind, () => surface.draw({...options,[uniform]:value}));
    for (const mode of ['nodal','optical']) for (const value of [0,-1,Number.MIN_VALUE])
      rejects(mode+' nonpositive float32 contrast '+value, () => surface.draw({...options,view:mode,contrast:value}));
    surface.draw(options);
    const raw = surface.readRaw(options);
    const normal = raw.every(Number.isFinite) && surface.readRGBA().some((v,i) => (i&3)!==3 && v>0);
    surface.releaseResources();
    const lose = surface.gl.getExtension('WEBGL_lose_context'); if (lose) lose.loseContext();
    return {cases,normal};
  })()`);
  for (const r of results.cases)
    ok(/finite|float32|positive/i.test(r.reason) && r.glError === 0,
      `renderer boundary refuses ${r.name} before GL submission${label}`, JSON.stringify(r));
  ok(results.normal, `valid rendering remains finite and nonblank after refused inputs${label}`);
}

async function checkGpuContextRecovery(page, label){
  section('explicit drawing recovery after WebGL context loss' + label);
  const shot = async name => {
    if (process.env.PAGE_GATE_SCREENSHOT_DIR) await page.shot(join(process.env.PAGE_GATE_SCREENSHOT_DIR,
      `gpu-${name}-${label.replace(/[^a-z0-9]+/gi, '-') || 'served'}.png`));
  };
  await page.eval(`document.querySelector('#engSeg [data-e="gpu"]').click();
    globalThis.__recoveryOriginal = renderSurface;
    globalThis.__recoveryDraws = {cpu:0,gpu:0};
    renderSurface = function(st){ __recoveryOriginal(st); __recoveryDraws[renderEngine]++; };
    globalThis.__recoveryGL = document.getElementById('cgl').getContext('webgl2');
    globalThis.__recoveryLose = __recoveryGL.getExtension('WEBGL_lose_context');
    globalThis.__recoveryRestored = false;
    document.getElementById('cgl').addEventListener('webglcontextrestored',
      () => { __recoveryRestored = true; }, {once:true}); true`);
  try {
    const supported = await page.eval('!!__recoveryLose');
    ok(supported, `WEBGL_lose_context is available for an actual loss/restoration test${label}`);
    if (!supported) return;
    await page.waitFor('__recoveryDraws.gpu > 0', 15000, 'the selected GPU to draw');
    await page.eval('__recoveryLose.loseContext(); true');
    await page.waitFor('!!renderError && !GPU_SURFACE.ready', 15000, 'visible context loss');
    const lost = await page.json(`({engine:renderEngine,error:renderError,
      message:document.getElementById('renderStatus').textContent,
      hidden:document.getElementById('cgl').style.visibility, cpu:__recoveryDraws.cpu})`);
    ok(lost.engine === 'gpu' && /context/i.test(lost.error)
       && /GPU drawing paused/.test(lost.message) && lost.hidden === 'hidden' && lost.cpu === 0,
       `context loss is visible and withholds the frame without CPU substitution${label}`, JSON.stringify(lost));
    await shot('context-lost');
    await page.eval('document.querySelector(\'#engSeg [data-e="gpu"]\').click(); true');
    ok(await page.eval('renderEngine === "gpu" && !!renderError && !GPU_SURFACE.ready && __recoveryDraws.cpu === 0'),
       `GPU retry refuses the still-lost object instead of accepting it${label}`);
    await page.eval('document.querySelector(\'#engSeg [data-e="cpu"]\').click(); true');
    await page.waitFor('__recoveryDraws.cpu > 0 && !renderError', 15000, 'explicit CPU recovery');
    ok(await page.eval(`renderEngine === 'cpu' && document.getElementById('c').style.display === 'block'
      && document.getElementById('c').style.visibility === 'visible'
      && /CPU drawing/.test(document.getElementById('renderStatus').textContent)`),
       `explicit CPU selection resumes the live animation after loss${label}`);
    await shot('cpu-recovered');
    await page.eval('__recoveryLose.restoreContext(); true');
    await page.waitFor('__recoveryRestored && !__recoveryGL.isContextLost()', 15000, 'the browser context to restore');
    ok(await page.eval('renderEngine === "cpu" && !GPU_SURFACE.ready && !renderError'),
       `restoration keeps CPU selected and waits for explicit GPU reinitialization${label}`);
    const previous = await page.eval('__recoveryDraws.gpu');
    await page.eval('document.querySelector(\'#engSeg [data-e="gpu"]\').click(); true');
    await page.waitFor(`GPU_SURFACE.ready && !renderError && __recoveryDraws.gpu > ${previous}`,
      15000, 'explicit GPU reinitialization to draw the current rasters');
    ok(await page.eval('renderEngine === "gpu" && document.getElementById("cgl").style.visibility === "visible"'),
       `explicit GPU selection rebuilds its resources and resumes drawing${label}`);
    await shot('gpu-restored');
    await gpuParity(page, 'after actual context restoration' + label);
  } finally {
    await page.eval(`renderSurface = __recoveryOriginal;
      document.querySelector('#engSeg [data-e="cpu"]').click(); true`);
  }
}

async function checkGpuRender(page, label){
  section('the surface drawn on the GPU' + label);
  const probe = await page.json('FARADAY_RENDER_GL.renderGlProbe()');
  ok(probe.ok, 'the test browser offers WebGL2, which it did not while it was launched '
     + 'with --disable-gpu', JSON.stringify(probe));
  if (!probe.ok) return;
  /* Said, not asserted: on a machine with no GPU this is SwiftShader, which runs the
     same WebGL2 API and the same ANGLE shader compiler in software. A pass there says
     the shader computes what the CPU computes; it says nothing about GPU speed. */
  console.log(`       renderer: ${probe.renderer}`
    + (/swiftshader/i.test(probe.renderer) ? '  (software -- correctness only, not speed)' : ''));

  await page.eval('document.querySelector("#engSeg [data-e=\'gpu\']").click()');
  const st = await page.json(`({ engine: renderEngine, ready: GPU_SURFACE.ready,
    error: GPU_SURFACE.error, c: document.getElementById('c').style.display,
    cgl: document.getElementById('cgl').style.display })`);
  ok(st.engine === 'gpu' && st.ready && !st.error,
     'choosing GPU starts the WebGL2 renderer', JSON.stringify(st));
  ok(st.cgl === 'block' && st.c === 'none',
     'and the GPU canvas is the one shown, the CPU one hidden', JSON.stringify(st));
  /* Nothing below can run on a renderer that did not start, and the failure above
     already says why; carrying on would only crash on its absence. */
  if (!(st.engine === 'gpu' && st.ready)) return;

  await checkRawParityGuards(page, label);
  await checkGpuBoundary(page, label);
  await gpuParity(page, 'on the modal field');

  /* The field rebuilt: a different drive frequency is a different mode and a
     different surface, so every texture the GPU holds is now stale unless it was
     re-uploaded. */
  const gens = await page.json(`(() => { const g0 = FIELD_GEN, f0 = freq;
    setFreq(f0 + 37); recompute(); const g1 = FIELD_GEN; return { g0, g1, f0, f1: freq }; })()`);
  ok(gens.g1 > gens.g0, 'rebuilding the field moves its generation, which is what the GPU '
     + 'renderer re-uploads on', JSON.stringify(gens));
  await gpuParity(page, 'after the field is rebuilt');
  await page.eval(`setFreq(${gens.f0}); recompute()`);

  await page.eval('recompute()');
  const deck = await page.eval('document.getElementById("ro").textContent');
  ok(/drawn on\s*GPU/.test(deck) && /WebGL2/.test(deck),
     'the deck says the GPU drew it, and through which API', deck.slice(0, 200));
  ok(/main-thread cost/.test(deck), 'and states what drawing cost the main thread',
     deck.slice(0, 200));
  const cost = await page.json('({ cpu: renderCost.cpu, gpu: renderCost.gpu })');
  console.log(`       main-thread cost per frame: CPU ${cost.cpu.toFixed(2)} ms, `
    + `GPU ${cost.gpu.toFixed(2)} ms (submission only; ${/swiftshader/i.test(probe.renderer)
       ? 'software GPU, so not a speed measurement' : 'hardware GPU'})`);

  await page.eval('document.querySelector("#engSeg [data-e=\'cpu\']").click()');
  const back = await page.json(`({ engine: renderEngine,
    c: document.getElementById('c').style.display,
    cgl: document.getElementById('cgl').style.display })`);
  ok(back.engine === 'cpu' && back.c === 'block' && back.cgl === 'none',
     'choosing CPU again draws with the CPU on the CPU canvas', JSON.stringify(back));
  await page.eval('recompute()');
  const deck2 = await page.eval('document.getElementById("ro").textContent');
  ok(/drawn on\s*CPU/.test(deck2), 'and the deck says so', deck2.slice(0, 200));
  await checkGpuContextRecovery(page, label);
}

/* The solver's explicit terms over several threads. The pool is checked through the page's
   own worker/blob/MessagePort transport. Each independent run is assessed using its own
   finite surface, in-cell tracer and progression metrics; stochastic trajectories are not
   replayed through a different engine for bitwise comparison. */
async function inspectRunFrame(page){
  return page.json(`(() => {
    const run = CELL3D.lastRun(), f = CELL3D.lastFrame();
    if (!run || !f || !f.eta || !f.tx || !f.ty)
      return { steps: 0, seededAt: -1, finiteSurface: false, surfaceRms: 0,
        maxAbsEta: Infinity, finiteMarkers: false, markersInside: 0, markers: 0, moved: 0 };
    let sum2 = 0, maxAbsEta = 0, finiteSurface = true;
    for (const value of f.eta){
      if (!Number.isFinite(value)){ finiteSurface = false; continue; }
      sum2 += value*value; maxAbsEta = Math.max(maxAbsEta, Math.abs(value));
    }
    let finiteMarkers = true, markersInside = 0, moved = 0;
    const n = Math.min(f.tx.length, f.ty.length, run.tx0.length, run.ty0.length);
    for (let p = 0; p < n; p++){
      const x = f.tx[p], y = f.ty[p];
      if (!Number.isFinite(x) || !Number.isFinite(y)){ finiteMarkers = false; continue; }
      if (Math.hypot(x,y) <= run.opts.R*(1 + 1e-10)) markersInside++;
      if (x !== run.tx0[p] || y !== run.ty0[p]) moved++;
    }
    return { steps: f.steps, seededAt: f.seededAt, finiteSurface,
      surfaceRms: finiteSurface ? Math.sqrt(sum2/f.eta.length) : Infinity,
      maxAbsEta, finiteMarkers, markersInside, markers: f.tx.length,
      moved, markerCountMatches: f.tx.length === f.ty.length && f.tx.length === run.tx0.length };
  })()`);
}

async function checkSolverThreads(page, label){
  section('the solver spread over two threads' + label);
  const cores = await page.json('CELL3D_CORES');
  ok(cores >= 2, 'the browser reports more than one core, so there is a second thread to use',
     `navigator.hardwareConcurrency gives ${cores}`);
  await page.eval('document.querySelector("#thrSeg [data-t=\'2\']").click()');
  await page.waitFor('CELL3D.clocks().have === true && CELL3D.clocks().threads === 2', 90000,
                     'the first frame on two threads');
  const c = await page.json('CELL3D.clocks()');
  ok(!c.err && c.threads === 2 && c.askedThreads === 2,
     'the run restarts on two threads, and the count is read off the solver\'s own frames',
     JSON.stringify({ threads: c.threads, asked: c.askedThreads, err: c.err }));
  const r = await inspectRunFrame(page);
  console.log(`       two-thread run: ${r.steps} steps; surface RMS ${r.surfaceRms.toExponential(3)} m; `
    + `${r.markersInside}/${r.markers} tracers inside the cell`);
  ok(r.steps > 0 && r.finiteSurface && r.surfaceRms > 0 && r.finiteMarkers
     && r.markerCountMatches && r.markersInside === r.markers,
     'the independently executed two-thread run has a finite evolving surface and valid in-cell tracers',
     JSON.stringify(r));
  const deck = await page.eval('document.getElementById("ro").textContent');
  ok(/2 threads/.test(deck), 'and the deck says two threads', deck.slice(0, 220));
}

/* Several runs asked for before the first has started, and a solver thread that dies.
   .
   A thread count or an engine chosen while a run is still fetching its sources or starting its
   workers asks for a new run in the middle of the old one's start. Before this was checked, the
   overtaken start carried on: it pushed its workers into the newer start's list and posted its
   own init after the newer one's, and the page sat at "solver starting" for good. Three starts
   in one breath must end in ONE run, with exactly that run's workers alive -- counted from
   every worker the page made and every one it ended, so a worker no list holds any more still
   shows -- and that run's own physical surface satisfies the per-run validity gates. */
async function checkStartRace(page){
  section('three runs asked for at once');
  await page.eval('(CELL3D.start(state), CELL3D.start(state), CELL3D.start(state), 0)');
  await page.waitFor('CELL3D.clocks().have === true || !!CELL3D.clocks().err', 90000,
                     'a frame, or an error, after three starts');
  const c = await page.json('CELL3D.clocks()');
  const t = await page.json('(() => { const t = CELL3D.threadWorkers(); '
    + 'return { live: t.live, retiring: t.retiring, made: t.made, ended: t.ended }; })()');
  ok(!c.err && c.have && c.threads === c.askedThreads && c.threads >= 2,
     'three starts asked for in one breath end in one running run, on the threads asked for',
     JSON.stringify({ err: c.err, have: c.have, threads: c.threads, asked: c.askedThreads }));
  ok(t.live === c.threads - 1 && t.retiring === 0 && t.made - t.ended === t.live,
     'and exactly that run\'s row-forming workers are alive: every other one the page made, '
     + 'the overtaken starts\' included, has been ended', JSON.stringify(t));
  const r = await inspectRunFrame(page);
  ok(r.steps > 0 && r.finiteSurface && r.surfaceRms > 0 && r.finiteMarkers
     && r.markerCountMatches && r.markersInside === r.markers,
     'and the selected run produces a finite evolving surface with valid diagnostic tracers', JSON.stringify(r));

  /* The order that hung the page. Starts that wait the same make the same progress, and
     finish in the order they were asked; the one that does damage is a SLOW start overtaken
     by a fast one -- a two-thread start still building its worker when one thread is chosen,
     which builds none. The fast start posts its init first, and an overtaken start that
     carried on would post its own after it, re-initialising the solver to a generation the
     page has left. */
  await page.eval(`(CELL3D.start(state),
                    document.querySelector("#thrSeg [data-t='1']").click(), 0)`);
  await page.waitFor('CELL3D.clocks().have === true || !!CELL3D.clocks().err', 90000,
                     'a frame, or an error, after a two-thread start overtaken by a one-thread one');
  const c1 = await page.json('CELL3D.clocks()');
  const t1 = await page.json('(() => { const t = CELL3D.threadWorkers(); '
    + 'return { live: t.live, retiring: t.retiring, made: t.made, ended: t.ended }; })()');
  ok(!c1.err && c1.have && c1.threads === 1 && c1.askedThreads === 1
     && t1.live === 0 && t1.made === t1.ended,
     'a two-thread start overtaken by a one-thread start ends in the one-thread run, with no '
     + 'row-forming worker left alive', JSON.stringify({ err: c1.err, have: c1.have,
       threads: c1.threads, asked: c1.askedThreads, ...t1 }));
  await page.eval(`document.querySelector("#thrSeg [data-t='2']").click()`);
  await page.waitFor('CELL3D.clocks().have === true && CELL3D.clocks().threads === 2', 90000,
                     'the run back on two threads');
}

/* A solver thread that dies mid-run. The page cannot kill one by fault, so it does what a
   fault does, in the order a fault does it. First the worker is ended -- it will never answer
   again -- and the check waits until the solver has stopped advancing: its step is now waiting
   on a thread that is gone, which is the state the page has to get out of. Only then is the
   browser's error event for that worker raised, as it is raised for a worker that throws
   outside its handler or cannot load its script. The waiting step must then fail with the
   reason, which the solver can only say if the page told its pool; without that, the step
   waits for good, and so does every command queued behind it -- the restart below included.
   (Raising the event at the moment of the kill instead lets the page stop asking for slices
   before the solver begins another step, and then there is no waiting step to rescue: that
   version of this check passed or failed by timing.) */
async function checkThreadDeath(page){
  section('a solver thread that dies mid-run');
  /* "Stopped" means quiet for three seconds AND for three of the run's own steps, so that a
     grid whose step is slow is not mistaken for a hung one. */
  const quiet = Math.max(3000, 3*(await page.json('CELL3D.clocks().perStep')));
  await page.eval(`(() => { globalThis.__lostThread = CELL3D.threadWorkers().workers[0];
    __lostThread.terminate(); return 0; })()`);
  let last = -1, still = 0, waited = 0;
  while (still < quiet && waited < 120000){
    const n = await page.json('CELL3D.clocks().stepsDone');
    if (n === last) still += 500; else { still = 0; last = n; }
    await new Promise(r => setTimeout(r, 500)); waited += 500;
  }
  const hung = await page.json('CELL3D.clocks()');
  console.log(`       thread ended; the solver stopped at ${last} steps and stayed there `
    + `${(still/1000).toFixed(1)} s, against ${(quiet/1000).toFixed(1)} s required`);
  ok(still >= quiet && !hung.err,
     'with one thread ended and nothing yet said, the solver stops advancing: its step is '
     + 'waiting on the thread that is gone', JSON.stringify({ still, err: hung.err }));
  await page.eval(`(__lostThread.dispatchEvent(new ErrorEvent('error',
    { message: 'ended by dns/check-page.mjs' })), 0)`);
  await page.waitFor('/pool worker 0/.test(String(CELL3D.clocks().err))', 30000,
                     "the solver's own report of the thread it lost");
  const c = await page.json('CELL3D.clocks()');
  ok(/pool worker 0 failed: ended by dns\/check-page\.mjs/.test(String(c.err)) && !c.live,
     'once the browser reports it, the waiting step fails, the solver says which thread and '
     + 'why, and the run stops rather than drawing a surface one thread short',
     JSON.stringify({ err: c.err, live: c.live }));
  await page.eval('(CELL3D.start(state), 0)');
  await page.waitFor('CELL3D.clocks().have === true || !!CELL3D.clocks().err', 90000,
                     'a frame after restarting');
  const back = await page.json('CELL3D.clocks()');
  const t = await page.json('(() => { const t = CELL3D.threadWorkers(); '
    + 'return { live: t.live, retiring: t.retiring, made: t.made, ended: t.ended }; })()');
  ok(!back.err && back.have && back.threads >= 2 && t.made - t.ended === t.live,
     'and a new run starts on fresh threads: nothing queued behind the failed step is left '
     + 'waiting on it, and the dead thread has been ended', JSON.stringify({ err: back.err,
       have: back.have, threads: back.threads, ...t }));
}

/* The C++ engine on the page. The numerical suite checks shared-state fields with
   tolerances; this browser check verifies that the requested module actually runs,
   advances physical time and supplies the surface used by the renderer. The module
   bytes are fetched on a served checkout and inlined in the standalone build. */
async function checkCppEngine(page, inlined){
  section('the C++ engine on the page' + (inlined ? ', from the inlined bytes' : ''));

  const has = await page.json('({ tag: !!document.getElementById("dnsCell3dWasmBase64"),'
    + ' inline: !!globalThis.FARADAY_CELL3D_WASM_BASE64,'
    + ' loader: !!globalThis.FARADAY_CELL3D_WASM })');
  ok(has.loader, 'the loader is on the page', JSON.stringify(has));
  ok(has.tag, 'and so is the tag the single-file build inlines the bytes into',
     JSON.stringify(has));
  ok(has.inline === inlined,
     inlined ? 'the single file carries the bytes inline'
             : 'the served checkout does not, and fetches them instead',
     JSON.stringify(has));

  await selectGeneralSolverFixture(page,'dnscpp');
  await page.eval('document.getElementById("runSolver").click()');
  const waited = await page.waitFor(
    'CELL3D.clocks().have === true && CELL3D.clocks().engine === "cpp"', 90000,
    "the C++ worker's first frame");
  const c = await page.json('CELL3D.clocks()');
  console.log(`       first C++ frame after ${waited.toFixed(1)} s: ${c.grid.nr} x `
    + `${c.grid.nth} x ${c.grid.nz}, ${c.stepsDone} steps, `
    + `${c.perStep.toFixed(0)} ms a step`);
  ok(!c.err, 'the C++ worker starts, steps and posts a frame', String(c.err));
  ok(c.engine === 'cpp' && c.asked === 'cpp',
     'and the engine that ANSWERED is the C++ one, read off its own frames rather '
     + 'than copied from what was requested -- a silent fall back to the '
     + 'JavaScript would be invisible otherwise',
     JSON.stringify({ engine: c.engine, asked: c.asked }));
  ok(c.stepsDone > 0 && c.physT > 0, 'and it advanced the physics clock',
     `${c.stepsDone} steps, t = ${c.physT}`);

  await page.eval('recompute()');
  const cmp = await page.json(`(() => {
    let worst = 0, scale = 0, n = 0;
    for (let y = 4; y < GR - 4; y += 17)
      for (let x = 4; x < GR - 4; x += 17){
        const i = y*GR + x; if (COVER[i] <= 0) continue;
        const rho = Math.min(1, RAD[i]);
        const th = ANG[i] < 0 ? ANG[i] + 2*Math.PI : ANG[i];
        const want = CELL3D.etaAtPixel(rho, th);
        worst = Math.max(worst, Math.abs(ETA[i] - want));
        scale = Math.max(scale, Math.abs(want));
        n++;
      }
    return { worst, scale, n, rel: scale > 0 ? worst/scale : Infinity };
  })()`);
  console.log(`       page raster against the C++ solver's surface at ${cmp.n} pixels: `
    + `${cmp.rel.toExponential(2)} relative`);
  ok(cmp.n > 50, 'the comparison covers the disc', `${cmp.n} pixels`);
  ok(cmp.rel < 1e-6,
     "the page's field IS the C++ solver's surface, to the raster's own f32 precision",
     `${cmp.rel.toExponential(3)} relative over ${cmp.n} pixels`);

  const deck = await page.eval('document.getElementById("ro").textContent');
  ok(/faraday_cell3d\.wasm/.test(deck),
     'and the deck names the module that ran', deck.slice(0, 220));

  /* The C++ solver is checked on its own evolving frame; independent stochastic trajectories
     are not replayed in a different engine for element-wise comparison. */
  const r = await inspectRunFrame(page);
  console.log(`       C++ run on ${c.threads} threads: ${r.steps} steps; surface RMS `
    + `${r.surfaceRms.toExponential(3)} m; ${r.markersInside}/${r.markers} tracers inside`);
  ok(r.steps > 0 && r.finiteSurface && r.surfaceRms > 0 && r.finiteMarkers
     && r.markerCountMatches && r.markersInside === r.markers,
     'the C++ run produces a finite evolving surface and valid in-cell tracers',
     JSON.stringify(r));

  await page.shot(join(tmpdir(), `check-page-cpp${inlined ? '-inline' : ''}.png`));
}

/* Sentences on screen: a run of visible text, between the page's own '·' separators, of
   eight words or more. Every label and reading the page shows is shorter than that; the
   full page's notes, warnings and footer are not. */
const SENTENCES = String.raw`(() => {
  const out = [];
  for (const line of document.body.innerText.split('\n'))
    for (const seg of line.split('·')){
      const words = seg.trim().split(/\s+/).filter(w => /[A-Za-z]{2,}/.test(w));
      if (words.length >= 8) out.push(seg.trim());
    }
  return out; })()`;

/* setFreq() only marks the state dirty; the next animation frame recomputes it. A
   reading taken straight after the call can be the old state's, so wait for the
   recomputed one: the response is exactly half the drive. */
async function driveAt(page, hz){
  await page.eval(`setFreq(${hz}), true`);
  await page.waitFor(`state.responseHz === ${hz/2}`, 15000, `the state recomputed at ${hz} Hz`);
}

async function checkCleanProse(page, removed, fullSentences){
  section('the clean build shows no sentences');
  await selectReferenceModal(page);
  ok(fullSentences.length > 0,
     'the sentence test finds sentences on the full single-file page, so it can see one',
     `${fullSentences.length} found there`);
  const now = await page.json(SENTENCES);
  ok(now.length === 0, 'no sentence is on the clean page after its runs',
     JSON.stringify(now.slice(0, 3)));
  const text = await page.json('document.body.innerText');
  const left = removed.map(t => t.replace(/&amp;/g, '&')).filter(t => text.includes(t));
  ok(left.length === 0, 'none of the removed sentences is on screen', JSON.stringify(left));
  const dom = await page.json(`({
    note: !!document.getElementById('dnsNote'), footer: !!document.querySelector('footer'),
    subtitle: !!document.querySelector('header p'),
    titles: [...document.querySelectorAll('#anchors button')].filter(b => b.hasAttribute('title')).length,
    anchors: document.querySelectorAll('#anchors button').length,
    noscript: !!document.querySelector('noscript'),
    startup: (s => s && { hidden: s.hidden, text: s.textContent })(document.getElementById('startupStatus')),
    drawn: FARADAY_STARTUP.drawn, failed: FARADAY_STARTUP.failed })`);
  ok(!dom.note && !dom.footer && !dom.subtitle,
     'the note, the footer and the subtitle are not in the page', JSON.stringify(dom));
  ok(dom.anchors > 0 && dom.titles === 0, 'the frequency anchors are there, without tooltips',
     JSON.stringify(dom));
  /* By now the sections above have lost the GPU context and killed threads on purpose,
     so the box may be showing a failure. It shows it by name only, and the reason went
     to the console rather than nowhere. */
  const reasons = page.console.filter(t => /^error/.test(t));
  console.log(`       startup box ${JSON.stringify(dom.startup)}; reasons logged: `
    + JSON.stringify(reasons.slice(0, 3).map(t => t.slice(0, 160))));
  ok(!dom.noscript && dom.startup
     && (dom.failed ? !dom.startup.hidden && dom.startup.text === 'simulation error' && reasons.length > 0
                    : dom.startup.hidden && dom.startup.text === ''),
     'the startup box shows a failure by its name alone, with the reason in the console',
     JSON.stringify({ ...dom, reasons: reasons.slice(0, 3).map(t => t.slice(0, 160)) }));
  /* the warnings: a state the kernel warns about, where the full page shows its warning */
  await driveAt(page, 5000);
  const w = await page.json(`({ n: state.warnings.length,
    box: document.getElementById('warnBox').textContent, sentences: ${SENTENCES} })`);
  ok(w.n > 0 && w.box === '' && w.sentences.length === 0,
     'at 5000 Hz the kernel warns, and the clean page shows no warning', JSON.stringify(w));
  await driveAt(page, 111);
}

try {
  const first = await checkPage(`http://127.0.0.1:${port}/cymatic.html`, 'the checkout page', false);
  await checkGpuRender(first, '');
  await checkSolverDraws(first);
  await checkSolverThreads(first, '');
  await checkStartRace(first);
  await checkThreadDeath(first);
  /* and on the solver's field, whose rasters arrive from a different path */
  await first.eval('document.querySelector("#engSeg [data-e=\'gpu\']").click()');
  if (await first.json('GPU_SURFACE.ready')) await gpuParity(first, 'on the Navier-Stokes field');
  else ok(false, 'the GPU renderer is running for the Navier-Stokes parity check',
          await first.json('String(GPU_SURFACE.error)'));
  await first.eval('document.querySelector("#engSeg [data-e=\'cpu\']").click()');
  await checkCppEngine(first, false);
  await checkGeneralSolver(first);

  const { buildStandalone } = await import(join(REPO, 'faraday', 'build-standalone.mjs'));
  const singleHtml=buildStandalone();
  writeFileSync(built, singleHtml); generatedPages.set('/__standalone__.html',singleHtml);
  const single = await checkPage(generatedUrl('/__standalone__.html',built), 'the single-file build', true);
  await checkGpuRender(single, ', in the single-file build');
  await checkCppEngine(single, true);
  await checkSolverThreads(single, `, in the single-file build, over ${STANDALONE_TRANSPORT}`);
  await selectReferenceModal(single);
  await driveAt(single, 5000);
  const fullSentences = await single.json(SENTENCES);
  await driveAt(single, 111);

  /* The same page with its comments and its sentences taken out, by
     faraday/build-clean.mjs. faraday/check-clean.mjs holds its scripts to the full
     build's token for token; this holds the running page to the same numbers. */
  const { buildClean, REMOVED_PROSE } = await import(join(REPO, 'faraday', 'build-clean.mjs'));
  const cleanHtml=buildClean().out;
  writeFileSync(cleanBuilt, cleanHtml); generatedPages.set('/__clean__.html',cleanHtml);
  const clean = await checkPage(generatedUrl('/__clean__.html',cleanBuilt), 'the clean single-file build', true, true);
  await checkGpuRender(clean, ', in the clean build');
  await checkSolverDraws(clean);
  await checkCppEngine(clean, true);
  await checkSolverThreads(clean, `, in the clean build, over ${STANDALONE_TRANSPORT}`);
  await checkCleanProse(clean, REMOVED_PROSE, fullSentences);
} finally {
  browser.close();
  srv.close();
  try { rmSync(built, { force: true }); } catch {}
  try { rmSync(cleanBuilt, { force: true }); } catch {}
}

console.log('\n' + '-'.repeat(66));
if (failures.length){
  console.log(`${pass} passed, ${failures.length} FAILED\n`);
  for (const f of failures) console.log('  FAIL  ' + f);
  process.exit(1);
}
console.log(`${pass} checks passed, 0 failed`);
