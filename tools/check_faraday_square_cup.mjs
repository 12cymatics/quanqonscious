#!/usr/bin/env node
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { buildProduct } from './product-files.mjs';

let pass = 0;
const failures = [];
const ok = (c, label, detail = '') => {
  console.log(`  ${c ? 'ok  ' : 'FAIL'} ${label}${c || !detail ? '' : `  -- ${detail}`}`);
  if (c) pass++; else failures.push(label);
};
const section = t => console.log(`\n${t}`);
const sleep = ms => new Promise(done => setTimeout(done, ms));

const BROWSER = [process.env.CHROME, process.env.CHROMIUM, '/usr/bin/google-chrome', '/usr/bin/google-chrome-stable',
  '/usr/bin/chromium', '/usr/bin/chromium-browser', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome']
  .filter(Boolean).find(p => { try { return statSync(p).isFile(); } catch { return false; } });
if (!BROWSER) throw new Error('No Chrome or Chromium found. Set CHROME=/path/to/chrome.');

const scratch = mkdtempSync(join(tmpdir(), 'square-cup-')), saves = join(scratch, 'saves');
mkdirSync(saves);
const { folder } = buildProduct(join(scratch, 'dist'));
const guide = readFileSync(join(folder, 'GUIDE.html'), 'utf8').replace(/&nbsp;/g, ' ').replace(/&ndash;/g, '–');

const chrome = spawn(BROWSER, ['--headless=new', '--no-sandbox', '--disable-dev-shm-usage', '--use-angle=swiftshader',
  '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--window-size=1360,900', '--force-device-scale-factor=1',
  `--user-data-dir=${join(scratch, 'profile')}`, '--remote-debugging-port=0', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const address = await new Promise((done, miss) => {
  let said = '';
  chrome.stderr.on('data', d => { said += d; const hit = said.match(/ws:\/\/\S+/); if (hit) done(hit[0]); });
  chrome.once('exit', code => miss(new Error(`${BROWSER} stopped with ${code}.\n${said}`)));
});
const socket = new WebSocket(address);
await new Promise((done, miss) => { socket.onopen = done; socket.onerror = miss; });
let asked = 0;
const waiting = new Map(), listeners = [];
socket.onmessage = ({ data }) => {
  const m = JSON.parse(data);
  if (m.id === undefined) { for (const f of listeners) f(m); return; }
  const { done, miss } = waiting.get(m.id);
  waiting.delete(m.id);
  if (m.error) miss(new Error(JSON.stringify(m.error))); else done(m.result);
};
const send = (method, params = {}, sessionId) => new Promise((done, miss) => {
  waiting.set(++asked, { done, miss });
  socket.send(JSON.stringify({ id: asked, method, params, sessionId }));
});

try {
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  const errors = [], outside = [];
  listeners.push(m => {
    if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
    if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.push(m.params.args.map(a => a.value ?? a.description).join(' '));
    if (m.method === 'Network.requestWillBeSent' && /^(https?|wss?):/.test(m.params.request.url)) outside.push(m.params.request.url);
  });
  const page = (method, params) => send(method, params, sessionId);
  for (const domain of ['Page', 'Runtime', 'Network']) await page(`${domain}.enable`);
  await send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: saves });
  const run = async code => {
    const r = await page('Runtime.evaluate', { expression: `(async () => { ${code} })()`, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };
  const text = id => run(`return document.getElementById('${id}').innerText.replace(/\\s+/g, ' ').trim();`);
  const value = id => run(`return document.getElementById('${id}').value;`);
  const press = selector => run(`const e = document.querySelector(${JSON.stringify(selector)}); for (let d = e.closest('details'); d; d = d.parentElement.closest('details')) d.open = true; e.click();`);
  const enter = (id, v) => run(`const e = document.getElementById('${id}'); for (let d = e.closest('details'); d; d = d.parentElement.closest('details')) d.open = true; e.value = ${JSON.stringify(String(v))}; for (const x of ['input', 'change']) e.dispatchEvent(new Event(x, { bubbles: true }));`);
  const until = async (seconds, look) => {
    const end = Date.now() + seconds * 1000;
    let last;
    do { last = await look(); if (last) return last; await sleep(500); } while (Date.now() < end);
    return last;
  };
  const picture = async selector => {
    const clip = await run(`const q = document.querySelector('${selector}').getBoundingClientRect(); return { x: q.left + scrollX, y: q.top + scrollY, width: q.width, height: q.height, scale: 1 };`);
    const { data } = await page('Page.captureScreenshot', { format: 'png', clip, captureBeyondViewport: true });
    return run(`const bitmap = await createImageBitmap(await (await fetch('data:image/png;base64,${data}')).blob()), c = new OffscreenCanvas(96, 96), pen = c.getContext('2d');
      pen.drawImage(bitmap, 0, 0, 96, 96); return Array.from(pen.getImageData(0, 0, 96, 96).data).filter((_, q) => q % 4 < 3);`);
  };
  const apart = (a, b) => a.reduce((s, x, q) => s + Math.abs(x - b[q]), 0) / a.length;
  const saved = async (many, seconds) => until(seconds, () => {
    const files = readdirSync(saves).filter(f => f.endsWith('.png'));
    return files.length >= many ? files.sort((a, b) => statSync(join(saves, a)).mtimeMs - statSync(join(saves, b)).mtimeMs).at(-1) : null;
  });
  const width = name => { const b = readFileSync(join(saves, name)); return b.subarray(1, 4).toString() === 'PNG' ? b.readUInt32BE(16) : 0; };
  const number = (s, pattern) => Number((s.match(pattern) || [])[1]?.replace(/,/g, ''));

  section('the square cup starts by itself');
  await page('Page.navigate', { url: pathToFileURL(join(folder, 'faraday-cell.html')).href });
  ok(await until(60, () => run(`return document.getElementById('startupStatus')?.hidden === true;`)), 'the page opens from the folder and draws its first waves');
  const told = guide.match(/water (\S+) mm deep in a cup (\S+) mm across, on an acrylic plate (\S+) mm thick, driven at (\S+) Hz/).slice(1);
  const here = [await value('cupDepth'), await value('cupSide'), await value('cupThick'), await value('cupHertz')];
  ok(await value('cupPour') === 'water' && await value('cupStuff') === 'acrylic' && told.every((x, q) => Number(x) === Number(here[q])), 'it starts with the cup the guide describes', `${told} / ${here}`);
  const finder = await until(60, async () => { const t = await text('finderSay'); return /\d+ patterns/.test(t) ? t : null; });
  const [, many, low, high] = guide.match(/most easily, (\d+) of them between (\d+) and ([\d,]+) Hz/);
  ok(finder?.startsWith(`${many} patterns between ${low} and ${high.replace(/,/g, '')} Hz.`), `the finder shows the ${many} patterns the guide states`, finder);
  ok(await run(`return document.querySelectorAll('#cupFilm button').length;`) === Number(many), 'each of them has its picture');
  await press('#cupRules');
  ok(/^15 of 15 /.test(await until(60, async () => { const t = await text('cupHeld'); return /\d/.test(t) ? t : null; })), 'the plate meets all 15 of its conditions', await text('cupHeld'));

  section('the waves build and stand');
  const stood = await until(420, async () => { const t = await text('cupStatus'); return /^(Standing|Stopped) at|too thin/.test(t) ? t : null; });
  ok(/^Standing at 57\.8 Hz/.test(stood || ''), 'the driver finds the strength that makes the pattern stand', stood || await text('cupStatus'));
  ok(number(await text('cupLevel'), /^Pushing ([\d.]+) m\/s²/) > number(await text('cupLevel'), /starts at about ([\d.]+)/), 'it pushes harder than the pattern needs to start', await text('cupLevel'));
  const numbers = await text('cupNumbers');
  ok(number(numbers, /highest ([\d.]+) µm/) > 100, 'the waves are more than a tenth of a millimetre high', numbers.slice(0, 200));
  ok(/every 2nd shake · true Faraday waves/.test(numbers), 'the surface beats once in two shakes, as Faraday waves do', numbers.slice(0, 260));
  ok(number(numbers, /balance to (\S+) of the wave speed/) < 1e-4, 'what flows into each cell flows out of it', numbers.slice(0, 420));
  ok(/^1 of /.test(await until(240, async () => { const t = await text('finderFound'); return /^1 of/.test(t) ? t : null; }) || ''), 'the pattern is counted as seen');

  section('its controls');
  const looks = {};
  for (const look of ['water', 'light', 'waves', 'sand', 'plate']) {
    await press(`#cupLook [data-v=${look}]`);
    await sleep(look === 'sand' ? 8000 : 1500);
    looks[look] = await picture('#cupStage');
  }
  const names = Object.keys(looks), same = names.flatMap((a, q) => names.slice(q + 1).filter(b => apart(looks[a], looks[b]) < 1).map(b => `${a} = ${b}`));
  ok(same.length === 0, 'the five looks are five different pictures', same.join(', '));
  await press('#cupLook [data-v=water]');
  await press('#cupTilt [data-v=above]');
  await sleep(1500);
  ok(apart(looks.water, await picture('#cupStage')) > 1, 'from above is a different view');
  await press('#cupTilt [data-v="3d"]');
  await press('#cupPause');
  await sleep(700);
  const held = await text('cTime');
  await sleep(2500);
  ok(held === await text('cTime') && await text('cupPause') === 'resume', 'pause holds the picture');
  await press('#cupPause');
  ok(await until(60, async () => await text('cTime') !== held), 'resume carries on');
  await press('#cupSave');
  const large = await saved(1, 180);
  ok(large && width(large) === 3840, 'save writes a picture 3,840 pixels wide', large ? `${large} ${width(large)}` : await text('cupSaved'));
  await enter('cupHertz', 9);
  ok(/can be solved between/.test(await until(20, async () => { const t = await text('cupFault'); return t || null; })), 'a frequency outside the cup\'s range is refused in words', await text('cupFault'));
  const ring = await text('cupRing');
  await enter('cupStuff', 'steel');
  ok(await until(90, async () => { const t = await text('cupRing'); return t && t !== ring && /rings at|no resonance/.test(t); }), 'a steel plate rings at another frequency', await text('cupRing'));
  await enter('cupStuff', 'acrylic');
  ok(await until(90, async () => await text('cupRing') === ring), 'and an acrylic one at the first again', await text('cupRing'));
  const first = Number(await value('cupHertz'));
  await press('#cupNext');
  ok(await until(60, async () => Number(await value('cupHertz')) > first), 'next pattern goes up to the next one', `${first} -> ${await value('cupHertz')}`);

  section('the round dish');
  await press('#dishSeg [data-v=round]');
  ok(await run(`return !document.getElementById('roundDish').hidden && document.getElementById('cupApp').hidden;`), 'the button shows the round dish');
  const cycle = async () => number(await text('nCycles'), /drive cycle ([\d.]+)/);
  ok(await until(120, async () => await cycle() > 4), 'it runs', await text('runStatus'));
  ok(/^4 crests should grow/.test((await text('advice')).replace(/^Theory: /, '')), 'theory expects the four crests the guide names', await text('advice'));
  ok(/iterations to 1e-11/.test(await text('ro')), 'its pressure is solved to 1e-11', (await text('ro')).slice(0, 300));
  const waves = await picture('#roundDish .stage');
  await press('#viewSeg [data-v=optical]');
  await sleep(2500);
  ok(apart(waves, await picture('#roundDish .stage')) > 1, 'light is a different picture');
  await press('#expSeg [data-s="2048"]');
  await press('#expBtn');
  const small = await saved(2, 180);
  ok(small && small !== large && width(small) === 2048, 'render & save writes a picture 2,048 pixels wide', small ? `${small} ${width(small)}` : await text('expNote'));
  await press('#srcSeg [data-s=modal]');
  ok(/not a Navier–Stokes result/.test(await until(30, async () => { const t = await text('runStatus'); return /Modal/.test(t) ? t : null; })), 'the reference picture says that it is not a solution', await text('runStatus'));
  await run(`document.querySelectorAll('#roundDish details').forEach(d => { d.open = true; });`);
  await sleep(4000);
  const paper = (await run(`return document.getElementById('roundDish').innerText;`)).split('\n').filter(l => /atlas|2017|empirical|printed|replicate|Figure/i.test(l));
  ok(paper.length === 0, 'nothing on it speaks of a table this package leaves out', paper.join(' | '));

  section('the whole visit');
  ok(outside.length === 0, 'the page asked the network for nothing', outside.slice(0, 3).join(' '));
  ok(errors.length === 0, 'no error was thrown or logged', errors.slice(0, 3).join(' | '));
} finally {
  socket.close();
  chrome.removeAllListeners('exit');
  const gone = new Promise(done => chrome.once('exit', done));
  chrome.kill('SIGKILL');
  await gone;
  rmSync(scratch, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 });
}
console.log(`\n${pass} passed, ${failures.length} failed`);
process.exit(failures.length ? 1 : 0);
