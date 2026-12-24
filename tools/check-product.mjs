#!/usr/bin/env node
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import vm from 'node:vm';
import { FILES, NAME, REPO, VERSION, buildProduct, productFile, sha256 } from './product-files.mjs';

let pass = 0, fail = 0;
const ok = (c, label, detail = '') => { console.log(`  ${c ? 'ok  ' : 'FAIL'} ${label}${c || !detail ? '' : `  -- ${detail}`}`); c ? pass++ : fail++; };

const scratch = mkdtempSync(join(tmpdir(), 'product-'));
process.on('exit', () => rmSync(scratch, { recursive: true, force: true }));
const { zip } = buildProduct(join(scratch, 'dist'));

const listed = execFileSync('unzip', ['-Z1', zip], { encoding: 'utf8' }).split('\n').filter(x => x && !x.endsWith('/')).sort();
const want = [...FILES.map(f => `${NAME}/${f[1]}`), `${NAME}/SHA256SUMS.txt`].sort();
ok(JSON.stringify(listed) === JSON.stringify(want), `the package holds exactly its ${want.length} files`, listed.join(' '));
const packed = name => execFileSync('unzip', ['-p', zip, `${NAME}/${name}`], { maxBuffer: 1 << 28 });
const text = name => packed(name).toString('utf8');
for (const entry of FILES)
  ok(packed(entry[1]).equals(productFile(entry)), `${entry[1]} is made from ${entry[0]} as it is now`);
const sums = FILES.map(([, to]) => `${sha256(packed(to))}  ${to}`).join('\n');
ok(text('SHA256SUMS.txt') === `${sums}\n`, 'SHA256SUMS.txt is right for every other file');
const committed = execFileSync('git', ['-C', REPO, 'ls-files', 'product/dist'], { encoding: 'utf8' }).trim();
ok(!committed, 'no built package is committed', committed);

for (const name of ['START-HERE.html', 'GUIDE.html', 'LICENSE.txt', 'THIRD-PARTY-NOTICES.txt']) {
  const stated = [...new Set(text(name).match(/\b\d+\.\d+\.\d+\b/g) || [])];
  ok(stated.length === 1 && stated[0] === VERSION, `${name} states version ${VERSION}`, stated.join(' '));
}
for (const to of FILES.map(f => f[1]).filter(t => t.endsWith('.html'))) {
  const outside = text(to).match(/(?:src|href)\s*=\s*["']https?:\/\/[^"']+|url\(\s*["']?https?:\/\/[^)]+|@import\s+["']https?:\/\/[^"']+/g) || [];
  ok(outside.length === 0, `${to} loads nothing from the network`, outside.slice(0, 3).join(' '));
}
for (const name of ['START-HERE.html', 'GUIDE.html']) {
  const links = [...text(name).matchAll(/href="([^"]+)"/g)].map(m => m[1]);
  ok(links.length > 0 && links.every(l => want.includes(`${NAME}/${l}`)), `every link in ${name} is a file in the package`, links.join(' '));
}

const kernel = text('faraday-cell.html').match(/<script id="faradayKernel">([\s\S]*?)<\/script>/)[1];
const loaded = { exports: {} };
vm.runInNewContext(kernel, { module: loaded });
const { ATLAS, CELLS } = loaded.exports;
ok(Object.keys(ATLAS).length === 0, 'the Faraday page carries no atlas record', Object.keys(ATLAS).join(' '));
ok(Object.values(CELLS).every(cell => cell.atlas === null), 'no cell of the Faraday page names an atlas');

const plain = s => s.replace(/<[^>]*>/g, '').replace(/&middot;/g, '·').replace(/&omega;/g, 'ω').replace(/&amp;/g, '&').replace(/\s+/g, ' ').trim();
const names = (label, name) => label === name || label.startsWith(`${name} `);
for (const [, page, rows] of text('GUIDE.html').matchAll(/<table data-page="([^"]+)">([\s\S]*?)<\/table>/g)) {
  const markup = text(page).replace(/<(script|style)\b[\s\S]*?<\/\1>/g, '').split('<div id="retainedDiagnostics"')[0];
  const labels = [...markup.matchAll(/>([^<>]+)</g)].map(m => plain(m[1])).filter(Boolean);
  const buttons = [...markup.matchAll(/<button\b(?![^>]*id="pre-)[^>]*>([\s\S]*?)<\/button>/g)].map(m => plain(m[1])).filter(b => /[A-Za-z]/.test(b));
  const told = [...rows.matchAll(/<th>([\s\S]*?)<\/th>/g)].flatMap(m => plain(m[1]).split(', '));
  const gone = told.filter(name => !labels.some(label => names(label, name)));
  const untold = buttons.filter(label => !told.some(name => names(label, name)));
  ok(told.length > 0 && gone.length === 0, `every control the guide describes is on ${page}`, gone.join(', '));
  ok(buttons.length > 0 && untold.length === 0, `every button on ${page} is in the guide`, untold.join(', '));
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
