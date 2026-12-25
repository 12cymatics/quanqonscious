import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, readdirSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..');
export const NAME = 'QuanQonscious-Simulation-Suite';
export const VERSION = '1.2.0';
export const RELEASED = new Date(Date.UTC(2026, 11, 24));

export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

function endOfObject(text, open) {
  let depth = 0;
  let quote = '';
  for (let i = open; i < text.length; i++) {
    const c = text[i];
    if (quote) {
      if (c === '\\') i++;
      else if (c === quote) quote = '';
    } else if (c === '"' || c === "'" || c === '`') quote = c;
    else if (c === '{') depth++;
    else if (c === '}' && --depth === 0) return i + 1;
  }
  throw new Error(`the object that opens at ${open} never closes`);
}

function emptied(text, name) {
  const heads = [...text.matchAll(new RegExp(`\\bconst ${name}\\s*=\\s*(?=\\{)`, 'g'))];
  if (heads.length !== 1) throw new Error(`expected one object named ${name}, found ${heads.length}`);
  const open = heads[0].index + heads[0][0].length;
  return `${text.slice(0, open)}{}${text.slice(endOfObject(text, open))}`;
}

function changed(text, from, to, times) {
  const found = [...text.matchAll(from)].length;
  if (found !== times) throw new Error(`expected ${times} of ${from}, found ${found}`);
  return text.replace(from, () => to);
}

function withoutAtlas(page) {
  return changed(emptied(page, 'ATLAS'), /atlas:\s*(["'])(?:small|medium)\1,\s*reps:\s*\d+,\s*note:\s*(["'])(?:(?!\2).)*\2/g,
    'atlas:null,reps:0,note:"no atlas in this build"', 2);
}

export function faradayPage(page) {
  let out = changed(withoutAtlas(page), /<meta name="claude:search" content="[^"]*">\n/g, '', 1);
  out = changed(out, /<script type="module">const h=self\.claude\?\.hot(?:(?!<\/script>)[\s\S])*<\/script>\n/g, '', 1);
  out = changed(out, /<div class="fld">(?=\s*<label class="lab" for="configurationMode">)/g, '<div class="fld" style="display:none">', 1);
  out = changed(out, /<label class="hint">(?=<input type="checkbox" id="comparePaper">)/g, '<label style="display:none">', 1);
  out = changed(out, /empirical <b id="oFold"><\/b>-fold<br>/g, '<span hidden>empirical <b id="oFold"></b>-fold</span>', 1);
  out = changed(out, /&nbsp; conf <b id="oConf"><\/b><br>\s*<span id="oRisk"><\/span>/g, '<span hidden>conf <b id="oConf"></b><span id="oRisk"></span></span>', 1);
  out = changed(out, /    \['empirical fold',(?:(?!\n    \['states drawn')[\s\S])*\n(?=    \['states drawn')/g, '', 1);
  return changed(out, /  cells\.push\(\['printed classification',(?:(?!no atlas for this diameter)[\s\S])*no atlas for this diameter<\/span>', false\]\);\n/g, '', 1);
}

export function basinPage(page) {
  let out = withoutAtlas(page);
  out = changed(out, /<label [^>]*>(?=<input type="checkbox" id="comparePaper">)/g, '<label style="display:none">', 1);
  out = changed(out, /comparePaper:\s*true\b/g, 'comparePaper:false', 1);
  out = changed(out, /The paper atlas is optional comparison data and never selects nonlinear patterns\./g,
    'This build carries no paper atlas.', 1);
  return changed(out, /Open (?:the extracted )?index\.html/g, 'Open stone-basin-studio.html', 3);
}

export const FILES = [
  ['product/START-HERE.html', 'START-HERE.html'],
  ['product/GUIDE.html', 'GUIDE.html'],
  ['product/LICENSE.txt', 'LICENSE.txt'],
  ['product/THIRD-PARTY-NOTICES.txt', 'THIRD-PARTY-NOTICES.txt'],
  ['faraday_square_cup.html', 'faraday-cell.html', faradayPage],
  ['vedic_v18.51.1_exact_phi.html', 'vedic-sutra-simulator.html'],
  ['faraday-cell/faraday-cell-standalone.html', 'stone-basin-studio.html', basinPage],
];

export function productFile([from, , change]) {
  const raw = readFileSync(join(REPO, from));
  return change ? Buffer.from(change(raw.toString('utf8')), 'utf8') : raw;
}

export function buildProduct(out) {
  const folder = join(out, NAME);
  const zip = join(out, `${NAME}-${VERSION}.zip`);
  rmSync(out, { recursive: true, force: true });
  mkdirSync(folder, { recursive: true });
  const sums = FILES.map(entry => {
    const bytes = productFile(entry);
    writeFileSync(join(folder, entry[1]), bytes);
    return `${sha256(bytes)}  ${entry[1]}`;
  });
  writeFileSync(join(folder, 'SHA256SUMS.txt'), `${sums.join('\n')}\n`);
  for (const file of readdirSync(folder)) utimesSync(join(folder, file), RELEASED, RELEASED);
  utimesSync(folder, RELEASED, RELEASED);
  execFileSync('zip', ['-X', '-q', '-r', '-9', zip, NAME], { cwd: out, env: { ...process.env, TZ: 'UTC' } });
  return { folder, zip };
}
