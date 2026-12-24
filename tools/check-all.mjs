#!/usr/bin/env node
import { spawnSync } from 'node:child_process';
import { REPO } from './product-files.mjs';

const CHECKS = [
  ['The instructions, and every file a document names', 'python3', ['-B', '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests/test_instructions.py', 'tests/test_documented_paths.py']],
  ['The package a buyer gets', 'node', ['tools/check-product.mjs']],
  ['The 29 methods against the book', 'node', ['tools/check_exact_phi_book.mjs']],
  ['The Vedic Sutra Simulator\'s arithmetic', 'node', ['tools/check_exact_phi_kernel.mjs']],
  ['The Vedic Sutra Simulator in a browser', 'node', ['tools/check_exact_phi_page.mjs']],
  ['The Faraday Cell a buyer gets, in a browser', 'node', ['tools/check_faraday_square_cup.mjs']],
  ['The Stone Basin Studio drawing', 'node', ['faraday/check-scene3d.mjs']],
  ['The Stone Basin Studio page is built from its sources', 'node', ['faraday/check-bundle.mjs']],
  ['The Stone Basin Studio download is built from its sources', 'node', ['faraday/check-zip.mjs']],
];

const failed = [];
for (const [what, command, args] of CHECKS) {
  console.log(`\n${what}: ${command} ${args.join(' ')}`);
  const run = spawnSync(command, args, { cwd: REPO, stdio: 'inherit' });
  if (run.error) console.log(String(run.error));
  if (run.status !== 0) failed.push(what);
}
console.log(failed.length ? `\nfailed: ${failed.join('; ')}` : `\nall ${CHECKS.length} passed`);
process.exit(failed.length ? 1 : 0);
