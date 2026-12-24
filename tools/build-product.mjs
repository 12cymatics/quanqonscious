#!/usr/bin/env node
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { basename, join } from 'node:path';
import { NAME, REPO, buildProduct, sha256 } from './product-files.mjs';

const { folder, zip } = buildProduct(join(REPO, 'product', 'dist'));
const files = readdirSync(folder);
const total = files.reduce((n, file) => n + statSync(join(folder, file)).size, 0);
console.log(`wrote ${NAME}/  ${files.length} files, ${(total / 1024).toFixed(1)} KB`);
console.log(`wrote ${basename(zip)}  ${(statSync(zip).size / 1024).toFixed(1)} KB  sha256 ${sha256(readFileSync(zip))}`);
