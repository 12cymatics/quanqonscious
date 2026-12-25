import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import vm from 'node:vm';
import { MessageChannel, Worker } from 'node:worker_threads';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const PAGE = join(ROOT, 'vedic_v18.51.1_exact_phi.html');
const HTML = readFileSync(PAGE, 'utf8');
const start = HTML.indexOf('const KERNEL_FACTORY = () => {');
const end = HTML.indexOf('\nconst KERNEL = KERNEL_FACTORY();');
if (start < 0 || end < 0 || end < start) {
  console.error('FAIL -- KERNEL_FACTORY could not be located in the page');
  process.exit(1);
}
const K = new vm.Script(HTML.slice(start, end) + '\nKERNEL_FACTORY();',
  { filename: PAGE, lineOffset: HTML.slice(0, start).split('\n').length - 1 }).runInThisContext();
const { Q, A4 } = K;

let pass = 0;
const failures = [];
function ok(cond, label, detail) {
  if (cond) { pass++; console.log('  ok   ' + label); }
  else { failures.push(label + (detail ? '  -- ' + detail : '')); console.log('  FAIL ' + label + (detail ? '  -- ' + detail : '')); }
}
const section = t => console.log('\n' + t);
const throwsRange = f => { try { f(); return false; } catch (e) { return e instanceof RangeError; } };

let seed = 0x5eedn;
const rnd = bits => {
  let r = 0n;
  for (let i = 0; i < bits; i += 31) { seed = (seed * 1103515245n + 12345n) % 2147483648n; r = (r << 31n) | seed; }
  return r >> BigInt(Math.ceil(bits / 31) * 31 - bits);
};
const euclid = (a, b) => { a = a < 0n ? -a : a; b = b < 0n ? -b : b; while (b) [a, b] = [b, a % b]; return a; };
const X = A4;
const PARAMS = (o = {}) => ({ flowNu: X.fromQ(Q.mk(1n, 4n)), flowDrive: X.ZERO, dt: X.fromQ(Q.mk(1n, 64n)), dielectricScale: X.fromQ(Q.mk(1n, 8n)), coherence: Q.mk(1n, 4n),
  appliedH: X.fromQ(Q.mk(1n, 64n)), mstvq: X.fromQ(Q.mk(1n, 128n)),
  tgcr: X.fromQ(Q.mk(1n, 256n)), zpe: X.fromQ(Q.mk(1n, 512n)), zpeSource: X.ZERO,
  geoD: X.fromQ(Q.mk(1n, 16n)), geoM: X.fromQ(Q.mk(1n, 8n)), geoP: X.fromQ(Q.mk(1n, 128n)),
  polarisation: Q.ONE, vortex: Q.ZERO, ...o });
const S = x => {
  if (!Q.isExact(x)) throw new Error(`an interval where an exact value is compared: ${Q.toString(x)}`);
  return { n: x.n.toString(), d: x.d.toString() };
};
const modelRun = (act, mode, glide = 10) => {
  let formula = null, ramp = [], k = 0;
  return (eng, p) => {
    if (!formula) formula = K.formulaOf(eng.psi, act, mode, K.timeOf(eng.frame));
    const rs = K.rampStep(ramp, act, glide); ramp = rs.ramp;
    const next = K.step(eng, p, rs.active, mode, formula, k < glide ? Q.mk(1n, BigInt(glide)) : Q.ZERO);
    if (k < glide) k++;
    return next;
  };
};
const fromQ = o => 'lo' in o ? Object.freeze({ lo: fromQ(o.lo), hi: fromQ(o.hi) }) : Q.mk(BigInt(o.n), BigInt(o.d));
const ident = (x, y) => Q.isExact(x) ? Q.isExact(y) && x.n === y.n && x.d === y.d : !Q.isExact(y) && ident(x.lo, y.lo) && ident(x.hi, y.hi);
const sameQ = (a, b) => a.length === b.length && a.every((x, i) => ident(x, b[i]));
const absB = v => v < 0n ? -v : v;
const TIGHT = 200n;
const tight = x => {
  if (Q.isExact(x)) return true;
  const wn = x.hi.n * x.lo.d - x.lo.n * x.hi.d, wd = x.hi.d * x.lo.d;
  return [[1n, 1n], [absB(x.lo.n), x.lo.d], [absB(x.hi.n), x.hi.d]].some(([mn, md]) => (wn << TIGHT) * md <= mn * wd);
};
const near = (x, y) => Q.agree(x, y) && tight(x) && tight(y);
const nearAll = (a, b) => a.length === b.length && a.every((x, i) => near(x, b[i]));
const zeroish = x => Q.mayZero(x) && tight(x);
const apart = (a, b) => a.some((x, i) => !Q.agree(x, b[i]));
const mid = q => Q.isExact(q) ? q : Q.mul(Q.add(q.lo, q.hi), Q.HALF);
const exactly = f => { K.setExactBits(null); try { return f(); } finally { K.setExactBits(4096); } };
const energyQ = p => p.reduce((s, x) => Q.add(s, Q.mul(x, x)), Q.ZERO);
const reference = cases => JSON.parse(execFileSync('python3', [join(ROOT, 'tools', 'vedic_reference.py')],
  { input: JSON.stringify({ cases }), maxBuffer: 1 << 28 }).toString()).results;

section('self-tests');
let tests = [];
try { tests = K.runSelfTests(); } catch (e) { ok(false, 'runSelfTests', e.message); }
ok(tests.length >= 90, `runSelfTests passes all ${tests.length}`);


section('canonical rationals');
{
  let bad = 0, n = 0;
  for (let t = 0; t < 3000; t++) {
    let num = rnd(1 + (t * 37) % 400);
    const den = t % 3 === 0 ? (1n << BigInt(t % 300)) : (rnd(1 + (t * 53) % 400) | 1n) << BigInt(t % 5);
    if (t % 7 === 0) num = -num;
    if (den === 0n) continue;
    if (t % 11 === 0) num <<= BigInt(t % 90);
    n++;
    const q = Q.mk(num, den);
    const g = euclid(num, den);
    const wantN = num === 0n ? 0n : num / g, wantD = num === 0n ? 1n : den / g;
    if (q.n !== wantN || q.d !== wantD) bad++;
  }
  ok(bad === 0, `Q.mk reduces ${n} fractions by Euclid's gcd (a third with power-of-two denominators)`, `${bad} differ`);
}


section('storage');
{
  ok(K.STORE_BITS === null, 'STORE_BITS is null: no value is rounded where it is stored');
  let moved = 0, n = 0;
  for (let t = 0; t < 2000; t++) {
    let num = rnd(1 + (t * 29) % 700) + 1n;
    const den = rnd(1 + (t * 41) % 700) + 1n;
    if (t % 2) num = -num;
    const x = Q.mk(num, den);
    n++;
    if (K.storeQ(x) !== x) moved++;
  }
  const wide = Q.add(Q.mk(rnd(4200) | 1n, rnd(4200) | 1n), Q.ZERO);
  ok(moved === 0 && !Q.isExact(wide) && K.storeQ(wide) === wide,
     `storeQ returns each of ${n} rationals, and an interval, as the very value it was given`, `${moved} moved`);
  const refuses = v => { try { K.storeQ(v); return false; } catch (e) { return e instanceof TypeError; } };
  ok([1.5, NaN, 3n, null, { n: 1n }, { n: 1n, d: 0n }, { lo: Q.ONE, hi: Q.ZERO }].every(refuses),
     'storeQ refuses anything that is not an exact rational or an interval with its ends in order');
  ok(Q.isExact(K.storeBudget()) && K.storeBudget().n === 0n, 'the rounding a storage boundary adds is exactly zero');
}


section('certified arithmetic');
{
  ok(K.workBits() === 256 && K.exactBits() === 4096 && K.MAX_WORK_BITS === 65536,
     'a value is exact up to 4096 bits, then an interval at 256 bits, replayed at up to 65536');
  const W = BigInt(K.workBits());
  const le = (a, b) => a.n * b.d <= b.n * a.d;
  const bare = {
    add: (a, b) => ({ n: a.n * b.d + b.n * a.d, d: a.d * b.d }),
    sub: (a, b) => ({ n: a.n * b.d - b.n * a.d, d: a.d * b.d }),
    mul: (a, b) => ({ n: a.n * b.n, d: a.d * b.d }),
    div: (a, b) => b.n < 0n ? { n: -a.n * b.d, d: a.d * -b.n } : { n: a.n * b.d, d: a.d * b.n }
  };
  const holds = (v, x) => Q.isExact(v) ? v.n * x.d === x.n * v.d : le(v.lo, x) && le(x, v.hi);
  const pow2 = d => (d & (d - 1n)) === 0n;
  const sgnB = x => x.n > 0n ? 1 : x.n < 0n ? -1 : 0;
  const floorB = x => { const z = x.n / x.d; return x.n % x.d !== 0n && x.n < 0n ? z - 1n : z; };
  const asQ = x => Q.mk(x.n, x.d);
  const xs = [];
  let enclosed = 0, dyadic = 0, narrow = 0;
  for (let t = 0; t < 120; t++) {
    const n = (rnd(2100 + (t * 13) % 900) + 1n) * (t % 3 ? 1n : -1n), d = rnd(2100 + (t * 7) % 900) + 1n;
    const x = { n, d }, v = Q.add(asQ(x), Q.ZERO);
    if (Q.isExact(v)) continue;
    xs.push([x, v]);
    if (le(v.lo, x) && le(x, v.hi) && !le(v.hi, v.lo)) enclosed++;
    if (pow2(v.lo.d) && pow2(v.hi.d)) dyadic++;
    const wn = v.hi.n * v.lo.d - v.lo.n * v.hi.d, wd = v.hi.d * v.lo.d;
    if ((wn << (W - 1n)) * x.d <= absB(x.n) * wd) narrow++;
  }
  const n = xs.length;
  ok(n >= 100 && enclosed === n && dyadic === n && narrow === n,
     `${n} rationals of more than 4096 bits are each carried as an interval with dyadic ends that contains it and is at most 2^-255 of it wide, checked in bare BigInt`,
     `${enclosed} enclosed, ${dyadic} dyadic, ${narrow} narrow`);
  let opsOk = 0, opsN = 0;
  const bad = [];
  for (let t = 0; t + 1 < xs.length; t += 2) {
    const [x, u] = xs[t], [y, v] = xs[t + 1], small = { n: BigInt(t) - 51n, d: 7n };
    for (const op of ['add', 'sub', 'mul', 'div']) {
      opsN += 2;
      if (holds(Q[op](u, v), bare[op](x, y))) opsOk++; else bad.push(op);
      if (holds(Q[op](u, asQ(small)), bare[op](x, small))) opsOk++; else bad.push(op + ' by a small rational');
    }
    opsN += 2;
    if (holds(Q.neg(u), { n: -x.n, d: x.d })) opsOk++; else bad.push('neg');
    if (holds(Q.abs(u), { n: absB(x.n), d: x.d })) opsOk++; else bad.push('abs');
  }
  ok(opsOk === opsN, `${opsN} interval sums, differences, products, quotients, negations and absolute values each contain the exact result, computed in bare BigInt`,
     bad.slice(0, 4).join(', '));
  let exactOk = 0, exactN = 0;
  for (let t = 0; t < 400; t++) {
    const x = { n: rnd(1 + t % 900) - rnd(1 + (t * 3) % 900), d: rnd(1 + (t * 5) % 900) + 1n };
    const y = { n: rnd(1 + (t * 7) % 900) + 1n, d: rnd(1 + (t * 11) % 900) + 1n };
    for (const op of ['add', 'sub', 'mul', 'div']) {
      exactN++;
      const got = Q[op](asQ(x), asQ(y)), w = bare[op](x, y);
      if (Q.isExact(got) && got.n * w.d === w.n * got.d && euclid(got.n, got.d) === 1n) exactOk++;
    }
  }
  ok(exactOk === exactN, `${exactN} operations on rationals that stay under 4096 bits give the exact reduced result, checked in bare BigInt`);
  let decided = 0, decN = 0, floorBits = 0, replayed = 0;
  for (let t = 0; t + 1 < xs.length; t += 2) {
    const [x, u] = xs[t], [y, v] = xs[t + 1];
    decN += 3;
    if (Q.sign(u) === sgnB(x)) decided++;
    if (Q.cmp(u, v) === sgnB(bare.sub(x, y))) decided++;
    const f = K.certify(() => Q.floor(Q.add(asQ(x), Q.ZERO)), 256);
    if (f.value === floorB(x)) decided++;
    if (f.bits > 256) replayed++;
    floorBits = Math.max(floorBits, f.bits);
  }
  ok(decided === decN && replayed > 0 && K.workBits() === 256,
     `${decN} signs, comparisons and floors decided from intervals are the exact ones, computed in bare BigInt; ${replayed} floors of values with long integer parts were replayed, at up to ${floorBits} bits`);
  const [x0, u0] = xs[0];
  const z = Q.sub(u0, u0);
  const undecided = f => { try { f(); return false; } catch (e) { return e instanceof K.NeedPrecision; } };
  ok(!Q.isExact(z) && [() => Q.sign(z), () => Q.isZero(z), () => Q.eq(z, Q.ZERO), () => Q.cmp(z, Q.ZERO), () => Q.floor(z), () => Q.div(Q.ONE, z)].every(undecided),
     'u - u for an interval u reaches across zero, and its sign, zero test, equality, comparison, floor and reciprocal are each refused as undecided');
  ok(Q.agree(z, Q.ZERO) && Q.mayZero(z) && !Q.agree(u0, Q.add(u0, Q.ONE)) && !Q.mayZero(u0) && throwsRange(() => Q.div(u0, Q.ZERO)),
     'a claim is refuted only by disjoint ends: u - u may be zero, u and u + 1 cannot agree, and a division by an exact zero is a RangeError');
  const x0q = asQ(x0);
  const nudged = k => () => Q.sign(Q.sub(Q.add(x0q, asQ({ n: x0.n, d: x0.d << BigInt(k) })), x0q));
  const c = K.certify(nudged(900), 256);
  ok(c.value === sgnB(x0) && c.bits === 1024 && K.workBits() === 256,
     `the sign of (x + x 2^-900) - x, undecided at 256 bits, is decided by replaying at 512 and then 1024 bits (${c.bits}), and the working precision is restored`);
  let refusedAt = null;
  try { K.certify(nudged(70000), 256); } catch (e) { refusedAt = e instanceof RangeError ? K.workBits() : 'not a RangeError: ' + e.message; }
  ok(refusedAt === 256, 'the sign of (x + x 2^-70000) - x is refused with a RangeError once 65536 bits do not decide it, and the working precision is restored', String(refusedAt));
  const kept = exactly(() => Q.add(x0q, Q.ZERO));
  ok(Q.isExact(kept) && kept.n * x0.d === x0.n * kept.d && K.exactBits() === 4096,
     'with no limit on exact size the same value stays an exact rational, and the limit is restored');
}


section('refusal, not clamping');
{
  ok(Object.keys(K.SUTRA_ARG_SPEC).length === 29 && Object.values(K.SUTRA_ARG_SPEC).every(a => a.length === 0),
     'no method takes an operand from a control: every operand is read from the field');
  let strength = 0;
  for (let id = 1; id <= 29; id++) {
    if (throwsRange(() => K.checkStrength(id, Q.mk(101n, 100n)))) strength++;
    if (throwsRange(() => K.checkStrength(id, Q.mk(-1n, 100n)))) strength++;
  }
  ok(strength === 58, `${strength}/58 strengths outside [0, 1] refused`);
}


section('the 29 formulas against an independent transcription');
{
  const states = [['the seed', K.initState()]];
  for (let k = 0; k < 6; k++) states.push([`state ${k}`, Array.from({ length: 16 }, () => {
    const n = rnd(6) - 32n + BigInt(k), d = rnd(2) + 1n; return Q.mk(n === 0n ? 1n : n, d); })]);
  states.push(['odd denominators', Array.from({ length: 16 }, (_, v) => Q.mk(BigInt(v * v * 37 - 4000), BigInt(300 + 200 * (v % 5))))]);
  states.push(['inside (-1, 1)', Array.from({ length: 16 }, (_, v) => Q.mk(BigInt(((v * 7919) % 199) - 99), 101n))]);
  states.push(['tens', Array.from({ length: 16 }, (_, v) => Q.mk(BigInt(((v + 3) * 104729) % 91 - 45), 7n))]);
  states.push(['all negative', K.initState().map(x => Q.neg(Q.abs(x)))]);
  const zeroAt = (p, v) => p.map((x, i) => i === v ? Q.ZERO : x);
  const seedS = K.initState();
  states.push(['a zero base vertex (S6)', zeroAt(seedS, 0)]);
  states.push(['a zero complement numerator (S13)', zeroAt(seedS, 12)]);
  states.push(['a zero root (S19)', zeroAt(seedS, 9)]);
  const evenSum = seedS.filter((_, i) => !(i & 1)).reduce((s, x) => Q.add(s, x), Q.ZERO);
  states.push(['a zero half-sum (S25)', seedS.map((x, v) => v === 0 ? Q.sub(x, evenSum) : x)]);
  states.push(['lambda_0 = lambda_2 = 0 (GRVQ)', K.forwardL([Q.ZERO, Q.mk(3n), Q.ZERO, Q.mk(5n)]).map((x, v) => Q.add(x, K.initDielectric()[v]))]);
  const times = [Q.ZERO, Q.mk(1500n), Q.mk(2000n), Q.mk(9001n, 3n)];
  const cases = [], meta = [];
  states.forEach(([name, psi], si) => {
    for (let id = 1; id <= 29; id++) {
      const spec = K.SUTRA_ARG_SPEC[id], dom = K.ARG_DOMAIN[id];
      const vecs = [[Q.ONE, ...spec.map(a => a.def)], [Q.mk(3n, 7n), ...spec.map(a => a.def)]];
      spec.forEach((a, i) => { for (const b of [dom[i].lo, dom[i].hi]) { const v = [Q.ONE, ...spec.map(x => x.def)]; v[i + 1] = b; vecs.push(v); } });
      vecs.forEach((a, vi) => {
        const gain = vi % 2 ? Q.HALF : Q.ONE, t = times[(si + id + vi) % times.length];
        let js;
        try { const c = K.certify(() => K.applySutra(id, psi, a, { t, gain })); js = { q: c.value, bits: c.bits }; }
        catch (e) { js = { refused: e instanceof RangeError ? e.message : 'not a RangeError: ' + e.message }; }
        cases.push({ kind: 'sutra', id, psi: psi.map(S), args: a.map(S), gain: S(gain), t: S(t) });
        meta.push({ id, name, js, psi, a, gain, t });
      });
    }
  });
  const out = reference(cases);
  let agree = 0, refusedBoth = 0, exactAlso = 0, widest = 0;
  const bad = [], refusals = {};
  const within = (v, x) => Q.isExact(v) ? ident(v, x) : Q.mayLe(v.lo, x) && Q.mayLe(x, v.hi) && tight(v);
  out.forEach((r, i) => {
    const m = meta[i];
    if (r.refused || m.js.refused) {
      if (r.refused && m.js.refused && !m.js.refused.startsWith('not a')) { refusedBoth++; (refusals[m.name] = refusals[m.name] || new Set()).add(m.id); }
      else bad.push(`S${m.id} on ${m.name}: reference ${r.refused ? 'refuses (' + r.refused + ')' : 'computes'}, kernel ${m.js.refused || 'computes'}`);
      return;
    }
    widest = Math.max(widest, m.js.bits);
    if (m.js.q.every(Q.isExact)) exactAlso++;
    if (r.psi.every((x, j) => within(m.js.q[j], fromQ(x)))) agree++;
    else bad.push(`S${m.id} on ${m.name}: values differ`);
  });
  ok(bad.length === 0 && agree + refusedBoth === cases.length,
     `${cases.length} applications (${states.length} fields x 29 methods, two strengths, two gains, four times): ${agree} are the reference's exact field (${exactAlso} exact outright, the rest certified intervals that contain it, decided at up to ${widest} bits), ${refusedBoth} refused by both`, bad.slice(0, 4).join('; '));
  const refusedIds = new Set(Object.values(refusals).flatMap(x => [...x]));
  ok([...refusedIds].every(id => id === 1 || id === 12), 'the only refusals are repetends over three digits (S1, S12)', [...refusedIds].join(','));
  const gcases = [], gmeta = [];
  for (let k = 0; k < 40; k++) {
    const lam = [0, 1, 2, 3].map(j => Q.mk(rnd(9) - 256n, rnd(4) + 1n));
    if (k % 5 === 0) lam[(k / 5) % 4] = Q.ZERO;
    const kk = k % 4, t = Q.mk(BigInt(k * 777), 1n);
    gcases.push({ kind: 'grvq', psi: [], lambda: lam.map(S), k: kk, t: S(t) });
    let js; try { js = S(exactly(() => K.grvqDelta(lam, kk, t))); } catch (e) { js = e instanceof RangeError ? 'refused' : 'not a RangeError: ' + e.message; }
    gmeta.push(js);
  }
  const gout = reference(gcases);
  ok(gout.every((r, i) => (r.refused && gmeta[i] === 'refused') || (r.delta && r.delta.n === gmeta[i].n && r.delta.d === gmeta[i].d)),
     'GRVQ.evolveExact (s9 + s7 + s10 + s6 + s14 + s15 + s28 + s29) equals the reference on 40 lambdas, zeros included');
  const bcases = states.slice(0, 8).map(([, psi], i) => ({ kind: 'setB', psi: psi.map(S), s: S(Q.mk(BigInt(i + 1), 13n)) }));
  const bout = reference(bcases);
  ok(bout.every((r, i) => exactly(() => K.mstvqB(states[i][1], Q.mk(BigInt(i + 1), 13n))).every((x, j) => S(x).n === r.B[j].n && S(x).d === r.B[j].d)),
     'MSTVQ.setB equals the reference on 8 states');
}

section('the statements each formula carries');
{
  const corpus = K.formulaCorpusAudit(Array.from({ length: 29 }, (_, i) => i + 1));
  let held = 0, refused = 0, failed = [];
  for (const entry of corpus) for (const r of entry.sutras) {
    if (r.refused) { refused++; continue; }
    if (r.ok) held++; else failed.push(`S${r.id} on state ${entry.corpus}: ${r.claims.filter(c => !c.ok).map(c => c.name).join(',')}`);
  }
  ok(failed.length === 0 && held + refused === 87, `on the corpus: ${held} of 87 hold every statement, ${refused} refused`, failed.join('; '));
  const names = new Set();
  for (const entry of corpus) for (const r of entry.sutras) if (r.claims) for (const c of r.claims) names.add(c.name);
  ok(names.has('vedic_update_zero') && names.has('rot_pair_energy') && names.size === 2, 'two statements are decided for every method: it is the identity at strength zero, and it keeps the energy of the field');
  const all29 = Array.from({ length: 29 }, (_, i) => i + 1);
  let shown = true, why = '';
  const still = [], movedOn = new Map(all29.map(id => [id, 0]));
  for (const entry of corpus) for (const r of entry.sutras) {
    if (r.refused) continue;
    const operands = K.BOOK.operandsOf(r.id, entry.state), terms = K.BOOK.terms(r.id, operands);
    const sameTerms = Array.isArray(r.terms) && r.terms.length === terms.length && r.terms.every((t, i) => Q.eq(t, terms[i]));
    const sameOperands = JSON.stringify(K.serializeExact(r.operands)) === JSON.stringify(K.serializeExact(operands));
    const alpha = Q.isExact(r.alpha) && r.alpha.n * 435n === BigInt(r.id) * r.alpha.d;
    const out = K.BOOK.rotate(entry.state, terms, r.alpha);
    const far = out.reduce((t, x, i) => Q.add(t, Q.mul(Q.sub(x, entry.state[i]), Q.sub(x, entry.state[i]))), Q.ZERO);
    if (!(sameTerms && sameOperands && alpha && Q.agree(r.moved, far))) { shown = false; why = `S${r.id} on state ${entry.corpus}`; }
    if (Q.isExact(r.moved) && r.moved.n === 0n) still.push(`S${r.id} on state ${entry.corpus} (terms ${r.terms.map(Q.toString).join(', ')})`);
    else movedOn.set(r.id, movedOn.get(r.id) + 1);
  }
  ok(shown, 'every audit entry carries the operands it read from the field, alpha = id/435, the terms its method gave and how far it moved the field, and they are the kernel\'s own', why);
  ok(all29.every(id => movedOn.get(id) >= 1), `every one of the 29 moves the field on at least one test state; not moved: ${still.join('; ') || 'none'}`);
  {
    const psi = corpus[1].state, al = Q.mk(3n, 145n), a = Q.mk(5n), b = Q.mk(-12n), c = Q.mk(7n);
    const same = (x, y) => x.every((v, i) => Q.eq(v, y[i]));
    const t1 = Q.mul(al, a), t2 = Q.mul(al, b), merged = Q.div(Q.div(Q.add(t1, t2), Q.sub(Q.ONE, Q.mul(t1, t2))), al);
    ok(same(K.BOOK.rotate(psi, [a, b], al), K.BOOK.rotate(psi, [b, a], al)) && same(K.BOOK.rotate(psi, [a, b, c], al), K.BOOK.rotate(psi, [c, a, b], al)) &&
       same(K.BOOK.rotate(psi, [a, b], al), K.BOOK.rotate(psi, [merged], al)) && same(K.BOOK.rotate(psi, [a, Q.neg(a)], al), psi),
       'as vedic_field.py has it, every term turns every matched pair, so the field receives the sum of the terms\' angles: the order of the terms does not matter, two terms act as one with the angles added, and opposite terms cancel');
  }
  const page = HTML.match(/sutra: \{\n\s*draws:[^\n]*\n\s*theorems: \[([^\]]*)\]/);
  const cited = page ? new Set([...page[1].matchAll(/'([^']+)'/g)].map(m => m[1])) : new Set();
  const missing = [...names].filter(n => !cited.has(n));
  ok(page && missing.length === 0, 'every statement decided is cited by the sutra channel', missing.join(', '));
  const act = [2, 9, 12, 22, 29].map(id => ({ id, strength: Q.HALF }));
  const go = modelRun(act, 'SERIES');
  let eng = K.initEngine(), runOk = true;
  for (let s = 0; s < 6; s++) { eng = go(eng, PARAMS({ vortex: Q.ONE }));
    for (const a of act) if (!K.formulaClaims(a.id, eng.psi, a.strength).ok) runOk = false; }
  ok(runOk, 'no statement is refuted for S2, S9, S12, S22, S29 on six steps of a run, at the live strength, with the field in certified intervals');
}

section('the couplings: lambda, GRVQ, MSTVQ, kappa');
{
  const sgn = (i, k) => ((i >> k) & 1) ? 1n : -1n;
  const inv = p => [0, 1, 2, 3].map(k => Q.mul(p.reduce((s, x, i) => sgn(i, k) > 0n ? Q.add(s, x) : Q.sub(s, x), Q.ZERO), Q.mk(1n, 16n)));
  const fwd = l => Array.from({ length: 16 }, (_, i) => l.reduce((s, x, k) => sgn(i, k) > 0n ? Q.add(s, x) : Q.sub(s, x), Q.ZERO));
  const seedS = K.initState();
  ok(sameQ(K.inverseL(seedS), [3n, 4n, 5n, 6n].map(n => Q.mk(n))) && sameQ(inv(seedS), K.inverseL(seedS)),
     "the seed's lambda is (3, 4, 5, 6): lambda_k = sum_i s_ik psi_i / 16, recomputed here");
  ok(sameQ(fwd([3n, 4n, 5n, 6n].map(n => Q.mk(n))).map((x, v) => Q.add(x, K.initDielectric()[v])), seedS) && seedS.every(x => x.n !== 0n),
     'the seed is forward(lambda) plus the dielectric seed, and no vertex is zero');
  let feedOk = true;
  for (const [id, k] of [[1, 0], [5, 1], [9, 2], [14, 3]]) {
    const t = Q.mk(2500n), gain = Q.mk(3n, 4n), rec = [], al = Q.mul(Q.mul(Q.mk(BigInt(id), 435n), Q.HALF), gain);
    const out = K.applySutra(id, seedS, Q.HALF, { t, gain, record: rec });
    const field = K.vedicField(id, seedS, K.sutraArgs(id, Q.HALF), al).p;
    const d = Q.mul(K.grvqDelta(inv(seedS), k, t), al);
    const lam = inv(out), lamF = inv(field);
    if (!lam.every((x, j) => near(x, j === k ? Q.add(lamF[j], d) : lamF[j])) || !near(rec[0].grvq.delta, d)) feedOk = false;
  }
  ok(feedOk, 'S1, S5, S9 and S14 add GRVQ(lambda of their input) x their alpha to lambda_0, 1, 2, 3 of their result and change no other lambda');
  const act = [{ id: 1, strength: Q.mk(3n, 10n) }, { id: 3, strength: Q.mk(1n, 5n) }, { id: 22, strength: Q.HALF }, { id: 27, strength: Q.HALF }];
  const p = PARAMS({ vortex: Q.ONE });
  const run = K.certify(() => {
    const go = modelRun(act, 'SERIES');
    let eng = K.initEngine();
    for (let s = 0; s < 3; s++) eng = go(eng, p);
    const L = K.formulaOf(eng.psi, act, 'SERIES', K.timeOf(eng.frame)), tenth = Q.mk(1n, 10n);
    const nxt = K.step(eng, p, act, 'SERIES', L, tenth);
    let shares = L.grvqRecord.length === 3, x = L.afterS;
    for (const g of L.grvqRecord) {
      const s = act.find(a => a.id === g.id), k = (g.id - 1) % 4;
      const want = Q.mul(K.grvqDelta(inv(x), k, L.time), Q.mul(Q.mk(BigInt(g.id), 435n), s.strength));
      if (g.k !== k || !near(g.delta, want)) shares = false;
      x = K.injectLambda(x, k, g.delta);
    }
    const a1 = Q.mul(Q.mk(1n, 435n), act[0].strength);
    const B = K.mstvqB(L.afterD, a1), b2 = B.reduce((s, y) => Q.add(s, Q.mul(y, y)), Q.ZERO);
    const T = [0, 1, 2].map(i => Q.sub(Q.mul(B[i], B[i]), Q.mul(Q.HALF, b2)));
    let fb = L.afterD;
    for (let k = 0; k < 3; k++) fb = K.injectLambda(fb, k, Q.mul(T[k], Q.mk(1n, 200000000n)));
    const trace = Q.add(Q.add(T[0], T[1]), T[2]);
    const gc = K.grvqClaims(L.record.filter(r => r.grvq).map(r => r.grvq).concat(L.grvqRecord), L.time);
    return { shares, stage: nearAll(x, L.afterD), mstvq: nearAll(fb, L.afterB) && sameQ(L.mstvq.B, B),
             kappa: near(nxt.tgcrKappa, Q.add(eng.tgcrKappa, Q.mul(Q.mul(trace, Q.mk(1n, 500n)), tenth))) && near(trace, Q.neg(Q.mul(Q.HALF, b2))),
             setters: L.record.filter(r => r.B).map(r => r.id), gc };
  });
  const r = run.value;
  ok(r.shares && r.stage, `each other active sutra adds GRVQ x its alpha to lambda_(id-1 mod 4), in order, and the stage is their sum (certified at ${run.bits} bits)`);
  ok(r.mstvq, "MSTVQ: B from psi_0+psi_1-psi_14-psi_15 etc. times S1's |alpha|, T_kk / 2e8 into lambda_0..2, recomputed here");
  ok(r.kappa, 'the TGCR stiffness kappa moves by tr T / 500 times the share of the formula put in, and tr T = -|B|^2 / 2 (stress_trace)');
  ok(r.setters.length === 1 && r.setters[0] === 3, 'of the active sutras only S3 sets MSTVQ B in the core (S2, S3 and S29 do)');
  ok(r.gc.ok && r.gc.results.length === 3 * 4, `no coupling statement is refuted on the four feeds (${r.gc.results.length} decided)`);
}

section('the stages of the real field');
{
  const p = PARAMS({ vortex: Q.mk(3n, 2n), zpeSource: X.fromQ(Q.mk(5n, 4n)) });
  const act = [{ id: 9, strength: Q.HALF }, { id: 29, strength: Q.HALF }];
  const id = x => x;
  const run = K.certify(() => {
    const go = modelRun(act, 'SERIES');
    let eng = K.initEngine();
    for (let s = 0; s < 4; s++) eng = go(eng, p);
    const L = eng.last;
    const en = (a, b) => near(energyQ(a), energyQ(b));
    const out = {};
    out.mag = en(K.edgeRotate(L.afterF, L.ctx.magTau, id), L.afterF);
    out.mstvq = en(K.complementRotate(L.afterG, K.mstvqTau(L.wheeler, p)), L.afterG);
    out.tgcr = en(K.edgeRotate(L.afterM, K.tgcrTau(L.afterM, p), id), L.afterM);
    const zr = K.complementRotate(L.afterT, K.zpeTau(L.wheeler, p));
    out.zpe = en(zr, L.afterT);
    const src = Q.mul(Q.mk(1n, 64n), Q.mk(5n, 4n));
    out.drive = sameQ(zr.map((x, v) => [3, 5, 6, 9, 10, 12].includes(v) ? Q.add(x, src) : x), L.afterZ);
    const tauWant = K.MAG_EDGES.map(([v, , h], e) => Q.mul(Q.mk(1n, 64n), Q.sub(L.magAIn[e], Q.mul(Q.mk(1n, 10n), Q.sub(L.magChiIn[h], L.magChiIn[v])))));
    out.tau = nearAll(L.ctx.magTau, tauWant);
    const psi = eng.psi, w = p.vortex;
    const vEdge = (u, h) => Q.mul(w, Q.mul(psi[u], psi[h]));
    const curl = (b, a, c) => Q.sub(Q.add(vEdge(b, b | (1 << a)), vEdge(b | (1 << a), b | (1 << a) | (1 << c))), Q.add(vEdge(b | (1 << c), b | (1 << a) | (1 << c)), vEdge(b, b | (1 << c))));
    const pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
    const sd = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], [0, -1, 0], [1, 0, 0]], asd = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0], [-1, 0, 0]];
    const G = K.tgcrGeometry(psi, w, eng.tgcrKappa);
    let pont = Q.ZERO, fsq = Q.ZERO, dens = true;
    for (let i = 0; i < 16; i++) {
      const loc = pairs.map(([a, c]) => curl(i & ~((1 << a) | (1 << c)), a, c));
      const s3 = [0, 1, 2].map(k => loc.reduce((t, f, q) => Q.add(t, Q.mul(f, Q.mk(BigInt(sd[q][k]), 2n))), Q.ZERO));
      const a3 = [0, 1, 2].map(k => loc.reduce((t, f, q) => Q.add(t, Q.mul(f, Q.mk(BigInt(asd[q][k]), 2n))), Q.ZERO));
      const ss = energyQ(s3), aa = energyQ(a3);
      pont = Q.add(pont, Q.sub(ss, aa)); fsq = Q.add(fsq, Q.add(ss, aa));
      if (!near(G.density[i], Q.sub(ss, aa))) dens = false;
    }
    out.geometry = dens && near(G.pontryagin, pont) && near(G.FSq, fsq);
    out.energy = near(G.energy, Q.add(Q.add(Q.mul(Q.HALF, fsq), Q.mul(Q.mul(Q.HALF, eng.tgcrKappa), energyQ(G.v))), Q.mul(Q.HALF, pont)));
    out.closes = G.cubeFlux.every(zeroish) && G.density.some(x => !Q.mayZero(x));
    out.claims = K.stageClaims(L, p);
    const m = a => a.map(mid), eqE = (a, b) => Q.eq(energyQ(a), energyQ(b));
    const mw = { magneticTraceTotal: mid(L.wheeler.magneticTraceTotal), dielectricTraceTotal: mid(L.wheeler.dielectricTraceTotal) };
    out.exact = exactly(() => {
      const fF = m(L.afterF), fG = m(L.afterG), fM = m(L.afterM), fT = m(L.afterT), ps = m(psi), kap = mid(eng.tgcrKappa);
      const Gx = K.tgcrGeometry(ps, w, kap);
      return { mag: eqE(K.edgeRotate(fF, m(L.ctx.magTau), id), fF), mstvq: eqE(K.complementRotate(fG, K.mstvqTau(mw, p)), fG),
               tgcr: eqE(K.edgeRotate(fM, K.tgcrTau(fM, p), id), fM), zpe: eqE(K.complementRotate(fT, K.zpeTau(mw, p)), fT),
               closes: Gx.cubeFlux.every(Q.isZero) && Gx.density.some(x => !Q.isZero(x)) };
    });
    return out;
  });
  const r = run.value, x = r.exact;
  ok(r.mag && x.mag, `the magnetism stage, every edge rotated by dt A_e axis by axis, keeps the energy (rot_pair_energy): exactly on the exact midpoints of its inputs, and to the width of the intervals on the run (certified at ${run.bits} bits)`);
  ok(r.mstvq && x.mstvq, 'the MSTVQ stage keeps the energy, exactly on exact inputs and to the width of the intervals on the run');
  ok(r.tgcr && x.tgcr, 'the TGCR stage keeps the energy, exactly on exact inputs and to the width of the intervals on the run');
  ok(r.zpe && x.zpe, "ZPE's rotation keeps the energy, exactly on exact inputs and to the width of the intervals on the run");
  ok(r.drive, 'and the drive dt x source is added to the six inertial vertices only');
  ok(r.tau, "the magnetism stage turns each edge by dt times the whole potential on it, Faraday part included");
  let rotOk = true;
  for (const [x, y, t] of [[3, -2, 1 / 7], [-5, 11, -2], [1, 0, 1 / 3]]) {
    const [u, w] = K.rotPair(Q.mk(BigInt(x)), Q.mk(BigInt(y)), Q.parse(t === 1 / 7 ? '1/7' : t === -2 ? '-2' : '1/3'));
    const th = 2 * Math.atan(t), c = Math.cos(th), s = Math.sin(th);
    if (Math.abs(Number(u.n) / Number(u.d) - (c * x + s * y)) > 1e-12 || Math.abs(Number(w.n) / Number(w.d) - (c * y - s * x)) > 1e-12) rotOk = false;
  }
  ok(rotOk, 'a pair rotation by t is the rotation by 2 arctan t, against floats');
  ok(r.geometry, "TGCR: F = d1 v, v = omega psi_t psi_h, split at each vertex by the Hodge tables; F^F and |F|^2 recomputed here");
  ok(r.energy, 'TGCR energy = |F|^2/2 + kappa |v|^2/2 + eta F^F with eta = 1/2');
  ok(r.closes && x.closes, 'the vortex curvature closes on every cube and is not zero: exactly on the exact midpoints of the field, and to the width of the intervals on the run');
  ok(r.claims.ok, `no stage statement is refuted (${r.claims.results.map(c => c.name).join(', ')})`);
}

const EXPORT_CASES = [['9,11,29', 'PARALLEL', Q.ONE, 0n, Q.ONE], ['3,9,11,25,29', 'SYMMETRIC_CONCURRENT', Q.mk(3n, 10n), 1n, Q.TWO],
                      ['1', 'SERIES', Q.HALF, 0n, Q.ONE]];
section('step export');
{
  for (const [ids, mode, strength, drive, vortex] of EXPORT_CASES) {
    const active = ids.split(',').map(Number).map(id => ({ id, strength }));
    const run = K.certify(() => {
      const go = modelRun(active, mode);
      let e = K.initEngine();
      for (let s = 0; s < 2; s++) e = go(e, PARAMS({ zpeSource: X.fromQ(Q.mk(drive)), vortex }));
      return e;
    });
    const eng = run.value;
    const file = JSON.parse(JSON.stringify({ frame: eng.frame, last: K.serializeLast(eng.last), psi: K.serializeState(eng.psi),
      dielectric: eng.dielectric.map(K.serializeQ), tgcrKappa: K.serializeQ(eng.tgcrKappa),
      mayaPhase: K.serializeQ(eng.mayaPhase), mayaErr: K.serializeQ(eng.mayaErr),
      magA: eng.magA.map(K.serializeQ), magChi: eng.magChi.map(K.serializeQ), flow: eng.flow.map(K.serializeQ) }));
    const L = file.last, where = `${mode} ${ids}, step 2`;
    let same = false, why = '';
    try {
      const fromA = o => A4.mk(fromQ(o.a), fromQ(o.b), fromQ(o.c), fromQ(o.d));
      const p = Object.fromEntries(Object.entries(L.params).map(([k, v]) => [k, ('a' in v && 'b' in v) ? fromA(v) : fromQ(v)]));
      const actOf = list => list.map(x => x.args ? { id: x.id, strength: fromQ(x.strength), args: x.args.map(fromQ) } : { id: x.id, strength: fromQ(x.strength) });
      const act = actOf(L.activeSutras), FF = L.formula;
      if (L.workBits !== run.bits || L.exactBits !== 4096) throw new Error(`the file records ${L.workBits} and ${L.exactBits} bits, the run used ${run.bits} and 4096`);
      K.setWorkBits(L.workBits);
      const whole = K.formulaOf(FF.input.map(fromQ), actOf(FF.activeSutras), FF.composition, fromQ(FF.time));
      const formula = FF.taking ? K.formulaTaking(whole, FF.taking.map(fromQ), fromQ(FF.takingKappa)) : whole;
      const replay = K.step({ psi: L.input.map(fromQ), dielectric: L.dielectricIn.map(fromQ),
                              energyLedger: null, frame: L.frameIn, last: null, tgcrKappa: fromQ(L.tgcrKappaIn),
                              mayaPhase: fromQ(L.mayaPhaseIn), mayaErr: fromQ(L.mayaErrIn),
                              magA: L.magAIn.map(fromQ), magChi: L.magChiIn.map(fromQ), flow: L.flowIn.map(fromQ) }, p, act, L.composition, formula, fromQ(L.formulaPart));
      same = JSON.stringify(K.serializeState(replay.psi)) === JSON.stringify(file.psi) &&
             JSON.stringify(replay.dielectric.map(K.serializeQ)) === JSON.stringify(file.dielectric) &&
             JSON.stringify(K.serializeQ(replay.tgcrKappa)) === JSON.stringify(file.tgcrKappa) &&
             JSON.stringify(replay.magA.map(K.serializeQ)) === JSON.stringify(file.magA) &&
             JSON.stringify(replay.magChi.map(K.serializeQ)) === JSON.stringify(file.magChi) &&
             JSON.stringify(K.serializeLast(replay.last)) === JSON.stringify(L);
      if (!same) why = 'the replay differs from the file';
    } catch (e) { why = e.message; }
    finally { K.setWorkBits(256); }
    ok(same, `${where}: replays from its exported file alone, bit for bit, at the ${L.workBits} bits it records`, why);
    ok(L.magnetismIn.closed && L.tgcr.cubeFlux.map(fromQ).every(zeroish),
       `${where}: the flux it starts from and the vortex curvature it ends with close on every cube, to the width of their intervals`);
    ok(L.lambdaIn.length === 4 && L.lambdaOut.length === 4 && L.sutraRecord.length === active.length * (mode === 'SYMMETRIC_CONCURRENT' ? 2 : 1),
       `${where}: carries lambda in and out and one record per formula applied`);
  }
}

section('the formula');
{
  const red = (n, d) => { const g = euclid(n, d) || 1n; return [n / g, d / g]; };
  const eqF = (q, [n, d]) => q.n === n && q.d === d;
  const tg = [{ id: 9, strength: Q.mk(3n, 10n) }];
  const f = K.formulaOf(K.initState(), tg, 'SERIES', K.timeOf(0));
  ok(f.active.length === 1 && eqF(f.active[0].strength, [3n, 10n]) && f.record.length === 1 && eqF(f.record[0].alpha, red(9n * 3n, 435n * 10n)) &&
     sameQ(f.delta, f.afterB.map((x, i) => Q.sub(x, K.initState()[i]))),
     'the formula runs each sutra at its setting, alpha = id/435 x setting, and its change is the field after it less the field it was calculated from');
  const quartet = [2, 6, 23, 26].map(id => ({ id, strength: Q.ONE }));
  const p = PARAMS({ vortex: Q.ONE });
  const run = K.certify(() => {
    const go = modelRun(quartet, 'PARALLEL');
    let e = K.initEngine(), first = null, shareOk = true, sameF = true, heldOk = true, ledgerZero = true;
    const parts = [];
    for (let s = 1; s <= 14; s++) {
      e = go(e, p);
      const L = e.last;
      if (!first) first = L.formula;
      if (L.formula !== first) sameF = false;
      parts.push(Q.toString(L.part));
      if (!(ident(L.part, s <= 10 ? Q.mk(1n, 10n) : Q.ZERO) && sameQ(L.afterF, L.input.map((x, i) => Q.add(x, Q.mul(first.delta[i], L.part)))))) shareOk = false;
      if (!(Q.isExact(L.stepError.delta) && L.stepError.delta.n === 0n)) ledgerZero = false;
      if (s > 10 && !near(L.eFinal, L.e0)) heldOk = false;
    }
    return { sameF, shareOk, heldOk, ledgerZero, parts };
  });
  const r = run.value;
  ok(r.sameF && r.shareOk, `the formula is calculated once and put in over the glide in equal shares of 1/10, then none of it is applied (certified at ${run.bits} bits)`, r.parts.join(' '));
  ok(r.heldOk && r.ledgerZero, 'after the glide, with no drive, no step moves the energy of the field: no step rounds anything, and the energy before and after each step agree to the width of their intervals');
}

section('taking a formula back');
{
  const noShare = () => Array(16).fill(Q.ZERO);
  const isNone = a => a.every(x => Q.isExact(x) && x.n === 0n);
  const seedE = energyQ(K.initState());
  const course = (p, plan, n = 4) => K.certify(() => {
    let e = K.initEngine(), formula = null, ramp = [], k = 0, act = [];
    let carried = noShare(), carriedKappa = Q.ZERO, leaving = noShare(), leavingKappa = Q.ZERO;
    let baseHeld = true, replays = true;
    const set = a => {
      const base = e.psi.map((x, i) => Q.sub(Q.sub(x, carried[i]), leaving[i]));
      formula = K.formulaOf(base, a, 'SERIES', K.timeOf(e.frame));
      leaving = leaving.map((x, i) => Q.add(x, carried[i])); leavingKappa = Q.add(leavingKappa, carriedKappa);
      carried = noShare(); carriedKappa = Q.ZERO; k = 0; act = a;
    };
    const tick = () => {
      const gliding = k < n, rs = K.rampStep(ramp, act, n);
      const part = gliding ? Q.mk(1n, BigInt(n)) : Q.ZERO, out = gliding ? Q.mk(BigInt(n), BigInt(n - k)) : Q.ZERO;
      const shared = K.formulaTaking(formula, leaving.map(x => Q.mul(x, out)), Q.mul(leavingKappa, out));
      const before = e;
      e = K.step(e, p, rs.active, 'SERIES', shared, part);
      if (gliding) {
        const left = Q.mk(BigInt(n - k - 1), BigInt(n - k)), done = k === n - 1;
        carried = carried.map((x, i) => Q.add(x, Q.mul(formula.delta[i], part)));
        carriedKappa = Q.add(carriedKappa, Q.mul(formula.kappaFeed, part));
        leaving = done ? noShare() : leaving.map(x => Q.mul(x, left));
        leavingKappa = done ? Q.ZERO : Q.mul(leavingKappa, left);
        k++;
      }
      carried = K.carryThrough(carried, e.last);
      leaving = K.carryThrough(leaving, e.last);
      ramp = rs.ramp;
      if (!near(energyQ(e.psi.map((x, i) => Q.sub(Q.sub(x, carried[i]), leaving[i]))), seedE)) baseHeld = false;
      const FF = JSON.parse(JSON.stringify(K.serializeLast(e.last))).formula;
      const whole = K.formulaOf(FF.input.map(fromQ), FF.activeSutras.map(x => ({ id: x.id, strength: fromQ(x.strength) })), FF.composition, fromQ(FF.time));
      const again = K.step(before, p, rs.active, 'SERIES', K.formulaTaking(whole, FF.taking.map(fromQ), fromQ(FF.takingKappa)), part);
      if (!sameQ(again.psi, e.psi)) replays = false;
    };
    const marks = [];
    for (const [a, steps] of plan) { set(a); for (let j = 0; j < steps; j++) tick(); marks.push({ energy: energyQ(e.psi), none: isNone(leaving), carriedNone: carried.every(zeroish) }); }
    return { marks, baseHeld, replays };
  });
  const s3 = [{ id: 3, strength: Q.ONE }], trio = [9, 11, 29].map(id => ({ id, strength: Q.ONE }));
  const p = PARAMS({ vortex: Q.ONE });
  const a = course(p, [[s3, 6], [[], 6]]).value;
  ok(!near(a.marks[0].energy, seedE) && near(a.marks[1].energy, seedE) && a.marks[1].none && a.marks[1].carriedNone,
     'a formula switched off after its glide is taken back out over the next glide: nothing of it is left and the field has the energy of the seed again',
     `${Q.toString(a.marks[0].energy).slice(0, 40)} -> ${Q.toString(a.marks[1].energy).slice(0, 40)}`);
  const b = course(p, [[s3, 2], [[], 6]]).value;
  ok(near(b.marks[1].energy, seedE) && b.marks[1].none && b.marks[1].carriedNone,
     'switched off half-way up its glide, only the share that went in is taken back, and the field has the energy of the seed again');
  const c = course(p, [[s3, 2], [trio, 2], [s3, 6], [[], 6]]).value;
  ok(near(c.marks[3].energy, seedE) && c.marks[3].none && c.marks[3].carriedNone,
     'through changes made mid-glide (S3, then S9 S11 S29, then S3, then none) every share that went in comes back out');
  ok(a.baseHeld && b.baseHeld && c.baseHeld,
     'at every step the field less what the formulas put in has exactly the energy of the seed: the stages turn the shares with the field');
  ok(a.replays && b.replays && c.replays,
     'every step replays from the formula its export carries, the share being taken back included');
}

section('glide');
{
  const red = (n, d) => { if (d < 0n) { n = -n; d = -d; } const g = euclid(n, d) || 1n; return [n / g, d / g]; };
  const F = (n, d = 1n) => red(n, d);
  const add = ([a, b], [c, d]) => red(a * d + c * b, b * d), sub = ([a, b], [c, d]) => red(a * d - c * b, b * d), mul = ([a, b], [c, d]) => red(a * c, b * d);
  const eqF = (q, [n, d]) => q.n === n && q.d === d;
  const at = (from, to, k, n) => add(from, mul(sub(to, from), F(BigInt(Math.min(k, n)), BigInt(n))));
  const s9 = q => [{ id: 9, strength: q }];
  let r = [], up = true;
  const seen = [];
  for (let j = 1; j <= 12; j++) {
    const x = K.rampStep(r, s9(Q.mk(1n, 2n)), 10); r = x.ramp;
    const want = at(F(0n), F(1n, 2n), j, 10);
    seen.push(x.active.length ? Q.toString(x.active[0].strength) : 'none');
    if (!(x.active.length === 1 && x.active[0].id === 9 && eqF(x.active[0].strength, want) && eqF(x.active[0].args[0], want))) up = false;
  }
  ok(up, 'switched on, a formula rises from 0 by the same share each step, reaches its setting at the end of the glide and holds it (ramp_steady, ramp_end, ramp_hold)', seen.join(' '));
  r = [];
  for (let j = 0; j < 5; j++) r = K.rampStep(r, s9(Q.mk(1n, 2n)), 10).ramp;
  const ch = K.rampStep(r, s9(Q.mk(1n, 10n)), 10);
  ok(ch.active.length === 1 && eqF(ch.active[0].strength, at(F(1n, 4n), F(1n, 10n), 1, 10)),
     'a setting changed mid-glide glides on from where the strength stood (ramp_zero, ramp_restart)', Q.toString(ch.active[0].strength));
  let d = ch.ramp, down = [];
  for (let j = 1; j <= 10; j++) { const x = K.rampStep(d, [], 10); d = x.ramp; down.push(x.active.length); }
  ok(down.slice(0, 9).every(n => n === 1) && down[9] === 0 && d.length === 0,
     'a formula switched off glides down to nothing over the glide and is then gone', down.join(','));
  r = [];
  for (let j = 0; j < 4; j++) r = K.rampStep(r, s9(Q.mk(1n, 2n)), 10).ramp;
  const re = [];
  for (let j = 1; j <= 5; j++) { const x = K.rampStep(r, s9(Q.mk(1n, 2n)), 4); r = x.ramp; re.push(x.active[0].strength); }
  ok(re.every((q, i) => eqF(q, at(F(1n, 5n), F(1n, 2n), i + 1, 4))),
     'a glide length changed mid-glide goes on from where the strength stood, over the new number of steps', re.map(Q.toString).join(' '));
  r = [];
  for (let j = 0; j < 12; j++) r = K.rampStep(r, s9(Q.mk(3n, 10n)), 10).ramp;
  const held = [];
  for (let j = 0; j < 3; j++) { const x = K.rampStep(r, s9(Q.mk(3n, 10n)), 25); r = x.ramp; held.push(x.active[0].strength); }
  ok(held.every(q => eqF(q, F(3n, 10n))), 'a formula held at its setting stays there exactly when the glide length changes', held.map(Q.toString).join(' '));
  const mix = K.rampStep([], [{ id: 29, strength: Q.ONE }, { id: 3, strength: Q.ONE }, { id: 11, strength: Q.ONE }], 3);
  ok(mix.active.map(a => a.id).join(',') === '3,11,29' && mix.active.every(a => eqF(a.strength, F(1n, 3n))),
     'the formulas run in id order, each at its share of the glide', mix.active.map(a => `S${a.id}·${Q.toString(a.strength)}`).join(' '));
  const throws = f => { try { f(); return false; } catch { return true; } };
  ok(throws(() => K.rampStep([], s9(Q.ONE), 0)) && throws(() => K.rampStep([], s9(Q.ONE), 1.5)) &&
     throws(() => K.rampStep([], [...s9(Q.ONE), ...s9(Q.HALF)], 10)) && throws(() => K.rampStep([], s9(Q.mk(3n, 2n)), 10)),
     'a glide that is not a whole number of steps of at least 1, a formula set twice, or a strength outside [0, 1] is refused');
}

section('series / parallel / concurrent');
{
  const seedState = K.initState();
  for (const ids of ['', '9', '5,22', '1,4,26', '3,9,11,25,29']) {
    const active = ids ? ids.split(',').map(Number).map(id => ({ id, strength: Q.mk(1n, 2n) })) : [];
    const a = K.modeAudit(seedState, active);
    ok(a.ok && a.results.length > 0, `modeAudit on {${ids}} decides ${a.results.length} identities and all hold`);
    if (active.length) {
      const shared = K.modeComparison(seedState, active, a.states), fresh = K.modeComparison(seedState, active);
      ok(shared.modes.every(m => sameQ(shared.states[m], fresh.states[m]) && ident(shared.energies[m], fresh.energies[m])),
         `{${ids}}: the comparison from the audit's states equals a fresh one`);
      if (active.length > 1) ok(shared.allDistinct, `{${ids}}: series, parallel and concurrent give three different fields`);
    }
  }
}

section('Maya coherence flow');
{
  const P = 600n, ONE = 1n << P;
  const fx = q => (q.n << P) / q.d;
  const inQ = (x, br) => (fx(br[0]) <= x + 1n) && (x <= fx(br[1]) + 1n);
  const atanInv = x => { let s = 0n, t = ONE / x, n = 1n, sg = 1n; const x2 = x * x; while (t > 0n) { s += sg * t / n; t /= x2; n += 2n; sg = -sg; } return s; };
  const PI = 16n * atanInv(5n) - 4n * atanInv(239n);
  let E = 0n; { let t = ONE; for (let k = 1n; t > 0n; k++) { E += t; t /= k; } }
  const isqrt = n => { let x = 1n << BigInt((n.toString(2).length + 1) >> 1); for (;;) { const y = (x + n / x) >> 1n; if (y >= x) return x; x = y; } };
  const SQ5 = isqrt(5n << (2n * P));
  const PHI = (ONE + SQ5) / 2n;
  ok(inQ(PI, K.PI_BRACKET), 'pi (Machin, 600 bits) lies in the kernel\'s certified bracket');
  ok(inQ(E, K.E_BRACKET), 'e (series, 600 bits) lies in the kernel\'s bracket');
  ok(inQ(PHI, K.PHI_BRACKET), 'phi (Newton sqrt5, 600 bits) lies in the kernel\'s bracket');
  const mulF = (a, b) => (a * b) >> P, divF = (a, b) => (a << P) / b;
  const sinF = x => { let s = 0n, t = x; for (let k = 1n; t !== 0n; k += 2n) { s += t; t = -mulF(mulF(t, x), x) / ((k + 1n) * (k + 2n)); } return s; };
  const cosF = x => { let s = 0n, t = ONE; for (let k = 0n; t !== 0n; k += 2n) { s += t; t = -mulF(mulF(t, x), x) / ((k + 1n) * (k + 2n)); } return s; };
  let trigOk = true;
  for (const q of ['1/16', '-3/7', '22/29', '1', '-1', '5/9']) for (const n of [6, 40]) {
    const qq = Q.parse(q), t = K.trigEnclose(qq, n);
    if (!inQ(sinF(fx(qq)), t.sin) || !inQ(cosF(fx(qq)), t.cos)) trigOk = false;
  }
  ok(trigOk, 'sin and cos enclosures, at 6 terms and at 40, contain the independent 600-bit series at six rationals in [-1, 1]');
  ok((() => { try { K.trigEnclose(Q.mk(9n, 8n), 40); return false; } catch (e) { return e instanceof RangeError; } })(),
     'outside [-1, 1], where the enclosure is proved, it refuses');
  const A = divF(PHI, E), B = divF(E, PI);
  const betaF = x => mulF(A, sinF(x)) - mulF(B, mulF(mulF(x, x), x));
  let lo = fx(Q.mk(3n, 4n)), hi = ONE;
  for (let i = 0; i < 200; i++) { const m = (lo + hi) >> 1n; if (betaF(m) > 0n) lo = m; else hi = m; }
  ok(fx(K.MAYA_LAYER[0]) < lo && hi < fx(K.MAYA_LAYER[1]), `the layer phi* = ${(Number(lo >> (P - 50n)) / 2 ** 50).toFixed(12)} (independent bisection) lies inside the kernel's bracket`);
  let x = K.MAYA_PHASE0, err = Q.ZERO, xr = fx(K.MAYA_PHASE0), H = fx(K.MAYA_H), within = true, rising = true, below = true, Mok = true;
  let worst = 0;
  for (let s = 0; s < 400; s++) {
    const st = K.mayaStep(x, err);
    for (let j = 0; j < 5; j++) xr += mulF(H, betaF(xr));
    const d = fx(st.next) - xr, bound = fx(st.err) + 2n;
    if ((d < 0n ? -d : d) > bound) within = false;
    worst = Math.max(worst, Number(d < 0n ? -d : d) / Number(ONE));
    if (Q.cmp(st.next, st.phaseIn) <= 0) rising = false;
    if (Q.cmp(st.next, K.MAYA_LAYER[1]) >= 0) below = false;
    if (!(Q.cmp(st.M, Q.mk(19n, 20n)) > 0 && Q.cmp(st.M, Q.mk(21n, 20n)) < 0 && Q.cmp(st.M, Q.ONE) > 0)) Mok = false;
    x = st.next; err = st.err;
  }
  ok(within, `over 400 steps the stored phase stays within its certified error of the exact Euler map (largest gap ${worst.toExponential(1)}, bound ${K.Q.toString(err).length > 40 ? 'below 2^-100' : K.Q.toString(err)})`);
  ok(Q.cmp(err, Q.mk(1n, 1n << 100n)) < 0, 'and that error bound is below 2^-100');
  ok(rising && below, 'the phase rises every step and never reaches the top of the layer bracket (toward_layer)');
  ok(Mok, 'the factor stays in (1, 21/20) while the phase rises (factor_mem, factor_gt_one_iff)');
  ok(Q.cmp(x, Q.HALF) > 0 && Q.cmp(x, Q.mk(13n, 25n)) < 0, `after 400 steps the phase has flowed from 1/16 to ${(Number(fx(x) >> (P - 40n)) / 2 ** 40).toFixed(4)}, between 1/2 and 0.52`);
}


section('magnetism memory');
{
  const base = PARAMS({ vortex: Q.ONE });
  const act = [9, 11, 29].map(id => ({ id, strength: Q.ONE }));
  const hwf = v => (v & 1) + ((v >> 1) & 1) + ((v >> 2) & 1) + ((v >> 3) & 1);
  const edges = []; for (let a = 0; a < 4; a++) for (let v = 0; v < 16; v++) if (!(v & (1 << a))) edges.push([v, a, v | (1 << a)]);
  const cyc = [Q.ONE, Q.mk(13n, 10n), Q.ONE, Q.mk(7n, 10n)];
  const fl = q => { const m = mid(q); return Number(m.n) / Number(m.d); };
  const run = K.certify(() => {
    let eng = K.initEngine(), inductOk = true, chiOk = true, closedOk = true, gradOk = true, maxA = Q.ZERO, recOk = true, potOk = true, shareOk = true;
    const go = modelRun(act, 'PARALLEL');
    for (let s = 0; s < 40; s++) {
      const prev = eng;
      eng = go(eng, base);
      const L = eng.last, rOut = eng.psi.map(x => Q.mul(x, x));
      const Etot = rOut.reduce((t, x) => Q.add(t, x), Q.ZERO);
      edges.forEach(([v, a, h], e) => {
        const share = Q.div(Q.mul(Q.mk(8n), Q.add(rOut[v], rOut[h])), Etot);
        const k = a >= 2 ? Q.mul(Q.mk(6n, 100n), base.vortex) : Q.mul(Q.mul(Q.mk(3n, 100n), Q.HALF), base.vortex);
        const want = Q.add(Q.mul(Q.mk(499n, 500n), prev.magA[e]), Q.mul(Q.mul(k, cyc[(hwf(v) + a) % 4]), share));
        if (!near(eng.magA[e], want)) inductOk = false;
        maxA = Q.max(maxA, Q.abs(eng.magA[e]));
      });
      for (let v = 0; v < 16; v++) if (!near(eng.magChi[v], Q.add(Q.mul(Q.mk(499n, 500n), prev.magChi[v]), Q.sub(eng.psi[v], prev.psi[v])))) chiOk = false;
      const Ein = prev.psi.reduce((t, x) => Q.add(t, Q.mul(x, x)), Q.ZERO);
      if (!L.shareIn.every((x, v) => near(x, Q.div(Q.mul(Q.mk(16n), Q.mul(prev.psi[v], prev.psi[v])), Ein)))) shareOk = false;
      const md = K.magData(eng.magA, eng.magChi);
      if (!md.closed) closedOk = false;
      if (!K.curlA(K.fullA(Array(32).fill(Q.ZERO), eng.magChi)).every(zeroish)) gradOk = false;
      for (let v = 0; v < 16; v++) {
        let want = Q.ZERO;
        for (let a = 0; a < 4; a++) { const e = edges.findIndex(([t, ax]) => ax === a && t === (v & ~(1 << a))); want = (v & (1 << a)) ? Q.add(want, eng.magA[e]) : Q.sub(want, eng.magA[e]);
          want = Q.sub(want, Q.mul(Q.mk(1n, 10n), Q.sub(eng.magChi[v], eng.magChi[v ^ (1 << a)]))); }
        if (!near(md.potential[v], want)) potOk = false;
      }
      const bv = K.bvecAt(md.flux);
      edges.forEach(([v, , h], e) => {
        const a = bv[v].map(fl), b = bv[h].map(fl), na = Math.hypot(...a), nb = Math.hypot(...b);
        if (na * na <= 1e-6 || nb * nb <= 1e-6) { if (md.reconnections.includes(e)) recOk = false; return; }
        const c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb);
        if (Math.abs(c + 0.7) > 1e-9 && (c < -0.7) !== md.reconnections.includes(e)) recOk = false;
      });
    }
    const smax = Q.mul(Q.mul(Q.abs(base.vortex), Q.mk(6n * 13n * 16n, 1000n)), Q.mk(1001n, 1000n));
    return { inductOk, chiOk, shareOk, gradOk, closedOk, potOk, recOk, smax, maxA, bounded: Q.cmp(maxA, Q.mul(smax, Q.mk(500n))) <= 0,
             helicity: zeroish(K.helicityOf(Array(32).fill(Q.ZERO), eng.magChi)),
             shares: near(K.edgeShares(eng.last.rhoOut).reduce((t, x) => Q.add(t, x), Q.ZERO), Q.mk(32n)) };
  });
  const r = run.value;
  ok(r.inductOk, `A = (499/500) A + omega (6/100 | eta 3/100) m_e share_e on all 32 edges for 40 steps, recomputed here (certified at ${run.bits} bits)`);
  ok(r.chiOk, "the Faraday potential chi = (499/500) chi + (psi_out - psi_in), recomputed here");
  ok(r.shareOk, 'the dielectric is polarised by each vertex share 16 psi_v^2 / E of the field energy, recomputed here');
  ok(r.gradOk, 'the Faraday part of A carries no flux on any of those steps (faraday_flux_free), to the width of the intervals');
  ok(r.closedOk, 'the flux out of every one of the 8 cubes is zero on every step (flux_closed), to the width of the intervals');
  ok(r.potOk, 'the potential at each vertex is div A - (1/10) L chi, recomputed here');
  ok(r.recOk, 'reconnections are exactly the edges where cos(B_i, B_j) < -0.7 (reconnect_iff)');
  ok(r.bounded, `|A| stays within max |A_0|, s/(1 - r) (retention_bound): ${fl(r.maxA).toFixed(3)} <= ${(fl(r.smax) * 500).toFixed(1)}`);
  ok(r.helicity, 'a potential that is all Faraday has no helicity (helicity_of_gradient), to the width of the intervals');
  ok(r.shares, 'the edge shares sum to 32 (edge_share_total)');
  ok(throwsRange(() => K.edgeShares(Array(16).fill(Q.ZERO))) && throwsRange(() => K.energyShare(Array(16).fill(Q.ZERO))),
     'a field with no energy has no shares: refused, not divided by zero');
}

section('no parameter is ignored');
{
  const base = PARAMS();
  const act = [9, 11, 29].map(id => ({ id, strength: Q.ONE }));
  const run = p => K.certify(() => { const go = modelRun(act, 'PARALLEL'); let e = K.initEngine(); for (let s = 0; s < 6; s++) e = go(e, p); return e; }).value;
  const ref = run(base), moved = (a, b) => apart(a.psi, b.psi) || apart(a.dielectric, b.dielectric);
  ok(moved(run({ ...base, vortex: Q.ONE }), ref), 'vortex omega changes the field: some value certainly differs');
  ok(moved(run({ ...base, zpeSource: X.ONE }), ref), 'the drive changes the field');
  ok(moved(run({ ...base, polarisation: Q.ZERO }), ref), 'the polarisation changes the dielectric and the field');
  ok(moved(run({ ...base, tgcr: X.fromQ(Q.mk(1n, 64n)), vortex: Q.ONE }), run({ ...base, vortex: Q.ONE })), 'the TGCR rate changes the field');
  const share = K.energyShare(K.rhoHat(K.initState()));
  const d0 = K.evolveDielectric(K.initDielectric(), act, base, Array(16).fill(Q.ZERO));
  const d1 = K.evolveDielectric(K.initDielectric(), act, { ...base, polarisation: Q.mk(3n, 2n) }, share);
  ok(d1.every(Q.isExact) && d0.every(Q.isExact) && d1.every((q, v) => Q.eq(Q.sub(q, d0[v]), Q.mul(Q.mul(Q.mk(3n, 2n), share[v]), Q.mk(1n, 8n)))),
     'polarisation adds exactly chi share / 8 to each vertex of the dielectric');
  ok(throwsRange(() => K.evolveDielectric(K.initDielectric(), act, base)), 'the dielectric update without the field shares is refused');
}

section('the engine on the torus');
{
  const quarter = t => ((Math.round((t - Math.PI / 4) / (Math.PI / 2)) % 4) + 4) % 4;
  const sgnb = (k, b) => ((k >> b) & 1) ? 1 : -1;
  const at = k => [quarter(Math.atan2(sgnb(k, 3), sgnb(k, 0)) + Math.PI), quarter(Math.atan2(sgnb(k, 2), sgnb(k, 1)) + Math.PI)];
  const P = Array.from({ length: 16 }, (_, k) => at(k));
  ok(P.every(([r, s], k) => K.ringThetaOf(k) === r && K.ringPhiOf(k) === s) && new Set(P.map(([r, s]) => r * 4 + s)).size === 16,
     'every vertex sits at the lattice position tessVertexToTorus\'s angles give it, each position once');
  const step4 = (a, b) => (b - a + 4) % 4 === 1 ? 1 : (a - b + 4) % 4 === 1 ? -1 : 0;
  const edgeOf = (u, w) => { const a = Math.log2(u ^ w), base = Math.min(u, w); return [K.MAG_EDGES.findIndex(([v, b]) => v === base && b === a), u < w ? 1 : -1]; };
  const side = (A, u, w) => { const [e, sg] = edgeOf(u, w); return sg > 0 ? A[e] : Q.neg(A[e]); };
  const circ = (A, cs) => cs.reduce((t, u, k) => Q.add(t, side(A, u, cs[(k + 1) % 4])), Q.ZERO);
  const squares = [];
  for (let a = 0; a < 4; a++) for (let b = a + 1; b < 4; b++) for (let v = 0; v < 16; v++) if (!(v & ((1 << a) | (1 << b))))
    squares.push([v, v ^ (1 << a), v ^ (1 << a) ^ (1 << b), v ^ (1 << b)]);
  const classify = cs => {
    const th = cs.map(k => P[k][0]), ph = cs.map(k => P[k][1]);
    if (ph.every(x => x === ph[0]) && new Set(th).size === 4) return { kind: 'hole', ring: ph[0], dir: step4(th[0], th[1]) };
    if (th.every(x => x === th[0]) && new Set(ph).size === 4) return { kind: 'tube', ring: th[0], dir: step4(ph[0], ph[1]) };
    const u = cs.map(k => [(P[k][0] - th[0] + 5) % 4 - 1, (P[k][1] - ph[0] + 5) % 4 - 1]);
    let area = 0; for (let k = 0; k < 4; k++) area += u[k][0] * u[(k + 1) % 4][1] - u[(k + 1) % 4][0] * u[k][1];
    const lo = (xs) => { const m = [...new Set(xs)]; return (m[1] - m[0] + 4) % 4 === 1 ? m[0] : m[1]; };
    return { kind: 'cell', r: lo(th), s: lo(ph), orient: Math.sign(area), unit: Math.abs(area) === 2 };
  };
  const C = squares.map(classify);
  ok(C.filter(c => c.kind === 'hole').length === 4 && C.filter(c => c.kind === 'tube').length === 4 &&
     new Set(C.filter(c => c.kind === 'cell' && c.unit).map(c => c.r * 4 + c.s)).size === 16,
     'the 24 squares are 4 loops round the torus, 4 round the tube and the 16 unit cells, each once (hole_loop, tube_loop, cells_tile)');
  const read = (A, chi) => {
    const AF = K.MAG_EDGES.map(([v, , h], e) => Q.sub(A[e], Q.mul(Q.mk(1n, 10n), Q.sub(chi[h], chi[v]))));
    const hole = [], tube = [], cells = [[], [], [], []];
    squares.forEach((cs, i) => { const c = C[i], x = circ(A, cs);
      if (c.kind === 'hole') hole[c.ring] = c.dir > 0 ? x : Q.neg(x);
      else if (c.kind === 'tube') tube[c.ring] = c.dir > 0 ? x : Q.neg(x);
      else cells[c.r][c.s] = c.orient > 0 ? x : Q.neg(x); });
    const flow = K.MAG_EDGES.map(([v, a, h], e) => {
      const d = (a === 0 || a === 3) ? step4(P[v][0], P[h][0]) : step4(P[v][1], P[h][1]);
      return d > 0 ? AF[e] : Q.neg(AF[e]); });
    return { hole, tube, cells, flow };
  };
  const same = (a, b) => a.length === b.length && a.every((x, i) => Array.isArray(x) ? same(x, b[i]) : near(x, b[i]));
  const lawsHold = g => [0, 1, 2, 3].every(s =>
      near(Q.sub(g.hole[(s + 1) % 4], g.hole[s]), Q.neg([0, 1, 2, 3].reduce((t, r) => Q.add(t, g.cells[r][s]), Q.ZERO)))) &&
    [0, 1, 2, 3].every(r =>
      near(Q.sub(g.tube[(r + 1) % 4], g.tube[r]), [0, 1, 2, 3].reduce((t, s) => Q.add(t, g.cells[r][s]), Q.ZERO)));
  let agree = true, laws = true, balanced = true, exact = true, where = '';
  for (let trial = 0; trial < 40; trial++) {
    const A = K.MAG_EDGES.map((_, e) => Q.mk(BigInt(((e + 3) * (trial + 7) * 7919) % 2001 - 1000), BigInt(1 + ((e * trial) % 9))));
    const chi = Array.from({ length: 16 }, (_, v) => Q.mk(BigInt(((v + 1) * (trial + 2) * 104729) % 301 - 150), BigInt(1 + v % 5)));
    const g = read(A, chi), t = K.torusData(A, chi);
    if (![g.hole, g.tube, g.flow, t.hole, t.tube, t.flow, ...g.cells, ...t.cells].every(a => a.every(Q.isExact))) exact = false;
    if (!(same(g.hole, t.hole) && same(g.tube, t.tube) && same(g.cells, t.cells) && same(g.flow, t.flow))) { agree = false; where = 'trial ' + trial; }
    if (!lawsHold(g)) laws = false;
    if (!t.balanced) balanced = false;
  }
  ok(agree && exact, 'the kernel\'s hole, tube and cell fluxes and its edge flows are exactly the gate\'s own circulations on 40 exact potentials', where);
  ok(laws, 'from one loop to the next the flux steps by exactly the circulation of the cells between (hole_flux_step_y/z, tube_flux_step_x/w)');
  ok(balanced, 'the kernel decides all eight strip balances on each of them (cube_strip)');
  const X = A4;
  const params = { flowNu: X.fromQ(Q.mk(1n, 4n)), flowDrive: X.ZERO, dt: X.fromQ(Q.mk(1n, 64n)), dielectricScale: X.fromQ(Q.mk(1n, 8n)), coherence: Q.mk(1n, 4n),
    appliedH: X.fromQ(Q.mk(1n, 64n)), mstvq: X.fromQ(Q.mk(1n, 128n)),
    tgcr: X.fromQ(Q.mk(1n, 256n)), zpe: X.fromQ(Q.mk(1n, 512n)), zpeSource: X.ZERO,
    geoD: X.fromQ(Q.mk(1n, 16n)), geoM: X.fromQ(Q.mk(1n, 8n)), geoP: X.fromQ(Q.mk(1n, 128n)),
    polarisation: Q.ONE, vortex: Q.ONE };
  const act = [9, 11, 29].map(id => ({ id, strength: Q.ONE }));
  const run = K.certify(() => {
    const go = modelRun(act, 'PARALLEL');
    let eng = K.initEngine(), runAgree = true, runLaws = true, nonzero = false;
    for (let s = 0; s < 40; s++) {
      eng = go(eng, params);
      const g = read(eng.magA, eng.magChi), t = K.magData(eng.magA, eng.magChi).torus;
      if (!(same(g.hole, t.hole) && same(g.tube, t.tube) && same(g.cells, t.cells) && same(g.flow, t.flow) && t.balanced)) runAgree = false;
      if (!lawsHold(g)) runLaws = false;
      if (g.hole.some(x => !Q.mayZero(x)) && g.cells.some(r => r.some(x => !Q.mayZero(x)))) nonzero = true;
    }
    return { runAgree, runLaws, nonzero };
  });
  ok(run.value.runAgree && run.value.runLaws && run.value.nonzero,
     `on 40 steps of the S9 · S11 · S29 preset the torus fluxes are the gate's, no balance is refuted, and the loops and cells carry flux, to the width of the intervals (certified at ${run.bits} bits)`);
}


section('the sources of the fields around the construct');
{
  const edgeAt = (u, w) => { const a = Math.log2(u ^ w); return K.MAG_EDGES.findIndex(([v, b]) => v === Math.min(u, w) && b === a); };
  const walkJ = B => {
    const J = new Array(32).fill(Q.ZERO);
    K.MAG_FACES.forEach((f, i) => {
      const v = f.base, cs = [v, v ^ (1 << f.a), v ^ (1 << f.a) ^ (1 << f.b), v ^ (1 << f.b)];
      for (let k = 0; k < 4; k++) { const u = cs[k], w = cs[(k + 1) % 4], e = edgeAt(u, w);
        J[e] = u < w ? Q.add(J[e], B[i]) : Q.sub(J[e], B[i]); }
    });
    return J;
  };
  const inflow = J => Array.from({ length: 16 }, (_, v) => [0, 1, 2, 3].reduce((t, a) => {
    const w = v ^ (1 << a), e = edgeAt(v, w);
    return w < v ? Q.add(t, J[e]) : Q.sub(t, J[e]); }, Q.ZERO));
  const lap = q => Array.from({ length: 16 }, (_, v) => [0, 1, 2, 3].reduce((t, a) => Q.add(t, Q.sub(q[v], q[v ^ (1 << a)])), Q.ZERO));
  const eqv = (a, b) => a.length === b.length && a.every((x, i) => near(x, b[i]));
  let jSame = true, kirch = true, rSame = true, neutral = true, flags = true, where = '';
  for (let trial = 0; trial < 40; trial++) {
    const B = Array.from({ length: 24 }, (_, f) => Q.mk(BigInt(((f + 5) * (trial + 3) * 7907) % 1999 - 999), BigInt(1 + ((f + trial) % 7))));
    const q = Array.from({ length: 16 }, (_, v) => Q.mk(BigInt(((v + 2) * (trial + 11) * 6151) % 401 - 200), BigInt(1 + ((v * trial) % 6))));
    const J = K.currentOf(B);
    if (!(J.every(Q.isExact) && eqv(J, walkJ(B)))) { jSame = false; where = 'trial ' + trial; }
    if (!inflow(J).every(Q.isZero)) kirch = false;
    const rho = K.laplacianV(q);
    if (!(rho.every(Q.isExact) && eqv(rho, lap(q)))) rSame = false;
    if (!Q.isZero(rho.reduce((t, x) => Q.add(t, x), Q.ZERO))) neutral = false;
    const A = K.MAG_EDGES.map((_, e) => Q.mk(BigInt(((e + 1) * (trial + 5) * 3571) % 801 - 400), BigInt(1 + e % 4)));
    const sd = K.sourcesData(A, q);
    if (!(sd.kirchhoff === true && sd.neutral === true && eqv(sd.current, walkJ(K.curlA(A))) && eqv(sd.charge, lap(q)))) flags = false;
  }
  ok(jSame, 'the lattice current is the sum, over the faces round each edge, of their flux the way their boundary runs (J = (d1)^T B), on 40 fluxes', where);
  ok(kirch, 'as much current flows into every vertex as out of it, for any flux (kirchhoff, recomputed from J alone)');
  ok(rSame, 'each vertex\'s charge is the dielectric there less its four neighbours\', summed (rho = (d0)^T d0 q, charge_laplacian), on 40 dielectrics');
  ok(neutral, 'the charges sum to zero (charge_neutral, recomputed)');
  ok(flags, 'sourcesData gives exactly these, and decides both laws true, on 40 potentials and dielectrics');
  const X = A4;
  const params = { flowNu: X.fromQ(Q.mk(1n, 4n)), flowDrive: X.ZERO, dt: X.fromQ(Q.mk(1n, 64n)), dielectricScale: X.fromQ(Q.mk(1n, 8n)), coherence: Q.mk(1n, 4n),
    appliedH: X.fromQ(Q.mk(1n, 64n)), mstvq: X.fromQ(Q.mk(1n, 128n)),
    tgcr: X.fromQ(Q.mk(1n, 256n)), zpe: X.fromQ(Q.mk(1n, 512n)), zpeSource: X.ZERO,
    geoD: X.fromQ(Q.mk(1n, 16n)), geoM: X.fromQ(Q.mk(1n, 8n)), geoP: X.fromQ(Q.mk(1n, 128n)),
    polarisation: Q.ONE, vortex: Q.ONE };
  const act = [9, 11, 29].map(id => ({ id, strength: Q.ONE }));
  const run = K.certify(() => {
    const go = modelRun(act, 'PARALLEL');
    let eng = K.initEngine(), runOk = true, live = 0;
    for (let s = 0; s < 30; s++) {
      eng = go(eng, params);
      const sd = K.sourcesData(eng.magA, eng.dielectric);
      if (!(sd.kirchhoff && sd.neutral && eqv(sd.current, walkJ(K.curlA(eng.magA))) && eqv(sd.charge, lap(eng.dielectric)) && inflow(sd.current).every(zeroish))) runOk = false;
      if (sd.current.some(x => !Q.mayZero(x)) && sd.charge.some(x => !Q.mayZero(x))) live++;
    }
    return { runOk, live };
  });
  const { runOk, live } = run.value;
  ok(runOk && live === 30, `on 30 steps of the S9 · S11 · S29 preset the sources are the gate's, both laws hold to the width of the intervals, and current and charge are both certainly present (${live}/30 steps, certified at ${run.bits} bits)`);
}

section('the quick step');
{
  const still = PARAMS({ zpeSource: X.fromQ(Q.ONE), vortex: Q.mk(3n) }), driven = { ...still, flowDrive: X.fromQ(Q.mk(4n)), flowNu: X.fromQ(Q.mk(1n, 16n)) }, all = Array.from({ length: 29 }, (_, i) => i + 1);
  for (const [name, ids, mode, from, steps, p] of [['no sutra', [], 'SERIES', 256, 24, still], ['S9 S11 S29', [9, 11, 29], 'PARALLEL', 1024, 24, still], ['S9 S11 S29 with the flow driven', [9, 11, 29], 'PARALLEL', 1024, 24, driven], ['all 29 with the flow driven', all, 'SYMMETRIC_CONCURRENT', 2048, 14, driven]]) {
    const act = ids.map(id => ({ id, strength: Q.ONE }));
    const run = K.certify(() => {
      let a = K.initEngine(), b = K.initEngine(), ramp = [], shares = Array(16).fill(Q.HALF), same = 0;
      const formula = K.formulaOf(a.psi, act, mode, K.timeOf(0));
      for (let s = 0; s < steps; s++) {
        const rs = K.rampStep(ramp, act, 10), part = s < 10 ? Q.mk(1n, 10n) : Q.ZERO; ramp = rs.ramp;
        a = K.step(a, p, rs.active, mode, formula, part); b = K.advance(b, p, rs.active, mode, formula, part);
        const through = [K.carryThrough(shares, a.last), K.carryThrough(shares, b.last)]; shares = through[0];
        if (['psi', 'dielectric', 'magA', 'magChi', 'flow'].every(k => sameQ(a[k], b[k])) && ['tgcrKappa', 'mayaPhase', 'mayaErr'].every(k => ident(a[k], b[k])) && a.frame === b.frame && sameQ(...through)) same++;
      }
      return same;
    }, from);
    ok(run.value === steps, `${name}: the step the spare run takes leaves the same field, dielectric, magnetism, flow, Maya phase and shares as the full step, bit for bit, on ${steps} steps at ${run.bits} bits`, `${run.value} of ${steps}`);
  }
}

section('the seed');
{
  const put = L => Array.from({ length: 16 }, (_, v) => { const hw = [0, 1, 2, 3].filter(k => v >> k & 1).length, d = BigInt(1 + (hw - 2) ** 2);
    return L.reduce((t, x, k) => v >> k & 1 ? Q.add(t, x) : Q.sub(t, x), Q.mk(1n, d)); });
  const first = [3n, 4n, 5n, 6n].map(n => Q.mk(n));
  ok(sameQ(K.LAMBDA0, first) && sameQ(K.initState(), put(first)) && sameQ(K.initEngine().psi, put(first)), 'without a seed the field starts from lambda = 3, 4, 5, 6 forwarded, plus 1/(1 + (layer - 2)^2) at each corner');
  let started = 0, back = 0, energy = 0;
  for (let t = 0; t < 40; t++) {
    const L = [0, 1, 2, 3].map(() => t < 30 ? Q.mk(rnd(6) % 41n - 20n) : Q.mk(rnd(9) - 256n, rnd(5) + 1n)), e = K.initEngine(L);
    if (sameQ(e.psi, put(L))) started++;
    if (sameQ(K.inverseL(e.psi), L)) back++;
    if (ident(e.energyLedger, energyQ(put(L))) && e.frame === 0 && e.last === null) energy++;
  }
  ok(started === 40 && back === 40 && energy === 40, 'on 40 seeds, whole and fractional, the field is that of the seed, lambda is read back from it exactly, and the energy starts at the sum of its squares', `${started}, ${back}, ${energy} of 40`);
}

section('a sutra at work');
{
  const turn = (psi, terms, al) => {
    const out = psi.slice();
    for (const c of terms) { const t = Q.mul(al, c), t2 = Q.mul(t, t), n = Q.div(Q.ONE, Q.add(Q.ONE, t2)), cos = Q.mul(Q.sub(Q.ONE, t2), n), sin = Q.mul(Q.mk(2n), Q.mul(t, n));
      for (const group of K.BOOK.MATCHINGS) for (const [l, r] of group) { const u = out[l], v = out[r]; out[l] = Q.sub(Q.mul(cos, u), Q.mul(sin, v)); out[r] = Q.add(Q.mul(sin, u), Q.mul(cos, v)); } }
    return out;
  };
  const states = [K.initState(), Array.from({ length: 16 }, (_, v) => Q.mk(BigInt(((v + 3) * 104729) % 91 - 45), 7n)), Array.from({ length: 16 }, (_, v) => Q.mk(BigInt(v ? v * 5 - 38 : 361), 3n))];
  let good = 0, kept = 0, n = 0;
  const bad = [], refused = [];
  for (const psi of states) for (let id = 1; id <= 29; id++) for (const s of [Q.ONE, Q.mk(3n, 10n)]) {
    let w;
    try { w = K.certify(() => { const f = K.sutraWork(id, psi, s), al = Q.mul(Q.mk(BigInt(id), 435n), s), ops = K.BOOK.operandsOf(id, psi), terms = K.BOOK.terms(id, ops), after = turn(psi, terms, al), moved = energyQ(after.map((x, i) => Q.sub(x, psi[i])));
      return { same: JSON.stringify(K.serializeExact(f.operands)) === JSON.stringify(K.serializeExact(ops)) && sameQ(f.terms, terms) && ident(f.alpha, al) && ident(f.energy, energyQ(psi)) && near(f.moved, moved), kept: f.ok && f.failed.length === 0 && near(energyQ(after), energyQ(psi)) }; }).value; }
    catch (e) { if (e instanceof RangeError) { refused.push(id); continue; } throw e; }
    n++; if (w.same) good++; else bad.push('S' + id); if (w.kept) kept++;
  }
  ok(good === n && kept === n && n === 170 && refused.join() === '1,1,12,12', `what the panel shows of a sutra at work is what the method does: on ${n} cases its numbers, its terms, alpha = id/435 x strength, and how far they move the field, with the energy kept; and only S1 and S12 refuse, at a denominator above 999`, `${good} and ${kept} of ${n}: ${bad.join(' ')}; refused ${refused.join(' ')}`);
}

section('a step file calculated again');
{
  const p = PARAMS({ zpeSource: X.fromQ(Q.ONE), vortex: Q.mk(3n), flowDrive: X.fromQ(Q.mk(2n)), flowNu: X.fromQ(Q.mk(1n, 8n)) }), act = [3, 9, 27].map(id => ({ id, strength: Q.mk(3n, 10n) }));
  const run = K.certify(() => { const go = modelRun(act, 'SYMMETRIC_CONCURRENT'); let e = K.initEngine(); for (let s = 0; s < 4; s++) e = go(e, p); return e; }), eng = run.value;
  const text = JSON.stringify({ frame: eng.frame, last: K.serializeLast(eng.last), psi: K.serializeState(eng.psi), dielectric: eng.dielectric.map(K.serializeQ), tgcrKappa: K.serializeQ(eng.tgcrKappa),
    mayaPhase: K.serializeQ(eng.mayaPhase), mayaErr: K.serializeQ(eng.mayaErr), magA: eng.magA.map(K.serializeQ), magChi: eng.magChi.map(K.serializeQ), flow: eng.flow.map(K.serializeQ) });
  const was = K.workBits(), r = K.replayStep(JSON.parse(text));
  ok(r.differ.length === 0 && r.parts.length === 8 && eng.flow.every(x => !Q.mayZero(x)) && r.frame === 4 && r.bits === run.bits && r.sutras.join() === '3,9,27' && K.workBits() === was, `an exported step is calculated again from its file: all ${r.parts.length} parts come out the same, and the working precision is put back`, JSON.stringify(r));
  const nudge = o => { const e = 'lo' in o ? o.lo : o; e.n = String(BigInt(e.n) + 1n); }, list = x => Array.isArray(x) ? x : x.psi || x.values;
  const marks = { 'a corner of the field it ends with': f => nudge(list(f.psi)[7]), 'its dielectric': f => nudge(f.dielectric[2]), 'its stiffness': f => nudge(f.tgcrKappa), 'its Maya phase': f => nudge(f.mayaPhase), 'its potential A': f => nudge(f.magA[11]),
    'its potential chi': f => nudge(f.magChi[5]), 'its flow': f => nudge(f.flow[3]), 'the flow it starts from': f => nudge(f.last.flowIn[8]), 'the drive of the flow': f => nudge(f.last.params.flowDrive.a), 'its viscosity': f => nudge(f.last.params.flowNu.a), 'a corner of the field it starts from': f => nudge(list(f.last.input)[3]), 'the magnetism it starts from': f => nudge(f.last.magAIn[20]), 'the field the formula was worked out from': f => nudge(list(f.last.formula.input)[0]),
    'the strength of a sutra': f => nudge(f.last.formula.activeSutras[1].strength), 'the vortex': f => nudge(f.last.params.vortex), 'the share of the formula': f => nudge(f.last.formulaPart) };
  const missed = Object.entries(marks).filter(([, act]) => { const f = JSON.parse(text); act(f); try { return K.replayStep(f).differ.length === 0; } catch (e) { return !(e instanceof RangeError); } }).map(([name]) => name);
  ok(missed.length === 0 && K.workBits() === was, `changed by the smallest amount in any of ${Object.keys(marks).length} places, the file is caught: ${Object.keys(marks).join(', ')}`, missed.join(', '));
  const other = JSON.parse(text); other.last.exactBits = 2048;
  ok(throwsRange(() => K.replayStep(other)), 'a file written at another limit of exact size is refused');
}

section('the Navier-Stokes flow');
{
  const F = (n, d = 1n) => { let a = n < 0n ? -n : n, b = d; while (b) [a, b] = [b, a % b]; return a ? { n: n / a, d: d / a } : { n: 0n, d: 1n }; };
  const add = (x, y) => F(x.n * y.d + y.n * x.d, x.d * y.d), sub = (x, y) => F(x.n * y.d - y.n * x.d, x.d * y.d), mul = (x, y) => F(x.n * y.n, x.d * y.d), sum = xs => xs.reduce(add, F(0n)), eq = (x, y) => x.n === y.n && x.d === y.d;
  const AX = [0, 1, 2, 3], half = F(1n, 2n), wasExact = K.exactBits(), was = K.workBits(), edgeOf = new Map(K.MAG_EDGES.map(([v, a], e) => [v * 4 + a, e])), at = (u, v, a) => u[edgeOf.get((v & ~(1 << a)) * 4 + a)];
  const curl = (u, v, a, b) => { const o = v & ~(1 << a) & ~(1 << b); return sub(sub(at(u, o | 1 << a, b), at(u, o, b)), sub(at(u, o | 1 << b, a), at(u, o, a))); };
  const spread = (u, v) => sum(AX.map(a => v >> a & 1 ? at(u, v, a) : mul(F(-1n), at(u, v, a)))), total = xs => sum(xs.map(x => mul(x, x)));
  const cases = [[4n, 1n, 3n, 7, 19], [2n, 16n, -5n, 5, 23], [1n, 64n, 1n, 11, 29]], bad = [], sizes = [];
  let edges = 0, corners = 0;
  K.setExactBits(null);
  try {
    for (const [drive, nu64, vortex, a1, m1] of cases) {
      const p = PARAMS({ vortex: Q.mk(vortex), flowDrive: X.fromQ(Q.mk(drive)), flowNu: X.fromQ(Q.mk(nu64, 64n)) }), psi = Array.from({ length: 16 }, (_, v) => Q.mk(BigInt((v * v * a1) % m1 - 8), BigInt(v % 3 + 1)));
      const start = Array.from({ length: 17 }, (_, i) => Q.mk(BigInt((i * i * a1) % m1 - 9), BigInt(8 * (i % 4 + 2)))), S = K.flowStep(start, psi, p), R = K.flowReport(S), after = K.flowCarry(psi, K.flowCarrier(S.uMid, p));
      const u = S.u, w = R.uStar, z = S.uNext, dt = F(1n, 64n), nu = F(nu64, 64n), mid = u.map((x, e) => mul(half, add(x, w[e]))), carry = u.map((x, e) => mul(half, add(x, z[e]))), miss = what => { if (!bad.includes(what)) bad.push(what); };
      if (![...w, ...z, ...after, ...R.head].every(Q.isExact)) miss('a number is no longer exact');
      for (let v = 0; v < 16; v++) { corners++; for (const [name, f] of [['at the start', u], ['pushed', w], ['at the end', z]]) if (spread(f, v).n !== 0n) miss(`the flow ${name} has a source at a corner`); }
      K.MAG_EDGES.forEach(([v, a, h], e) => {
        edges++;
        const turning = sum(AX.filter(b => b !== a).map(b => mul(curl(u, v, a, b), mul(half, add(at(mid, v, b), at(mid, h, b)))))), force = mul(mul(F(drive * vortex, 256n), psi[v]), psi[h]);
        if (!eq(sub(w[e], u[e]), mul(dt, sub(add(turning, force), sub(R.head[h], R.head[v]))))) miss('momentum');
        const bend = sum([mul(F(2n), z[e]), ...AX.filter(b => b !== a).map(b => sub(z[e], at(z, v ^ 1 << b, a)))]);
        if (!eq(sub(z[e], w[e]), mul(mul(F(-1n), mul(nu, dt)), bend))) miss('viscosity');
      });
      for (let v = 0; v < 16; v++) {
        const in4 = sum(AX.map(a => { const x = mul(mul(half, at(carry, v, a)), mul(half, add(psi[v ^ 1 << a], after[v ^ 1 << a]))); return v >> a & 1 ? x : mul(F(-1n), x); }));
        if (!eq(sub(after[v], psi[v]), mul(dt, in4))) miss('the field carried by the flow');
      }
      const work = mul(dt, sum(K.MAG_EDGES.map(([v, , h], e) => mul(mul(mul(F(drive * vortex, 256n), psi[v]), psi[h]), mid[e]))));
      if (!eq(mul(half, sub(total(w), total(u))), work) || !eq(R.work, work)) miss('the work of the force');
      if (!eq(R.lost, mul(half, sub(total(w), total(z)))) || R.lost.n <= 0n) miss('the loss to viscosity');
      if (!eq(total(after), total(psi)) || !eq(sum(after), sum(psi))) miss('the energy or the sum of the carried field');
      const { cells, ring, tube, given } = R.stream;
      if (!given || !K.TORUS_EDGES.every((t, e) => { const [r, s] = t.dir > 0 ? t.from : t.to, here = cells[r][s], x = t.theta ? add(ring, sub(here, cells[r][(s + 3) % 4])) : add(tube, sub(cells[(r + 3) % 4][s], here)); return eq(x, t.dir > 0 ? z[e] : mul(F(-1n), z[e])); })) miss('the streams drawn');
      sizes.push(String(after[3].d).length);
    }
  } finally { K.setExactBits(wasExact); K.setWorkBits(was); }
  ok(bad.length === 0 && edges === 96 && corners === 48, `worked out here from the cube's own bits in fractions without any limit (up to ${Math.max(...sizes)} digits): on ${edges} edges the momentum equation with its pressure and the viscosity, on ${corners} corners no source, the field carried, its energy and sum kept, the work, the loss and the drawn streams, all exactly`, bad.join(', '));
  const rest = PARAMS({ vortex: Q.mk(3n) }), run = K.certify(() => { let e = K.initEngine(); const f = K.formulaOf(e.psi, [], 'SERIES', K.timeOf(0)); let same = 0; for (let s = 0; s < 6; s++) { e = K.step(e, rest, [], 'SERIES', f, Q.ZERO); if (sameQ(e.last.afterN, e.last.afterT) && e.flow.every(x => Q.isExact(x) && x.n === 0n)) same++; } return same; }).value;
  ok(run === 6, 'not driven, a flow at rest stays at rest and leaves the field as it is, bit for bit, on 6 steps', String(run));
  const spin = PARAMS({ vortex: Q.mk(3n), flowDrive: X.fromQ(Q.mk(4n)), flowNu: X.fromQ(Q.mk(1n, 4n)) }), told = K.certify(() => {
    let e = K.initEngine(), names = new Set(), held = 0, falls = 0;
    const f = K.formulaOf(e.psi, [], 'SERIES', K.timeOf(0)), size = x => x.reduce((s, y) => Q.add(s, Q.mul(y, y)), Q.ZERO);
    for (let s = 0; s < 24; s++) {
      const before = size(K.flowOfModes(e.flow));
      e = K.step(e, s < 12 ? spin : { ...spin, flowDrive: X.ZERO }, [], 'SERIES', f, Q.ZERO);
      const c = K.flowClaims(e.last); if (c.ok) held++; c.results.forEach(r => names.add(r.name));
      if (s >= 12 && Q.cmp(size(K.flowOfModes(e.flow)), before) < 0) falls++;
    }
    return { held, falls, names: [...names] };
  }).value;
  ok(told.held === 24 && told.names.length === 10 && told.falls === 12, `driven for 12 steps and left alone for 12, every one of its ${told.names.length} statements holds at each step, and left alone it loses energy at each step`, JSON.stringify(told));
  ok(throwsRange(() => K.flowStep(Array(17).fill(Q.ZERO), K.initState(), { ...spin, flowNu: X.ZERO })) && throwsRange(() => K.flowStep(Array(17).fill(Q.ZERO), K.initState(), { ...spin, flowNu: X.fromQ(Q.mk(-1n)) })), 'a flow without viscosity, or with a negative one, is refused');
}

section('the run in the page keeps its pace');
{
  const shim = "const { parentPort } = require('node:worker_threads'); const self = { postMessage: m => parentPort.postMessage(m), set onmessage(f) { parentPort.on('message', data => f({ data })); } };\n";
  const engine = HTML.slice(HTML.indexOf('const KERNEL_FACTORY = () => {'), HTML.indexOf('const KERNEL = KERNEL_FACTORY();')) + 'const KERNEL = KERNEL_FACTORY();\n';
  const roles = new Function(HTML.slice(HTML.indexOf('const RUN_CODE = `'), HTML.indexOf('const AUDIT_WORKER_HANDLER = `')) + 'return [KERNEL_WORKER_HANDLER, SPARE_WORKER_HANDLER];')();
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const threads = async (work, code = engine) => {
    const both = roles.map(role => new Worker(shim + code + role, { eval: true })), link = new MessageChannel(), waiting = [], got = [];
    both[0].postMessage({ type: 'link', port: link.port1 }, [link.port1]); both[1].postMessage({ type: 'link', port: link.port2 }, [link.port2]);
    const broken = new Promise((_, refuse) => { for (const w of both) w.on('error', refuse); });
    both[0].on('message', m => { if (waiting.length) waiting.shift()(m); else got.push(m); });
    const hear = () => got.length ? Promise.resolve(got.shift()) : new Promise(give => waiting.push(give));
    try { return await Promise.race([work({ send: m => both[0].postMessage(m), hear }), broken]); }
    finally { await Promise.all(both.map(w => w.terminate())); }
  };
  const all = Array.from({ length: 29 }, (_, i) => i + 1), of = ids => ids.map(id => ({ id, strength: Q.ONE, args: [Q.ONE] })), still = PARAMS({ zpeSource: X.fromQ(Q.ONE), vortex: Q.mk(3n) }), driven = { ...still, flowDrive: X.fromQ(Q.mk(4n)), flowNu: X.fromQ(Q.mk(1n, 16n)) };
  const start = (p, ids, mode, version = 1) => ({ type: 'config', version, epoch: 7, active: of(ids), composition: mode, glide: 10, params: p, reset: true, seed: K.LAMBDA0 });
  {
    const told = [], states = [];
    await threads(async ({ send, hear }) => {
      send(start(driven, all, 'PARALLEL')); states.push(await hear());
      while (states.length < 320 && !told.length) { send({ type: 'next' }); let m; while ((m = await hear()).type === 'again') told.push(m); states.push(m); }
    });
    const last = states[states.length - 1], n = states.length - 1, e = K.certify(() => { const go = modelRun(of(all), 'PARALLEL'); let e = K.initEngine(); for (let s = 0; s < n; s++) e = go(e, driven); return e; }, last.bits).value;
    ok(told.length > 0 && told.every((m, i) => m.epoch === 7 && m.bits === last.bits && m.of === n - 1 && m.at <= m.of && (!i || m.at >= told[i - 1].at)) && last.type === 'state' && last.state.frame === n && last.bits > states[n - 1].bits && last.state.psi.every((x, i) => near(x, e.psi[i])),
       `asked for steps faster than the spare run can follow, the run waits for it when its numbers run out, says how far it is (${told.map(m => m.at).join(', ')} of ${told[0] && told[0].of} at ${last.bits} bits), and goes on with the right field`, JSON.stringify(told));
  }
  {
    const tight = engine.replace('const MAX_WORK_BITS = 1 << 16;', 'const MAX_WORK_BITS = 1 << 11;'), seen = [];
    await threads(async ({ send, hear }) => {
      send(start(driven, all, 'PARALLEL')); await hear();
      let m;
      for (let s = 0; s < 400; s++) { send({ type: 'next' }); while ((m = await hear()).type === 'again'); if (m.type === 'halted') break; }
      seen.push(m); send(start(driven, [], 'SERIES', 2)); seen.push(await hear()); send({ type: 'next' }); seen.push(await hear());
    }, tight);
    ok(tight !== engine && seen[0].type === 'halted' && seen[0].frame > 150 && seen[0].reason.message === 'a decision is still not decided at 2048 bits, the most this kernel carries; the run is refused rather than guessed' && seen[1].type === 'state' && seen[1].state.frame === 0 && seen[2].type === 'state' && seen[2].state.frame === 1,
       `with the most it may carry set to 2048 bits, the run is refused at step ${seen[0].frame + 1} rather than guessed, and starts again from the seed when asked`, JSON.stringify(seen.map(m => [m.type, m.reason])));
  }
  const plans = [['no sutra on', 100, [[0, [], 'SERIES']]], ['all 29 in PARALLEL, past the step where it goes on at twice the bits', 180, [[0, all, 'PARALLEL']]], ['sutras switched on, over and off', 70, [[0, [9, 11, 29], 'PARALLEL'], [7, [3], 'SERIES'], [16, all, 'SYMMETRIC_CONCURRENT'], [40, [], 'SERIES']]],
    ['the flow driven through all 29', 130, [[0, all, 'PARALLEL']], driven]];
  for (const [name, steps, plan, p = still] of plans) {
    const slow = [], states = [];
    let halted = '';
    await threads(async ({ send, hear }) => {
      let version = 0;
      for (let s = 0; s < steps && !halted; s++) {
        for (const [at, ids, mode] of plan) if (at === s) { send({ ...start(p, ids, mode, ++version), reset: s === 0 }); if (s === 0) await hear(); }
        const t0 = performance.now(); send({ type: 'next' });
        let m; while ((m = await hear()).type === 'again');
        slow.push(performance.now() - t0);
        if (m.type !== 'state') { halted = JSON.stringify(m.reason); break; }
        states.push(m); await wait(120 - (performance.now() - t0));
      }
    });
    const direct = K.certify(() => {
      let run = { e: K.initEngine(), ramp: [], f: null, k: 0, act: [], mode: 'SERIES', carried: Array(16).fill(Q.ZERO), ck: Q.ZERO, leaving: Array(16).fill(Q.ZERO), lk: Q.ZERO }, same = 0;
      for (let s = 0; s < states.length; s++) {
        for (const [at, ids, mode] of plan) if (at === s) { const base = run.e.psi.map((x, i) => Q.sub(Q.sub(x, run.carried[i]), run.leaving[i]));
          run = { ...run, act: of(ids), mode, f: K.formulaOf(base, of(ids), mode, K.timeOf(run.e.frame)), k: 0, leaving: run.leaving.map((x, i) => Q.add(x, run.carried[i])), lk: Q.add(run.lk, run.ck), carried: Array(16).fill(Q.ZERO), ck: Q.ZERO }; }
        const n = 10, on = run.k < n, rs = K.rampStep(run.ramp, run.act, n), part = on ? Q.mk(1n, 10n) : Q.ZERO, out = on ? Q.mk(10n, BigInt(n - run.k)) : Q.ZERO;
        const e = K.advance(run.e, p, rs.active, run.mode, K.formulaTaking(run.f, run.leaving.map(x => Q.mul(x, out)), Q.mul(run.lk, out)), part), left = Q.mk(BigInt(n - run.k - 1), BigInt(on ? n - run.k : 1));
        const carried = on ? run.carried.map((x, i) => Q.add(x, Q.mul(run.f.delta[i], part))) : run.carried, leaving = !on ? run.leaving : run.k === n - 1 ? Array(16).fill(Q.ZERO) : run.leaving.map(x => Q.mul(x, left));
        run = { ...run, e, ramp: rs.ramp, k: on ? run.k + 1 : run.k, carried: K.carryThrough(carried, e.last), leaving: K.carryThrough(leaving, e.last), ck: on ? Q.add(run.ck, Q.mul(run.f.kappaFeed, part)) : run.ck, lk: !on ? run.lk : run.k === n - 1 ? Q.ZERO : Q.mul(run.lk, left) };
        const m = states[s].state;
        if (m.frame === e.frame && m.psi.every((x, i) => near(x, e.psi[i])) && m.dielectric.every((x, i) => near(x, e.dielectric[i]))) same++;
      }
      return same;
    }, 4096);
    const worst = Math.max(...slow), sorted = slow.slice().sort((a, b) => a - b), bits = states.length ? states[states.length - 1].bits : 0;
    ok(!halted && states.length === steps && direct.value === steps, `${name}: ${steps} steps of the page's own two threads are the run worked out here from the seed at ${direct.bits} bits, each number to within 2^-${TIGHT} of its size`, halted || `${direct.value} of ${steps}`);
    ok(worst < 1000 && (steps < 120 || bits > states[0].bits), `${name}: asked for eight steps a second, it gives each in good time (median ${sorted[sorted.length >> 1].toFixed(0)} ms, longest ${worst.toFixed(0)} ms, the last worked at ${bits} bits)`, `${states[0] && states[0].bits} to ${bits} bits`);
  }
}

console.log(`\n${pass} passed, ${failures.length} failed`);
if (failures.length) { for (const f of failures) console.log('  ' + f); process.exit(1); }
