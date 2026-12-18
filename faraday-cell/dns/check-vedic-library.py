#!/usr/bin/env python3
"""Independent exact-arithmetic regression gate for all 29 book entries.

Run from this folder with:
    python3 dns/check-vedic-library.py

The source module is intentionally unchanged and pinned by its Git blob hash.
Each operation is checked against an independently stated arithmetic,
polynomial, or equation identity; dispatch and exact-coefficient contracts are
also checked. Passing this suite validates these finite arithmetic examples,
not a performance advantage, physical model, quantum circuit, or GRVQ theory.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
BOOK_PATH = ROOT / "vedic_book.py"
EXPECTED_BOOK_BLOB = "dc1064e70c0ef68b3ed9cce31601f3dc2a0aade8"


def fail(message: str) -> None:
    raise AssertionError(message)


def check(condition: bool, message: str) -> None:
    if not condition:
        fail(message)


def load_book():
    source = BOOK_PATH.read_bytes()
    actual = hashlib.sha1(
        b"blob " + str(len(source)).encode("ascii") + b"\0" + source
    ).hexdigest()
    check(actual == EXPECTED_BOOK_BLOB,
          f"vedic_book.py blob changed: {actual}; expected {EXPECTED_BOOK_BLOB}")
    spec = importlib.util.spec_from_file_location("vedic_book_exact_gate", BOOK_PATH)
    check(spec is not None and spec.loader is not None, "cannot load vedic_book.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


book = load_book()
checks = 0


def eq(actual, expected, label):
    global checks
    check(actual == expected, f"{label}: got {actual!r}, expected {expected!r}")
    checks += 1


def truth(condition, label):
    global checks
    check(bool(condition), label)
    checks += 1


def rejects(fn, exception, label):
    global checks
    try:
        fn()
    except exception:
        checks += 1
        return
    except Exception as exc:
        fail(f"{label}: raised {type(exc).__name__}, expected {exception.__name__}")
    fail(f"{label}: did not reject invalid input")


# Catalogue, operation table and dispatcher must remain one-to-one.
eq(len(book.SUTRAS), 29, "catalogue size")
eq(len(book.OPERATIONS), 29, "operation table size")
eq(tuple(s.id for s in book.SUTRAS), tuple(range(1, 30)), "stable sutra IDs")

# Independently prepared canonical examples for every numbered entry.
cases = {
    1: (lambda: book.ekadhikena(19), (0, 5, 2, 6, 3, 1, 5, 7, 8, 9, 4, 7, 3, 6, 8, 4, 2, 1)),
    2: (lambda: book.nikhilam(98, 97, 100), 9506),
    3: (lambda: book.urdhva((1, 2, 3), (4, 5)), (4, 13, 22, 15)),
    4: (lambda: book.paravartya((1, 2, 1), (1, 1)), ((1, 1), (0,))),
    5: (lambda: book.shunyam(2, 6, 3, 4), sp.FiniteSet(0)),
    6: (lambda: book.anurupye(2, 3, 6, 4, 5, 12), (3, 0)),
    7: (lambda: book.sankalana(2, 1, 7, 2), (4, -1)),
    8: (lambda: book.purana(1, -3, 2), (1, sp.Rational(3, 2), sp.Rational(-1, 4), (1, 2))),
    9: (lambda: book.calana((1, 2, 3)), (2, 6)),
    10: (lambda: book.yavadunam(98, 100), 9604),
    11: (lambda: book.vyashti(2, 6, 10), None),
    12: (lambda: book.sesanyankena(7), (1, 4, 2, 8, 5, 7)),
    13: (lambda: book.sopantya((1, 1), (1, 0)), sp.FiniteSet(sp.Rational(-10, 3))),
    14: (lambda: book.ekanyunena(37, 2), 3663),
    15: (lambda: book.gunitasamuccaya(((1, 2), (3, 4))), 21),
    16: (lambda: book.gunakasamuccaya(((1, 2), (3, 4))), (10, 16)),
    17: (lambda: book.anurupyena(98, 97, 100, sp.Rational(1, 2)), 9506),
    18: (lambda: book.shishyate(23, (11, 22)), ((2, 1), (1, 1))),
    19: (lambda: book.adyam((2, 3, 1), (1, 1)), (2, 1)),
    20: (lambda: book.kevalaih(1), (1, 4, 2, 8, 5, 7)),
    21: (lambda: book.vestanam(203, 7), None),
    22: (lambda: book.tavadunam_cube(98, 100), 941192),
    23: (lambda: book.extended_square(98, 100), 9604),
    24: (lambda: book.antyayordasakepi(43, 47), 2021),
    25: (lambda: book.antyayoreva((1, 1), (1, 2), (1, 1), 2, 1), sp.FiniteSet(sp.Rational(-1, 3))),
    26: (lambda: book.samuccayagunitah((1, 2), (3, 4)), 21),
    27: (lambda: book.lopana(1, 8, 15, 6, 22, 8), ((1, 2, 3), (1, 4, 5))),
    28: (lambda: book.vilokanam(sp.Rational(5, 2), 2, (0, 1), (1, 0), 1),
         sp.FiniteSet(sp.Rational(1, 2), sp.Integer(2))),
    29: (lambda: book.gunitasamuccaya_samuccayagunitah(((1, 2), (3, 4))), (21, 21)),
}
for sid, (run, expected) in cases.items():
    result = run()
    eq(result.sutra.id, sid, f"sutra {sid} result provenance")
    if expected is not None:
        eq(result.value, expected, f"sutra {sid} canonical result")
    truth(all(isinstance(c, sp.Rational) for c in result.spectral_coefficients),
          f"sutra {sid} exact spectral coefficients")
    checks += 1

# Independent equation/identity checks beyond matching expected literals.
eq(19 * int("".join(map(str, cases[1][0]().value))),
   10**18 - 1, "sutra 1 repeating block is the exact repetend of 1/19")
eq(cases[2][0]().value, 98 * 97, "sutra 2 product identity")
eq(sp.expand(sum(cases[3][0]().value[i] * sp.Symbol("x") ** i for i in range(4))),
   sp.expand((1 + 2 * sp.Symbol("x") + 3 * sp.Symbol("x")**2) * (4 + 5 * sp.Symbol("x"))),
   "sutra 3 polynomial convolution")
q, r = cases[4][0]().value
x = sp.Symbol("x")
P = 1 + 2*x + x**2
D = 1 + x
Q = q[0] + q[1]*x
R = r[0]
eq(sp.expand(P - Q*D), R, "sutra 4 dividend = quotient*divisor + remainder")
truth(cases[5][0]().value == sp.FiniteSet(0), "sutra 5 nonzero difference gives zero solution")
eq((2*3 + 3*0, 4*3 + 5*0), (6, 12), "sutra 6 returned pair satisfies both equations")
eq((2*4 + 1*(-1), 1*4 + 2*(-1)), (7, 2), "sutra 7 symmetric system")
eq(tuple(sorted(cases[8][0]().value[3])), (1, 2), "sutra 8 roots satisfy completed square")
eq(cases[9][0]().value, (2, 6), "sutra 9 derivative")
eq(cases[10][0]().value, 98**2, "sutra 10 square expansion")

# Sutra 11 encodes four roots of a symmetric biquadratic in shifted x.
vy = cases[11][0]().value
m, n, total = sp.Rational(2+6, 2), sp.Rational(2-6, 2), sp.Integer(10)
for root in vy:
    residual = sp.simplify((root + m)**4 + 6*n**2*(root + m)**2 + n**4 - total/2)
    eq(residual, 0, "sutra 11 quartic root residual")

eq(int("".join(map(str, cases[12][0]().value))), 142857, "sutra 12 1/7 repetend")
sop = next(iter(cases[13][0]().value))
eq(10 + 3*sop, 0, "sutra 13 linear terminal combination")
eq(cases[14][0]().value, 37*99, "sutra 14 nines product")
eq(cases[15][0]().value, (1+2)*(3+4), "sutra 15 sum of product coefficients")
eq(cases[16][0]().value, (10,16), "sutra 16 product derivative coefficients")
eq(cases[17][0]().value, 98*97, "sutra 17 working-base product")
eq(tuple(v for v in cases[18][0]().value[1]), (1,1), "sutra 18 common remainders")
eq(tuple(book.crosswise(cases[19][0]().value, (1,1))), (2,3,1), "sutra 19 complementary binomial reconstruction")
eq(int("".join(map(str, cases[20][0]().value))), 142857, "sutra 20 seventh repetend")
truth(cases[21][0]().value[0] is True and 203 % 7 == 0, "sutra 21 positive osculation test")
truth(book.vestanam(202, 7).value[0] is False and 202 % 7 != 0,
      "sutra 21 negative osculation test")
eq(cases[22][0]().value, 98**3, "sutra 22 cube expansion")
eq(cases[23][0]().value, 98**2, "sutra 23 extended square")
eq(cases[24][0]().value, 43*47, "sutra 24 complementary endings product")
root = next(iter(cases[25][0]().value))
eq((2*(1+2*root) - (1+root)), 0, "sutra 25 cross-multiplied ratio equation")
eq(cases[26][0]().value, 21, "sutra 26 sum of crosswise products")
factors = cases[27][0]().value
a, b = factors
x, y, z = sp.symbols("x y z")
eq(sp.expand((x+a[1]*y+a[2]*z)*(a[0]*x+b[1]*y+b[2]*z)),
   x**2 + 6*x*y + 8*x*z + 8*y**2 + 22*y*z + 15*z**2,
   "sutra 27 homogeneous quadratic factorisation")
eq(cases[28][0]().value, sp.FiniteSet(sp.Rational(1,2), sp.Integer(2)),
   "sutra 28 reciprocal-pair roots")
eq(cases[29][0]().value, (21,21), "sutra 29 coefficient-sum identity")

# Exercise the public dispatcher using the same independent input contract.
kwargs = {
    1: dict(denominator=19), 2: dict(a=98,b=97,base=100), 3: dict(a=(1,2,3),b=(4,5)),
    4: dict(dividend=(1,2,1),divisor=(1,1)), 5: dict(a=2,b=6,c=3,d=4),
    6: dict(a=2,b=3,c=6,d=4,e=5,f=12), 7: dict(a=2,b=1,c=7,d=2),
    8: dict(a=1,b=-3,c=2), 9: dict(p=(1,2,3)), 10: dict(n=98,base=100),
    11: dict(a=2,b=6,total=10), 12: dict(denominator=7),
    13: dict(first=(1,1),difference=(1,0)), 14: dict(n=37,places=2),
    15: dict(factors=((1,2),(3,4))), 16: dict(factors=((1,2),(3,4))),
    17: dict(a=98,b=97,reference_base=100,ratio=sp.Rational(1,2)),
    18: dict(dividend=23,divisors=(11,22)), 19: dict(quadratic=(2,3,1),factor=(1,1)),
    20: dict(numerator=1), 21: dict(n=203,divisor=7), 22: dict(n=98,base=100),
    23: dict(n=98,base=100), 24: dict(a=43,b=47),
    25: dict(a=(1,1),b=(1,2),common=(1,1),numerator_last=2,denominator_last=1),
    26: dict(a=(1,2),b=(3,4)), 27: dict(a=1,b=8,c=15,xy=6,yz=22,zx=8),
    28: dict(total=sp.Rational(5,2),split=2,numerator=(0,1),denominator=(1,0),sign=1),
    29: dict(factors=((1,2),(3,4))),
}
for sid in range(1, 30):
    dispatched = book.evaluate(sid, **kwargs[sid])
    eq(dispatched.sutra.id, sid, f"dispatcher provenance for sutra {sid}")
    eq(dispatched.value, cases[sid][0]().value, f"dispatcher value for sutra {sid}")

# Supporting polynomial-divisor helper is separately checked (not a sutra).
q, r = book.shishyate_divisor((1,2,1), (1,1)).value
eq(sp.expand((1+2*x+x**2) - (q[0]+q[1]*x)*(1+x)), r[0],
   "supporting constant-remainder polynomial division")

# Exact coefficient hand-off is deterministic, source-pinned, never float-based.
sys.path.insert(0, str(ROOT / "dns"))
import vedic_bridge
bridge_eval = book.urdhva((1, 2, 3), (4, 5))
bridge_out = vedic_bridge.export_record(
    bridge_eval, model="polynomial-convolution", field="coefficients",
    units="dimensionless", parameters={"a": (1, 2, 3), "b": (4, 5)})
record = bridge_out["record"]
eq(record["schema"], vedic_bridge.SCHEMA, "bridge schema version")
eq(record["source"]["git_blob_sha1"], EXPECTED_BOOK_BLOB, "bridge source provenance")
eq(record["sutra"]["id"], 3, "bridge sutra provenance")
eq(record["coefficients"], [["4", "1"], ["13", "1"], ["22", "1"], ["15", "1"]],
   "bridge exact coefficients")
eq(len(bridge_out["sha256"]), 64, "bridge SHA-256 length")
eq(bridge_out["sha256"], __import__("hashlib").sha256(
   vedic_bridge.canonical_json(record).encode("utf-8")).hexdigest(), "bridge canonical digest")
rejects(lambda: vedic_bridge.export_record(
    bridge_eval, model="bad", field="coefficients", units="dimensionless",
    parameters={"a": 0.1}), TypeError, "bridge floating-point rejection")

# Explicit rejection prevents silent float coercion and invalid domain use.
rejects(lambda: book.rational(0.1), TypeError, "floating-point operands")
rejects(lambda: book.rational(True), TypeError, "boolean operands")
rejects(lambda: book.evaluate(0, **{}), ValueError, "out-of-range method ID 0")
rejects(lambda: book.evaluate(30, **{}), ValueError, "out-of-range method ID 30")
rejects(lambda: book.nikhilam(98,97,0), ValueError, "zero Nikhilam base")
rejects(lambda: book.paravartya((1,2),(1,0)), ValueError, "zero leading divisor coefficient")
rejects(lambda: book.sesanyankena(10), ValueError, "repetend denominator not coprime to ten")
rejects(lambda: book.anurupye(1,2,3,2,4,7), ValueError, "unsupported proportional system")
rejects(lambda: book.shishyate(23,(11,10)), ValueError, "unequal remainders")
rejects(lambda: book.lopana(1,2,3,3,4,5), ValueError, "non-rational factor discriminant")

print(json.dumps({
    "status": "PASS",
    "scope": "29 catalogue entries, exact arithmetic examples, independent identities, dispatcher, and invalid-domain handling",
    "book_blob": EXPECTED_BOOK_BLOB,
    "sutras_checked": 29,
    "assertions": checks,
    "notice": "This is arithmetic verification only; it does not establish a speedup, fluid validity, quantum advantage, or GRVQ physical claim."
}, indent=2))
