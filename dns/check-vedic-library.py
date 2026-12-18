#!/usr/bin/env python3
"""Independent exact-arithmetic regression gate for the 29 book catalogue entries."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
BOOK_PATH = ROOT / "vedic_book.py"
EXPECTED_BOOK_BLOB = "6988cad41bb0d27f92e5a4ddcf50bdd6ab227cd9"

def require(condition, label):
    if not condition:
        raise AssertionError(label)

def rejects(function, exception, label):
    try:
        function()
    except exception:
        return
    except Exception as error:
        raise AssertionError(f"{label}: raised {type(error).__name__}, expected {exception.__name__}") from error
    raise AssertionError(f"{label}: invalid input was accepted")

source = BOOK_PATH.read_bytes()
actual_blob = hashlib.sha1(
    b"blob " + str(len(source)).encode("ascii") + b"\0" + source
).hexdigest()
require(actual_blob == EXPECTED_BOOK_BLOB,
        f"vedic_book.py changed: {actual_blob}; expected {EXPECTED_BOOK_BLOB}")
spec = importlib.util.spec_from_file_location("vedic_book_29_gate", BOOK_PATH)
require(spec is not None and spec.loader is not None, "cannot load pinned vedic_book.py")
book = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = book
old_bytecode = sys.dont_write_bytecode
try:
    sys.dont_write_bytecode = True
    spec.loader.exec_module(book)
finally:
    sys.dont_write_bytecode = old_bytecode

checks = 0
def eq(actual, expected, label):
    global checks
    require(actual == expected, f"{label}: {actual!r} != {expected!r}")
    checks += 1
def yes(value, label):
    global checks
    require(bool(value), label)
    checks += 1

eq(len(book.SUTRAS), 29, "29-entry sutra catalogue")
eq(len(book.OPERATIONS), 29, "29-entry operation dispatch")
eq(tuple(s.id for s in book.SUTRAS), tuple(range(1,30)), "stable method IDs")

# One independently specified, exact example per catalogue entry.
cases = {
 1:(lambda:book.ekadhikena(19),(0,5,2,6,3,1,5,7,8,9,4,7,3,6,8,4,2,1)),
 2:(lambda:book.nikhilam(98,97,100),9506),
 3:(lambda:book.urdhva((1,2,3),(4,5)),(4,13,22,15)),
 4:(lambda:book.paravartya((1,2,1),(1,1)),((1,1),(0,))),
 5:(lambda:book.shunyam(2,6,3,4),sp.FiniteSet(0)),
 6:(lambda:book.anurupye(2,3,6,4,5,12),(3,0)),
 7:(lambda:book.sankalana(2,1,7,2),(4,-1)),
 8:(lambda:book.purana(1,-3,2),(1,sp.Rational(3,2),sp.Rational(-1,4),(1,2))),
 9:(lambda:book.calana((1,2,3)),(2,6)),
 10:(lambda:book.yavadunam(98,100),9604),
 11:(lambda:book.vyashti(2,6,10),None),
 12:(lambda:book.sesanyankena(7),(1,4,2,8,5,7)),
 13:(lambda:book.sopantya((1,1),(1,0)),sp.FiniteSet(sp.Rational(-10,3))),
 14:(lambda:book.ekanyunena(37,2),3663),
 15:(lambda:book.gunitasamuccaya(((1,2),(3,4))),21),
 16:(lambda:book.gunakasamuccaya(((1,2),(3,4))),(10,16)),
 17:(lambda:book.anurupyena(98,97,100,sp.Rational(1,2)),9506),
 18:(lambda:book.shishyate(23,(11,22)),((2,1),(1,1))),
 19:(lambda:book.adyam((2,3,1),(1,1)),(2,1)),
 20:(lambda:book.kevalaih(1),(1,4,2,8,5,7)),
 21:(lambda:book.vestanam(203,7),None),
 22:(lambda:book.tavadunam_cube(98,100),941192),
 23:(lambda:book.extended_square(98,100),9604),
 24:(lambda:book.antyayordasakepi(43,47),2021),
 25:(lambda:book.antyayoreva((1,1),(1,2),(1,1),2,1),sp.FiniteSet(sp.Rational(-1,3))),
 26:(lambda:book.samuccayagunitah((1,2),(3,4)),21),
 27:(lambda:book.lopana(1,8,15,6,22,8),((1,2,3),(1,4,5))),
 28:(lambda:book.vilokanam(sp.Rational(5,2),2,(0,1),(1,0),1),
     sp.FiniteSet(sp.Rational(1,2),sp.Integer(2))),
 29:(lambda:book.gunitasamuccaya_samuccayagunitah(((1,2),(3,4))),(21,21)),
}
for sid,(run,expected) in cases.items():
    result=run()
    eq(result.sutra.id,sid,f"method {sid}: provenance")
    if expected is not None:
        eq(result.value,expected,f"method {sid}: canonical exact result")
    yes(all(isinstance(c,sp.Rational) for c in result.spectral_coefficients),
        f"method {sid}: output coefficients are exact rationals")
    checks += 1

# Independent algebraic identities, not only comparison against fixed outputs.
eq(19*int("".join(map(str,cases[1][0]().value))),10**18-1,"1/19 repetend identity")
eq(cases[2][0]().value,98*97,"near-base product identity")
x=sp.Symbol("x")
eq(sp.expand(sum(cases[3][0]().value[i]*x**i for i in range(4))),
   sp.expand((1+2*x+3*x**2)*(4+5*x)),"crosswise polynomial convolution")
q,r=cases[4][0]().value
eq(sp.expand((1+2*x+x**2)-(q[0]+q[1]*x)*(1+x)),r[0],"polynomial quotient/remainder identity")
eq(tuple(sorted(cases[8][0]().value[3])),(1,2),"completed-square roots")
vy=cases[11][0]().value
m,n,total=sp.Integer(4),sp.Integer(-2),sp.Integer(10)
for root in vy:
    eq(sp.simplify((root+m)**4+6*n**2*(root+m)**2+n**4-total/2),0,
       "symmetric biquadratic root residual")
eq(int("".join(map(str,cases[12][0]().value))),142857,"1/7 repetend")
eq(10+3*next(iter(cases[13][0]().value)),0,"terminal linear combination")
eq(cases[14][0]().value,37*99,"nines multiplication")
eq(cases[15][0]().value,(1+2)*(3+4),"coefficient-sum product identity")
eq(cases[16][0]().value,(10,16),"factor-product derivative")
eq(cases[17][0]().value,98*97,"working-base multiplication")
eq(tuple(cases[18][0]().value[1]),(1,1),"common remainders")
eq(tuple(book.crosswise(cases[19][0]().value,(1,1))),(2,3,1),"complementary binomial reconstruction")
eq(int("".join(map(str,cases[20][0]().value))),142857,"seventh repetend")
yes(cases[21][0]().value[0] is True and 203%7==0,"positive osculation")
yes(book.vestanam(202,7).value[0] is False and 202%7!=0,"negative osculation")
eq(cases[22][0]().value,98**3,"deficiency cube")
eq(cases[23][0]().value,98**2,"extended deficiency square")
eq(cases[24][0]().value,43*47,"complementary last digits")
root=next(iter(cases[25][0]().value))
eq(2*(1+2*root)-(1+root),0,"last-term equation after cross multiplication")
eq(cases[26][0]().value,21,"sum of crosswise products")
a,b=cases[27][0]().value
x,y,z=sp.symbols("x y z")
eq(sp.expand((x+a[1]*y+a[2]*z)*(a[0]*x+b[1]*y+b[2]*z)),
   x**2+6*x*y+8*x*z+8*y**2+22*y*z+15*z**2,"homogeneous quadratic factorisation")
eq(cases[28][0]().value,sp.FiniteSet(sp.Rational(1,2),sp.Integer(2)),"reciprocal-pair roots")
eq(cases[29][0]().value,(21,21),"coefficient-sum identity")

# Every public dispatch slot must call the matching catalogue entry.
kwargs={
1:dict(denominator=19),2:dict(a=98,b=97,base=100),3:dict(a=(1,2,3),b=(4,5)),
4:dict(dividend=(1,2,1),divisor=(1,1)),5:dict(a=2,b=6,c=3,d=4),
6:dict(a=2,b=3,c=6,d=4,e=5,f=12),7:dict(a=2,b=1,c=7,d=2),
8:dict(a=1,b=-3,c=2),9:dict(p=(1,2,3)),10:dict(n=98,base=100),
11:dict(a=2,b=6,total=10),12:dict(denominator=7),
13:dict(first=(1,1),difference=(1,0)),14:dict(n=37,places=2),
15:dict(factors=((1,2),(3,4))),16:dict(factors=((1,2),(3,4))),
17:dict(a=98,b=97,reference_base=100,ratio=sp.Rational(1,2)),
18:dict(dividend=23,divisors=(11,22)),19:dict(quadratic=(2,3,1),factor=(1,1)),
20:dict(numerator=1),21:dict(n=203,divisor=7),22:dict(n=98,base=100),
23:dict(n=98,base=100),24:dict(a=43,b=47),
25:dict(a=(1,1),b=(1,2),common=(1,1),numerator_last=2,denominator_last=1),
26:dict(a=(1,2),b=(3,4)),27:dict(a=1,b=8,c=15,xy=6,yz=22,zx=8),
28:dict(total=sp.Rational(5,2),split=2,numerator=(0,1),denominator=(1,0),sign=1),
29:dict(factors=((1,2),(3,4))}
}
for sid in range(1,30):
    result=book.evaluate(sid,**kwargs[sid])
    eq(result.sutra.id,sid,f"dispatcher provenance {sid}")
    eq(result.value,cases[sid][0]().value,f"dispatcher value {sid}")

# Supporting polynomial-division helper, deliberately not counted as a sutra.
q,r=book.shishyate_divisor((1,2,1),(1,1)).value
eq(sp.expand((1+2*x+x**2)-(q[0]+q[1]*x)*(1+x)),r[0],"constant-remainder polynomial division")

# Exact bridge is tested once this module is added to dns/.
sys.path.insert(0,str(ROOT/"dns"))
import vedic_bridge
sample=book.urdhva((1,2,3),(4,5))
out=vedic_bridge.export_record(sample,model="polynomial-convolution",
    field="coefficients",units="dimensionless",parameters={"a":(1,2,3),"b":(4,5)})
record=out["record"]
eq(record["schema"],vedic_bridge.SCHEMA,"bridge schema")
eq(record["source"]["git_blob_sha1"],EXPECTED_BOOK_BLOB,"bridge pinned source")
eq(record["sutra"]["id"],3,"bridge sutra identity")
eq(record["coefficients"],[["4","1"],["13","1"],["22","1"],["15","1"]],"bridge exact coefficient vector")
eq(len(out["sha256"]),64,"bridge SHA-256 size")
eq(out["sha256"],hashlib.sha256(vedic_bridge.canonical_json(record).encode("utf-8")).hexdigest(),
   "bridge canonical digest")
rejects(lambda:vedic_bridge.export_record(sample,model="x",field="coefficients",
    units="dimensionless",parameters={"a":0.1}),TypeError,"bridge float rejection")

# Invalid domains and non-exact inputs must fail explicitly.
rejects(lambda:book.rational(0.1),TypeError,"float input")
rejects(lambda:book.rational(True),TypeError,"boolean input")
rejects(lambda:book.evaluate(0),ValueError,"method ID zero")
rejects(lambda:book.evaluate(30),ValueError,"method ID above catalogue")
rejects(lambda:book.nikhilam(98,97,0),ValueError,"zero working base")
rejects(lambda:book.paravartya((1,2),(1,0)),ValueError,"zero leading divisor")
rejects(lambda:book.sesanyankena(10),ValueError,"non-coprime repetend denominator")
rejects(lambda:book.anurupye(1,2,3,2,4,7),ValueError,"unsupported proportional system")
rejects(lambda:book.shishyate(23,(11,10)),ValueError,"unequal remainders")
rejects(lambda:book.lopana(1,2,3,3,4,5),ValueError,"non-rational retained-factor discriminant")

print(json.dumps({"status":"PASS","sutras_checked":29,"assertions":checks,
 "book_blob":EXPECTED_BOOK_BLOB,
 "scope":"Exact arithmetic examples, independent identities, every dispatcher slot, bridge provenance and invalid-domain rejection",
 "limits":"Does not establish algorithmic speedup, physical-model validity, quantum advantage or GRVQ physical claims."},indent=2))
