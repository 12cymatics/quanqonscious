import json
from fractions import Fraction
from pathlib import Path

import pytest

import true_sutras as T
import vedic_book as b

EXAMPLES = json.loads((Path(__file__).resolve().parents[1] / "docs" / "book_worked_examples.json").read_text(encoding="utf-8"))
ANSWERS = ("terms", "begins", "root", "factors", "roots")


def decode(value):
    return [decode(v) for v in value] if isinstance(value, list) else Fraction(value)


def operands_of(example):
    return {name: decode(value) for name, value in example["operands"].items()}


def label(example):
    return f"{example['sutra']}-p{example['pages']}-{example['printed']}"


def in_ratio(u, v):
    return any(v) and all(x * y == p * q for i, (x, q) in enumerate(zip(u, v)) for p, y in list(zip(u, v))[i:])


def as_printed(example, terms):
    if "terms" in example:
        return terms == decode(example["terms"])
    if "begins" in example:
        begins = decode(example["begins"])
        return terms[:len(begins)] == begins
    if "root" in example:
        return terms[3] != 0 and terms[2] + terms[3] * decode(example["root"]) == 0
    if "factors" in example:
        left, right = decode(example["factors"])
        return any(in_ratio(terms[:3], p) and in_ratio(terms[3:], q) for p, q in ((left, right), (right, left)))
    _, split, other, n0, n1, d0, d1 = terms
    return all(d0 + d1 * x != 0 and n0 + n1 * x == ratio * (d0 + d1 * x)
               for x, ratio in zip(decode(example["roots"]), (split, other)))


def power(base):
    return len(str(int(base))) - 1


def up(poly):
    return list(reversed([Fraction(c) for c in poly]))


def whole(values):
    return [int(v) for v in values]


def equal_products(a, b, c, d):
    assert T.s5_independent_terms(a, b, c, d) == 0
    return [a * b, c * d, a + b - c - d]


def ratio_rule(a, b, c, d, e, f):
    return [a * e - b * d, *T.s6_solve(a, b, c, d, e, f)]


def added_and_subtracted(a, b, c, d):
    x, y = T.s7_solve(a, b, c, b, a, d)
    return [x + y, x - y, x, y]


def completed(a, b, c):
    h, k = T.s8_complete_square(a, b, c)
    return [a, -h, k]


def near_base(a, b, base):
    result = T.s2_multiply(int(a), int(b), power(base))
    return [-result["deviations"][0], -result["deviations"][1], result["left"] * base, result["right"]]


def divided(dividend, divisor):
    rule = T.s4_polynomial_divide if divisor[-1] == 1 else T.us2_reduced_divisor
    quotient, remainder = rule(up(dividend), up(divisor))
    return up(quotient) + up(remainder)


def average_binomial(a, b, total):
    result = T.s11_sum_of_fourth_powers(a, b, total)
    u, v = result["a_squared"]
    return [result["average"], result["half_difference"], 2, -2 * (u + v), 2 * u * v]


def progression(first, difference):
    x = T.s13_solve(up(first), up(difference))
    slope = 3 * first[1] + 7 * difference[1]
    return [*difference, -x * slope, slope]


def by_nines(n, places):
    result = T.s14_multiply_by_nines(int(n), int(places))
    return [result["left"] * 10 ** int(places), result["right"]]


def expanded(factors):
    total, product = T.us10_sum_of_product([up(f) for f in factors])
    assert total == T.s15_product_of_sums([up(f) for f in factors]) and T.us13_verify([up(f) for f in factors])[2]
    return up(product)


def working_base(a, b, reference_base, ratio):
    factor, kind = (int(ratio), "multiple") if ratio.denominator == 1 else (ratio.denominator, "submultiple")
    result = T.us1_multiply(int(a), int(b), power(reference_base), factor, kind)
    return [ratio, result["working_base"] - a, result["working_base"] - b, result["left"], result["right"]]


def second_factor(quadratic, factor):
    q, p = factor
    first, second = T.us3_factor_quadratic(*whole(up(quadratic)))
    chosen, rest = next(pair for pair in ((first, second), (second, first)) if pair[0][0] * q == pair[0][1] * p)
    scale = Fraction(chosen[0]) / p
    return [q, p, rest[1] * scale, rest[0] * scale]


def osculated(n, divisor):
    n, divisor = int(n), int(divisor)
    return [T.us5_positive_osculator(divisor), T.us5_negative_osculator(divisor), *T.us5_divisible(n, divisor)[1]]


def cubed(n, base):
    result = T.us6_cube(int(n), power(base))
    return [result["deficiency"], *result["portions"]]


def squared(rule):
    def terms(n, base):
        result = rule(int(n), power(base))
        return [base - n, result["left"] * base, result["right"]]
    return terms


def last_terms(a, b, common, numerator_last, denominator_last):
    top, low = T.s3_polynomial_multiply(up(common), up(a)), T.s3_polynomial_multiply(up(common), up(b))
    x = T.us9_last_terms((*top[:-1], top[-1] + numerator_last), (*low[:-1], low[-1] + denominator_last), up(a), up(b))
    slope = numerator_last * b[1] - denominator_last * a[1]
    return [numerator_last, denominator_last, -x * slope, slope]


def retained(a, b, c, xy, yz, zx):
    pairs = {("x", "x"): a, ("y", "y"): b, ("z", "z"): c, ("x", "y"): xy, ("y", "z"): yz, ("x", "z"): zx}
    left, right = T.us11_factor_homogeneous(pairs, ["x", "y", "z"])
    return [*left, *right]


def observed(total, split, numerator, denominator, sign):
    assert {split, sign / split} == set(T.us12_reciprocal(total, int(sign)))
    return [total, split, sign / split, *numerator, *denominator]


TRUE_SUTRAS = {
    1: lambda denominator: T.s1_recurring_decimal_division(1, int(denominator)),
    2: near_base,
    3: lambda a, b: up(T.s3_polynomial_multiply(up(a), up(b))),
    4: divided,
    5: equal_products,
    6: ratio_rule,
    7: added_and_subtracted,
    8: completed,
    9: lambda p: up(T.s9_differential(*up(p))["first_differential"]),
    10: squared(T.s10_square),
    11: average_binomial,
    12: lambda denominator: T.s12_recurring_decimal(1, int(denominator))[1],
    13: progression,
    14: by_nines,
    15: expanded,
    16: lambda factors: up(T.s16_differentials([f[0] for f in factors])[0]),
    17: working_base,
    18: lambda dividend, divisors: sum(map(list, T.us2_constant_remainder(int(dividend), whole(divisors))), []),
    19: second_factor,
    20: lambda numerator: T.us4_sevenths(int(numerator)),
    21: osculated,
    22: cubed,
    23: squared(T.us7_square),
    24: lambda a, b: [T.us8_multiply(int(a), int(b))[portion] for portion in ("left", "right")],
    25: last_terms,
    26: lambda a, b: expanded([a, b]),
    27: retained,
    28: observed,
    29: expanded,
}


def test_every_sutra_has_a_worked_example_with_its_page():
    assert {example["sutra"] for example in EXAMPLES} == set(range(1, 30))
    for example in EXAMPLES:
        assert example["pages"] and example["printed"] and sum(kind in example for kind in ANSWERS) == 1


@pytest.mark.parametrize("example", EXAMPLES, ids=label)
def test_vedic_book_gives_what_the_book_prints(example):
    terms = b.evaluate(example["sutra"], **operands_of(example)).spectral_coefficients
    assert as_printed(example, [Fraction(int(t.p), int(t.q)) for t in terms])


@pytest.mark.parametrize("example", [e for e in EXAMPLES if e["sutra"] != 9 or len(e["operands"]["p"]) == 3], ids=label)
def test_true_sutras_give_what_the_book_prints(example):
    assert as_printed(example, [Fraction(t) for t in TRUE_SUTRAS[example["sutra"]](**operands_of(example))])
