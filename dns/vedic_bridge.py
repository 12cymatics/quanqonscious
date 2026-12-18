"""Canonical, exact Vedic-coefficient hand-off for downstream simulations.

This module deliberately does not mutate the Faraday/Navier--Stokes solver. It
serializes exact book-derived coefficient arrays for independent downstream
consumption (including quantum-ansatz experiments) without silently converting
rational values to binary floating point. Conversion belongs at the receiving
numerical model's explicit boundary.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from fractions import Fraction
from typing import Any, Mapping

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import vedic_book

SCHEMA = "cymatics.vedic-coefficients/v1"
BOOK_SOURCE_BLOB = "dc1064e70c0ef68b3ed9cce31601f3dc2a0aade8"


def exact_pair(value: Any) -> list[str]:
    """Encode one exact rational as decimal numerator/denominator strings."""
    if isinstance(value, bool) or not isinstance(value, (int, Fraction, sp.Rational)):
        raise TypeError("Only exact integer and rational coefficients can cross this boundary")
    if isinstance(value, Fraction):
        numerator, denominator = value.numerator, value.denominator
    else:
        value = sp.Rational(value)
        numerator, denominator = int(value.p), int(value.q)
    return [str(numerator), str(denominator)]


def _encode_parameter(value: Any):
    if isinstance(value, bool):
        raise TypeError("Boolean parameters are not exact numeric operands")
    if isinstance(value, (int, Fraction, sp.Rational)):
        return {"rational": exact_pair(value)}
    if isinstance(value, (tuple, list)):
        return [_encode_parameter(item) for item in value]
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Parameter mapping keys must be strings")
        return {key: _encode_parameter(value[key]) for key in sorted(value)}
    raise TypeError(f"Unsupported parameter type at exact boundary: {type(value).__name__}")


def build_record(evaluation, *, model: str, field: str, units: str,
                 parameters: Mapping[str, Any]) -> dict:
    """Build a deterministic, versioned coefficient record from an Evaluation."""
    if not all(hasattr(evaluation, name) for name in ("sutra", "spectral_coefficients")):
        raise TypeError("evaluation must expose the vedic_book Evaluation contract")
    if not all(hasattr(evaluation.sutra, name) for name in ("id", "name", "application", "pages")):
        raise TypeError("evaluation sutra metadata is incomplete")
    source = (ROOT / "vedic_book.py").read_bytes()
    actual_blob = hashlib.sha1(
        b"blob " + str(len(source)).encode("ascii") + b"\0" + source
    ).hexdigest()
    if actual_blob != BOOK_SOURCE_BLOB:
        raise ValueError("vedic_book.py does not match the bridge's pinned source blob")
    for label, value in (("model", model), ("field", field), ("units", units)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a nonempty string")
    if not isinstance(parameters, Mapping) or not parameters:
        raise ValueError("parameters must be a nonempty mapping of exact inputs")
    coefficients = [exact_pair(value) for value in evaluation.spectral_coefficients]
    if not coefficients:
        raise ValueError("an empty coefficient vector cannot be exported")

    sutra = evaluation.sutra
    return {
        "schema": SCHEMA,
        "source": {
            "module": "vedic_book.py",
            "git_blob_sha1": BOOK_SOURCE_BLOB,
            "book": vedic_book.BOOK["title"],
            "author": vedic_book.BOOK["author"],
            "edition": vedic_book.BOOK["edition"],
        },
        "sutra": {
            "id": int(sutra.id),
            "name": sutra.name,
            "application": sutra.application,
            "printed_pages": list(sutra.pages),
        },
        "target": {"model": model, "field": field, "units": units},
        "parameters": _encode_parameter(parameters),
        "coefficients": coefficients,
        "numeric_policy": "exact rational; receiver must declare any binary64 conversion",
    }


def canonical_json(record: Mapping[str, Any]) -> str:
    """Stable JSON used for hashing and byte-for-byte cross-system comparison."""
    return json.dumps(record, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def export_record(evaluation, *, model: str, field: str, units: str,
                  parameters: Mapping[str, Any]) -> dict:
    record = build_record(evaluation, model=model, field=field, units=units,
                          parameters=parameters)
    serialized = canonical_json(record)
    return {"record": record,
            "sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest()}
