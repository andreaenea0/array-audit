"""Lossless pointwise tolerance queries from the upper hull of error pairs."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .report import emit, report_options

# Bound the opt-in state even for adversarial strictly concave error profiles.
MAX_WITNESSES = 4096


class _Point(NamedTuple):
    x: int  # |reference| in common units
    d: int  # |candidate-reference| in the same units
    index: int
    reference: int | float
    candidate: int | float


def _units(number):
    # All finite binary16/32/64 values are multiples of 2**-1074.
    numerator, denominator = number.as_integer_ratio()
    return numerator << (1075 - denominator.bit_length())


def _point(a, b, index):
    u, v = _units(a), _units(b)
    return _Point(abs(u), abs(v - u), index, a, b)


def _upper(points):
    """Scan in ascending x. Retain positive, strictly decreasing secant slopes."""
    hull = [_Point(0, 0, -1, 0, 0)]
    for p in points:
        last = hull[-1]
        if p.d <= last.d:
            continue
        if p.x == last.x:
            hull.pop()
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (b.d - a.d) * (p.x - b.x) > (p.d - b.d) * (b.x - a.x):
                break
            hull.pop()
        hull.append(p)
    if hull[0].index == -1:
        hull.pop(0)
    return hull


def _candidates(x, y, indices, offset):
    """A smaller reference and strictly larger rounded error imply dominance.

    Monotonicity of round-to-nearest makes this filter safe. Ties (including
    two infinite rounded differences) require exact treatment. For integers
    the uint64 difference is already exact, including across opposite signs.
    """
    a, b = x[indices], y[indices]
    if x.dtype.kind == "f":
        a, b = a.astype(np.float64), b.astype(np.float64)
        magnitude = np.abs(a)
        with np.errstate(over="ignore"):
            errors = np.abs(b - a)
        cast = float
    else:
        u, v = a.astype(np.uint64), b.astype(np.uint64)
        magnitude = np.where(a < 0, np.uint64(0) - u, u)
        errors = np.where(a >= b, u - v, v - u)
        cast = int
    order = np.argsort(magnitude, kind="stable")
    values = errors[order]
    previous = np.maximum.accumulate(values)[:-1]
    keep = values[1:] > previous
    if cast is float:
        ties = values[1:] == previous
        if ties.any():
            # Sterbenz's lemma proves exact subtraction for nearby same-sign
            # operands. Avoid a Python loop over coherent equal perturbations.
            other = np.abs(b)
            with np.errstate(over="ignore"):
                exact = (np.signbit(a) == np.signbit(b)) & (
                    np.maximum(magnitude, other) <= 2 * np.minimum(magnitude, other)
                )
            exact |= (a == 0) | (b == 0)
            exact = exact[order]
            redundant = (values[:-1] == values[1:]) & exact[:-1] & exact[1:]
            keep |= ties & ~redundant
    for j in order[np.r_[True, keep]]:
        yield _point(cast(a[j]), cast(b[j]), int(indices[j]) + offset)


def _checksum(receipt, witnesses):
    bound = {
        key: receipt.get(key)
        for key in (
            "reference",
            "candidate",
            "region",
            "equal_nan",
            "allow_mixed_float",
            "statistics",
            "diagnostics",
        )
    }
    bound["witnesses"] = witnesses
    data = json.dumps(bound, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


class Frontier:
    """An optional streaming reduction. Each surviving line has a source cell."""

    def __init__(self):
        self.points = []

    def update(self, x, y, indices, offset):
        if not indices.size:
            return
        block = _upper(_candidates(x, y, indices, offset))
        # Stable merge gives earlier C-order coordinates priority on ties.
        self.points = _upper(heapq.merge(self.points, block, key=lambda p: p.x))
        if len(self.points) > MAX_WITNESSES:
            raise ValueError(
                f"frontier exceeds {MAX_WITNESSES} witnesses, run without --frontier"
            )

    def result(self, receipt, coordinate):
        witnesses = [
            {
                "coordinate": coordinate(p.index),
                "reference": p.reference,
                "candidate": p.candidate,
            }
            for p in self.points
        ]
        return {
            "version": 1,
            "witnesses": witnesses,
            "sha256": _checksum(receipt, witnesses),
        }


def checked_points(receipt):
    """Read trusted tool output. Detect accidental edits, without asserting authenticity."""
    try:
        frontier = receipt["frontier"]
        witnesses = frontier["witnesses"]
        if (
            receipt["reason"] != "compared"
            or frontier["version"] != 1
            or not isinstance(witnesses, list)
            or len(witnesses) > MAX_WITNESSES
            or frontier["sha256"] != _checksum(receipt, witnesses)
        ):
            raise ValueError("invalid or modified frontier receipt")
        return [
            (_point(w["reference"], w["candidate"], i), w)
            for i, w in enumerate(witnesses)
        ]
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(
            "expected a pointwise JSON receipt generated with --frontier"
        ) from exc


def segments(points):
    """Yield (start rtol, active line, witness) in increasing order of rtol."""
    lines = list(reversed(points))
    if not lines or lines[-1][0].x:
        lines.append((_Point(0, 0, -1, 0, 0), None))
    yield Fraction(0), *lines[0]
    for (p, _), (q, witness) in zip(lines[:-1], lines[1:], strict=True):
        yield Fraction(p.d - q.d, p.x - q.x), q, witness


def _ceil_float(numerator, denominator):
    """Smallest finite binary64 >= a nonnegative rational, or None if impossible."""
    if not denominator:
        return None
    target = Fraction(numerator, denominator)
    try:
        value = float(target)
    except OverflowError:
        return None
    if value < target:
        value = math.nextafter(value, math.inf)
    return value if math.isfinite(value) else None


def recheck(receipt, *, atol=0.0, rtol=0.0):
    """Re-evaluate the all-pass predicate without reopening either source."""
    atol, rtol = float(atol), float(rtol)
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    points = checked_points(receipt)
    bad = receipt["statistics"]["nonfinite_mismatches"]
    a, r = _units(atol), _units(rtol)
    binding = None
    required = 0
    num, den = 0, 1
    for p, witness in points:
        need = (p.d << 1074) - r * p.x
        if need > required:
            required, binding = need, witness
        if (p.d - a) * den > num * p.x:
            num, den = p.d - a, p.x
    return {
        "mode": "recheck",
        "frontier_sha256": receipt["frontier"]["sha256"],
        "atol": atol,
        "rtol": rtol,
        "passed": not bad and (a << 1074) >= required,
        "reason": "nonfinite_mismatch" if bad else "compared",
        "nonfinite_mismatches": bad,
        "minimum_atol": None if bad else _ceil_float(required, 1 << 2148),
        "minimum_rtol": None if bad else _ceil_float(num, den),
        "binding_witness": binding,
    }


def recheck_main(argv):
    parser = argparse.ArgumentParser(
        prog="array-audit recheck", description=recheck.__doc__
    )
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--case", help="named pointwise case in a suite receipt")
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    report_options(parser, html=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            receipt = json.load(f)
        if args.case is not None:
            if not isinstance(receipt, dict) or not isinstance(
                receipt.get("cases"), list
            ):
                raise ValueError("--case requires a suite receipt")
            matches = [
                c.get("receipt")
                for c in receipt["cases"]
                if isinstance(c, dict) and c.get("name") == args.case
            ]
            if len(matches) != 1 or matches[0] is None:
                raise ValueError("case is missing, ambiguous or errored")
            receipt = matches[0]
        result = recheck(receipt, atol=args.atol, rtol=args.rtol)
        if args.format == "html":
            return emit({**receipt, "atol": args.atol, "rtol": args.rtol}, args)
        return emit(result, args)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"array-audit recheck: {exc}", file=sys.stderr)
        return 2
