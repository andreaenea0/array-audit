"""Compare two tolerance envelopes over the entire nonnegative real quadrant."""

from __future__ import annotations

import math
import sys

from .frontier import _ceil_float, checked_points, recheck, segments

_UNIT = 1 << 1074


def _domain(receipt):
    """Match logical bits and the location of the region, independent of storage."""
    try:
        if receipt["statistics"]["nonfinite_mismatches"]:
            raise ValueError("resolve nonfinite mismatches before comparing frontiers")
        return (
            receipt["diagnostics"]["logical_bit_sha256"]["reference"],
            receipt["reference"]["shape"],
            receipt.get("region"),
            receipt["equal_nan"],
            receipt.get("allow_mixed_float", False),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete pointwise receipt") from exc


def _replay(lower, higher, r):
    """Offer a binary64 counterexample only after checking both original receipts."""
    hi = _ceil_float(r.numerator, r.denominator)
    neighbors = [sys.float_info.max] if hi is None else [hi]
    if hi is not None and hi > r:
        neighbors.append(math.nextafter(hi, 0.0))
    for relative in neighbors:
        absolute = recheck(lower, rtol=relative)["minimum_atol"]
        if (
            absolute is not None
            and not recheck(higher, rtol=relative, atol=absolute)["passed"]
        ):
            return {"atol": absolute, "rtol": relative}
    return None


def _excess(lower, higher, left, right):
    """Maximize higher - lower. On each affine piece of lower this is convex.

    Hence a maximum occurs at a knot of lower (including r=0). Beyond its
    last knot lower is constant and higher cannot increase. Sweep higher's
    pieces once, breaking exact ties toward the smaller reference magnitude.
    """
    best = None
    gap = 0
    j = 0
    for r, line, _ in left:
        while j + 1 < len(right) and right[j + 1][0] <= r:
            j += 1
        _, other, witness = right[j]
        lo = line.d - r * line.x
        hi = other.d - r * other.x
        if hi - lo > gap:
            gap = hi - lo
            best = r, lo, hi, witness
    if best is None:
        return None
    r, lo, hi, witness = best
    return {
        "rtol": str(r),
        "lower_atol": str(lo / _UNIT),
        "higher_atol": str(hi / _UNIT),
        "gap": str(gap / _UNIT),
        "binding_witness": witness,
        "replay": _replay(lower, higher, r),
    }


def diff(baseline: dict, candidate: dict) -> dict:
    """Find every direction of change in two runs against a common reference.

    Pass when every nonnegative real tolerance pair accepted by the baseline
    still passes. Each positive gap is exact. A replay, when present, is a
    finite binary64 pair that distinguishes the two runs.
    """
    left, right = checked_points(baseline), checked_points(candidate)
    if _domain(baseline) != _domain(candidate):
        raise ValueError(
            "diff requires the same reference, region and comparison policy"
        )
    left, right = list(segments(left)), list(segments(right))
    loss = _excess(baseline, candidate, left, right)
    gain = _excess(candidate, baseline, right, left)
    if loss:
        relation = "crossed" if gain else "regressed"
    else:
        relation = "improved" if gain else "equal"
    return {
        "mode": "diff",
        "schema_version": 1,
        "reason": "compared",
        "domain": "nonnegative_real_tolerances",
        "baseline_frontier_sha256": baseline["frontier"]["sha256"],
        "candidate_frontier_sha256": candidate["frontier"]["sha256"],
        "passed": loss is None,
        "relation": relation,
        "regression": loss,
        "improvement": gain,
    }
