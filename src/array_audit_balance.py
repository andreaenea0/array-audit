"""Exact, bounded-memory sums and weighted integrals of stored binary values."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from array_audit_storage import _c_order_slices

_LIMIT = 1 << 20
_SCALE = 1074
_U32 = (1 << 32) - 1


def _parts(x):
    """Return magnitude limbs, shift in units of 2**-1074 and arithmetic sign."""
    if x.dtype.kind == "f":
        bits = np.asarray(x, dtype=np.float64).view(np.uint64)
        exp = ((bits >> 52) & 2047).astype(np.intp)
        mantissa = (bits & ((1 << 52) - 1)) | ((exp != 0).astype(np.uint64) << 52)
        shift = np.maximum(exp, 1) - 1
        negative = (bits >> 63) != 0
    else:
        # Unsigned two's complement also covers abs(INT64_MIN).
        negative = x < 0
        u = x.astype(np.uint64, copy=False)
        mantissa = np.where(negative, np.uint64(0) - u, u)
        shift = np.full(x.size, _SCALE, dtype=np.intp)
    return mantissa & _U32, mantissa >> 32, shift, np.where(negative, -1.0, 1.0)


def _binned(limb, shift, sign):
    # Every partial sum is an integer of magnitude < 2**(20 + 32).
    bins = np.bincount(shift, weights=limb * sign)
    return sum(int(bins[i]) << int(i) for i in np.flatnonzero(bins))


def _accumulate(x, weights):
    """Exact block sum at scale 1074 (unweighted) or 2148 (weighted)."""
    if weights is None and x.dtype.kind != "f":
        # No exponent bins needed for integers.
        if x.dtype.kind == "b":
            return int(np.count_nonzero(x)) << _SCALE
        u = x.astype(np.uint64, copy=False)
        high = x.astype(np.int64, copy=False) >> 32 if x.dtype.kind == "i" else u >> 32
        return (
            int((u & _U32).sum(dtype=np.uint64)) + (int(high.sum(dtype=np.int64)) << 32)
        ) << _SCALE

    lo, hi, shift, sign = _parts(x)
    if weights is None:
        return _binned(lo, shift, sign) + (_binned(hi, shift, sign) << 32)

    # Full 64 x 64 -> 128 bit product, before any rounding. With radix B = 2**32,
    # each partial product plus one carry is at most (B-1)**2 + (B-1) < B**2.
    wl, wh, wshift, _ = weights  # weights are nonnegative
    shift += wshift
    first = lo * wl
    cross = hi * wl + (first >> 32)
    middle = lo * wh + (cross & _U32)
    upper = hi * wh + (cross >> 32) + (middle >> 32)
    return (
        _binned(first & _U32, shift, sign)
        + (_binned(middle & _U32, shift, sign) << 32)
        + (_binned(upper & _U32, shift, sign) << 64)
        + (_binned(upper >> 32, shift, sign) << 96)
    )


def _dyadic(value):
    if value is None:
        return None
    n, d = value.numerator, value.denominator
    if n == 0:
        return {"mantissa": "0", "exponent2": 0}
    if d & (d - 1):
        raise ValueError("internal nondyadic value")
    zeros = (abs(n) & -abs(n)).bit_length() - 1
    return {"mantissa": str(n >> zeros), "exponent2": 1 - d.bit_length() + zeros}


def _block(source, key, size):
    block = np.asarray(source[key]).reshape(-1)
    if block.size != size:
        raise ValueError("source returned an inconsistent block size")
    return block


def _integrals(a, b, weights, shape, limit, axis, index):
    totals = [0, 0]
    bad = [0, 0]
    positive_weight = False
    for key in _c_order_slices(shape, limit):
        full = key if axis is None else key[:axis] + (index,) + key[axis:]
        size = math.prod(
            len(range(*part.indices(n)))
            for part, n in zip(key, shape, strict=True)
            if isinstance(part, slice)
        )
        w = None
        if weights is not None:
            v = _block(weights, full if weights.shape == a.shape else key, size)
            if not np.isfinite(v).all() or (v < 0).any():
                raise ValueError("weights must be finite and nonnegative")
            positive_weight |= bool((v > 0).any())
            w = _parts(v)
        for j, source in enumerate((a, b)):
            x = _block(source, full, size)
            if x.dtype.kind == "f":
                bad[j] += int(np.count_nonzero(~np.isfinite(x)))
            if not bad[j]:
                totals[j] += _accumulate(x, w)
    if weights is not None and not positive_weight:
        raise ValueError("each weighted integral needs at least one positive weight")
    denominator = 1 << (_SCALE if weights is None else 2 * _SCALE)
    sa, sb = (
        None if count else Fraction(total, denominator)
        for total, count in zip(totals, bad, strict=True)
    )
    return sa, sb, bad


def _decision(sa, sb, bad, atol, rtol):
    valid = sa is not None and sb is not None
    drift = sb - sa if valid else None
    budget = atol + rtol * abs(sa) if valid else None
    excess = abs(drift) - budget if valid else None
    return {
        "passed": valid and excess <= 0,
        "reason": "compared" if valid else "nonfinite_input",
        "reference_sum": _dyadic(sa),
        "candidate_sum": _dyadic(sb),
        "drift": _dyadic(drift),
        "budget": _dyadic(budget),
        "nonfinite_reference": bad[0],
        "nonfinite_candidate": bad[1],
    }, excess


def balance_metrics(
    a, b, *, weights=None, per_slice=None, chunk_elements=262144, atol=0.0, rtol=0.0
):
    """Compare exact sums or dot products, optionally once per index on an axis.

    Weights may have the full field shape or match one slice exactly. A
    nonfinite field value fails even at a zero weight. No general broadcasting.
    """
    if type(chunk_elements) is not int or chunk_elements <= 0:
        raise ValueError("chunk_elements must be a positive integer")
    atol, rtol = float(atol), float(rtol)
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    for source in (a, b, weights):
        if source is not None:
            dt = np.dtype(source.dtype)
            if dt.kind not in "biuf" or dt.itemsize > 8:
                raise ValueError("balances require real numeric dtypes up to 64 bits")
    if tuple(a.shape) != tuple(b.shape):
        return {
            "passed": False,
            "reason": "shape_mismatch",
            "reference_sum": None,
            "candidate_sum": None,
            "drift": None,
            "budget": None,
            "nonfinite_reference": None,
            "nonfinite_candidate": None,
        }
    shape = tuple(a.shape)
    if per_slice is not None:
        if type(per_slice) is not int or not 0 <= per_slice < len(shape):
            raise ValueError("per_slice must be a zero-based axis of the input")
        if not shape[per_slice]:
            raise ValueError("per_slice axis must contain at least one slice")
        shape = shape[:per_slice] + shape[per_slice + 1 :]
    if weights is not None and tuple(weights.shape) not in (tuple(a.shape), shape):
        raise ValueError("weights must match the full array or one slice exactly")

    limit = min(chunk_elements, _LIMIT)
    atol, rtol = Fraction(atol), Fraction(rtol)

    def evaluate(index):
        values = _integrals(a, b, weights, shape, limit, per_slice, index)
        return _decision(*values, atol, rtol)

    if per_slice is None:
        return evaluate(None)[0]

    # Keep only two witnesses even if millions of time steps fail.
    count = int(a.shape[per_slice])
    failed = na = nb = 0
    first = worst = greatest = None
    for i in range(count):
        result, excess = evaluate(i)
        na += result["nonfinite_reference"]
        nb += result["nonfinite_candidate"]
        if not result["passed"]:
            failed += 1
            if first is None:
                first = {"index": i, **result}
        if excess is not None and (greatest is None or excess > greatest):
            greatest = excess
            worst = {"index": i, **result}
    return {
        "passed": not failed,
        "reason": "nonfinite_input" if na or nb else "compared",
        "nonfinite_reference": na,
        "nonfinite_candidate": nb,
        "slice_axis": per_slice,
        "slices": count,
        "failed_slices": failed,
        "first_failure": first,
        "worst_finite_slice": worst,
    }
