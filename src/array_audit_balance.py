"""Exact streaming conservation of unweighted sums of stored values."""

import math
from fractions import Fraction

import numpy as np

_LIMIT = 1 << 20
_SCALE = 1074
_U32 = (1 << 32) - 1


def _blocks(source, limit):
    shape = tuple(source.shape)
    if not shape:
        yield np.asarray(source[()]).reshape(-1)
        return
    if 0 in shape:
        return
    tail, axis = 1, len(shape) - 1
    while axis > 0 and tail * shape[axis] <= limit:
        tail *= shape[axis]
        axis -= 1
    width = max(1, limit // tail)
    for prefix in np.ndindex(shape[:axis]):
        for start in range(0, shape[axis], width):
            index = (
                prefix
                + (slice(start, min(start + width, shape[axis])),)
                + (slice(None),) * (len(shape) - axis - 1)
            )
            yield np.asarray(source[index]).reshape(-1)


def _sum_float_block(x):
    # Exact signed integer bin sums, at most 2**20 * (2**32-1).
    bits = np.asarray(x, dtype=np.float64).view(np.uint64)
    exp = ((bits >> 52) & 2047).astype(np.intp)
    finite = exp != 2047
    bad = int(np.count_nonzero(~finite))
    if bad:
        return 0, bad
    lo = (bits & _U32).astype(np.float64)
    hi = (
        ((bits >> 32) & ((1 << 20) - 1)) + ((exp != 0).astype(np.uint64) << 20)
    ).astype(np.float64)
    sign = np.where((bits >> 63) != 0, -1.0, 1.0)
    exp = np.maximum(exp, 1)
    lo = np.bincount(exp, weights=lo * sign, minlength=2047)
    hi = np.bincount(exp, weights=hi * sign, minlength=2047)
    total = sum(
        (int(lo[e]) + (int(hi[e]) << 32)) << (int(e) - 1)
        for e in np.flatnonzero((lo != 0) | (hi != 0))
    )
    return total, 0


def _sum_integer_block(x):
    if x.dtype.kind == "b":
        return int(np.count_nonzero(x)) << _SCALE
    if x.dtype.kind == "i":
        signed = x.astype(np.int64, copy=False)
        low = signed.view(np.uint64) & _U32
        high = signed >> 32
    else:
        unsigned = x.astype(np.uint64, copy=False)
        low = unsigned & _U32
        high = unsigned >> 32
    return (
        int(low.sum(dtype=np.uint64)) + (int(high.sum(dtype=np.int64)) << 32)
    ) << _SCALE


def _sum(source, limit):
    dt = np.dtype(source.dtype)
    if dt.kind not in "biuf" or dt.itemsize > 8:
        raise ValueError(
            "only bool, <=64-bit integer and <=64-bit real floating arrays are supported"
        )
    if dt.kind == "f" and dt.itemsize not in (2, 4, 8):
        raise ValueError("only IEEE binary16/32/64 floating arrays are supported")
    count = bad = total = 0
    for data in _blocks(source, limit):
        x = np.asarray(data).reshape(-1)
        if x.size > limit:
            raise ValueError("source exceeded requested block size")
        count += x.size
        if not x.size:
            continue
        if dt.kind == "f":
            part, missing = _sum_float_block(x)
            bad += missing
            total += part
        else:
            total += _sum_integer_block(x)
    if count != math.prod(source.shape):
        raise ValueError("source returned inconsistent element count")
    return (None if bad else Fraction(total, 1 << _SCALE)), int(bad)


def _dyadic(value):
    if value is None:
        return None
    n, d = value.numerator, value.denominator
    if n == 0:
        return {"mantissa": "0", "exponent2": 0}
    if d & (d - 1):
        raise ValueError("internal nondyadic value")
    e = 1 - d.bit_length()
    zeros = (abs(n) & -abs(n)).bit_length() - 1
    return {"mantissa": str(n >> zeros), "exponent2": e + zeros}


def balance_metrics(a, b, *, chunk_elements=262144, atol=0.0, rtol=0.0):
    """Test |sum(b)-sum(a)| <= atol + rtol*|sum(a)| without rounding.

    This is an unweighted sum of stored values, not an automatic physical
    integral. A nonfinite value makes the balance undefined (fail closed).
    """
    if (
        isinstance(chunk_elements, bool)
        or not isinstance(chunk_elements, int)
        or chunk_elements <= 0
    ):
        raise ValueError("chunk_elements must be a positive integer")
    atol, rtol = float(atol), float(rtol)
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    result = {
        "passed": False,
        "reason": "shape_mismatch",
        "reference_sum": None,
        "candidate_sum": None,
        "drift": None,
        "budget": None,
        "nonfinite_reference": None,
        "nonfinite_candidate": None,
    }
    if tuple(a.shape) != tuple(b.shape):
        return result
    limit = min(chunk_elements, _LIMIT)
    sa, na = _sum(a, limit)
    sb, nb = _sum(b, limit)
    result.update(
        reference_sum=_dyadic(sa),
        candidate_sum=_dyadic(sb),
        nonfinite_reference=na,
        nonfinite_candidate=nb,
    )
    if na or nb:
        result["reason"] = "nonfinite_input"
        return result
    drift = sb - sa
    budget = Fraction(atol) + Fraction(rtol) * abs(sa)
    result.update(
        passed=abs(drift) <= budget,
        reason="compared",
        drift=_dyadic(drift),
        budget=_dyadic(budget),
    )
    return result
