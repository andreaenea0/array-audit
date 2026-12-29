"""Streaming storage-independent fingerprints and regression localization.

Value fingerprints preserve exact bits (including NaN payloads and signed
zeros), canonicalize endian and walk in logical C order. Failure summaries
are independent of the chosen buffer partition; C-order runs are not
geometric components.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np


class LogicalHash:
    def __init__(self, dtype, shape):
        self.dtype = np.dtype(dtype).newbyteorder("<")
        self.hash = hashlib.sha256(b"array-audit:logical-array-bits:v1\0")
        metadata = json.dumps(
            {"dtype": self.dtype.str, "shape": list(shape)},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
        self.hash.update(len(metadata).to_bytes(8, "big"))
        self.hash.update(metadata)

    def update(self, x):
        # A same-type byte order conversion must preserve floating bit patterns.
        # Explicit byte swap and view avoid a floating arithmetic conversion.
        if x.dtype.str != self.dtype.str:
            x = x.byteswap().view(self.dtype)
        self.hash.update(np.ascontiguousarray(x).view(np.uint8))

    def hexdigest(self):
        return self.hash.hexdigest()


def _json_value(x):
    if x.dtype.kind == "f":
        v = float(x)
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "+Infinity" if v > 0 else "-Infinity"
        return v
    if x.dtype.kind == "b":
        return bool(x)
    return int(x)


def ulp_distance(x, y):
    """IEEE finite binary16/32/64 distance, identifying the two signed zeros.

    Return unsigned distances of the same width, exact even across signs.
    Inputs must have identical floating dtype and contain finite values only.
    """
    dt = np.dtype(x.dtype)
    unsigned = np.dtype("u" + str(dt.itemsize)).newbyteorder(dt.byteorder)
    native = np.dtype("u" + str(dt.itemsize))
    sign = np.array(1 << (dt.itemsize * 8 - 1), dtype=native)
    magmask = sign - np.array(1, dtype=native)

    def keys(a):
        u = np.asarray(a).view(unsigned).astype(native, copy=False)
        magnitude = u & magmask
        return np.where((u & sign) != 0, sign - magnitude, sign + magnitude)

    a, b = keys(x), keys(y)
    return np.maximum(a, b) - np.minimum(a, b)


class Diagnostics:
    def __init__(
        self, shape, dtype, sample_limit=8, offsets=None, *, candidate_dtype=None
    ):
        self.shape = tuple(shape)
        self.offsets = (0,) * len(self.shape) if offsets is None else tuple(offsets)
        self.dtype = np.dtype(dtype)
        self.hash_a = LogicalHash(dtype, shape)
        other = self.dtype if candidate_dtype is None else np.dtype(candidate_dtype)
        self.hash_b = LogicalHash(other, shape)
        # Different formats have different ULP lattices.
        self.track_ulp = self.dtype.kind == "f" and self.dtype.str == other.str
        self.bounds_min = self.bounds_max = None
        self.failures = self.runs = 0
        self.last = self.last_start = None
        self.longest_start = None
        self.longest = 0
        self.samples = []
        self.max_ulp = None
        self.max_ulp_index = None
        self.sample_limit = sample_limit

    def coordinate(self, n):
        if n is None:
            return None
        return [
            int(i) + o
            for i, o in zip(np.unravel_index(n, self.shape), self.offsets, strict=True)
        ]

    def update(self, x, y, ok, count, finite=None, equal=None):
        self.hash_a.update(x)
        self.hash_b.update(y)
        if self.track_ulp:
            if finite is None:
                finite = np.isfinite(x) & np.isfinite(y)
            if equal is None:
                equal = x == y
            if self.max_ulp is None and finite.any():
                self.max_ulp = 0
                self.max_ulp_index = count + int(np.argmax(finite))
            fi = np.flatnonzero(finite & ~equal)
            if fi.size:
                d = ulp_distance(x[fi], y[fi])
                j = int(np.argmax(d))
                value = int(d[j])
                if self.max_ulp is None or value > self.max_ulp:
                    self.max_ulp = value
                    self.max_ulp_index = count + int(fi[j])

        local = np.flatnonzero(~ok)
        if local.size == 0:
            return
        absolute = local + count
        self.failures += int(local.size)

        # Bounding box without retaining every multidimensional coordinate.
        stride = 1
        lo, hi = [], []
        for dimension in reversed(self.shape):
            q = (absolute // stride) % dimension
            lo.append(int(q.min()))
            hi.append(int(q.max()))
            stride *= dimension
        lo = [v + o for v, o in zip(reversed(lo), self.offsets, strict=True)]
        hi = [v + o for v, o in zip(reversed(hi), self.offsets, strict=True)]
        if self.bounds_min is None:
            self.bounds_min, self.bounds_max = lo, hi
        else:
            self.bounds_min = [
                min(a, b) for a, b in zip(self.bounds_min, lo, strict=True)
            ]
            self.bounds_max = [
                max(a, b) for a, b in zip(self.bounds_max, hi, strict=True)
            ]

        # Vectorized segmentation of C-order consecutive failures.
        split = np.flatnonzero(np.diff(absolute) != 1) + 1
        starts = absolute[np.r_[0, split]].copy()
        ends = absolute[np.r_[split - 1, absolute.size - 1]]
        continuation = self.last is not None and int(starts[0]) == self.last + 1
        self.runs += int(starts.size) - int(continuation)
        if continuation:
            starts[0] = self.last_start
        lengths = ends - starts + 1
        j = int(np.argmax(lengths))
        longest = int(lengths[j])
        if longest > self.longest:
            self.longest = longest
            self.longest_start = int(starts[j])
        self.last, self.last_start = int(ends[-1]), int(starts[-1])

        remaining = self.sample_limit - len(self.samples)
        for j in local[: max(0, remaining)]:
            j = int(j)
            self.samples.append(
                {
                    "coordinate": self.coordinate(count + j),
                    "reference": _json_value(x[j]),
                    "candidate": _json_value(y[j]),
                }
            )

    def result(self):
        return {
            "logical_bit_sha256": {
                "reference": self.hash_a.hexdigest(),
                "candidate": self.hash_b.hexdigest(),
            },
            "failure_bounds_inclusive": None
            if self.bounds_min is None
            else {
                "min": self.bounds_min,
                "max": self.bounds_max,
            },
            "failed_elements": self.failures,
            "c_order_failure_runs": self.runs,
            "longest_c_order_failure_run": self.longest,
            "longest_c_order_failure_run_start": self.coordinate(self.longest_start),
            "first_failures": self.samples,
            "max_finite_ulp_distance": self.max_ulp,
            "first_max_finite_ulp_coordinate": self.coordinate(self.max_ulp_index),
        }
