"""Find every cell that loses a previously passing tolerance pair."""

from __future__ import annotations

import math
import os
import tempfile
from bisect import bisect_right
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np

from .diagnostics import Diagnostics
from .dominance import _domain
from .frontier import _point, checked_points
from .pointwise import _paired_chunks, _RegionView, _validate_region
from .storage import ArraySource, Fingerprints, _open_source
from .version import VERSION

_UNIT = 1 << 1074


def _bounds(q):
    """Enclose a nonnegative rational in adjacent binary64 numbers."""
    try:
        f = float(q)
    except OverflowError:
        f = math.inf
    return (
        math.nextafter(f, 0) if f > q else f,
        math.nextafter(f, math.inf) if f < q else f,
    )


class _Ceiling:
    """Minimum allowance over all policies that the whole baseline passes.

    At magnitude x this is the concave polygon through the baseline witnesses,
    starting at x=0 and continuing horizontally after its last vertex. Every
    edge supplies a passing (intercept, slope) and a certificate of any loss.
    """

    def __init__(self, points):
        vertices = [p for p, _ in points]
        if not vertices or vertices[0].x:
            vertices.insert(0, _point(0, 0, -1))
        self.knots = [p.x for p in vertices]
        self.xs = np.array([abs(p.reference) for p in vertices], dtype=np.float64)
        self.edges = []
        for i, p in enumerate(vertices):
            r = Fraction(0)
            if i + 1 < len(vertices):
                q = vertices[i + 1]
                r = Fraction(q.d - p.d, q.x - p.x)
            self.edges.append(((p.d - r * p.x) / _UNIT, r))
        self.low, self.high = np.array(
            [[_bounds(t), _bounds(r)] for t, r in self.edges]
        ).T

    def _edge(self, p):
        return self.edges[bisect_right(self.knots, p.x) - 1]

    def _fails(self, p):
        t, r = self._edge(p)
        return p.d > t * _UNIT + r * p.x

    def certificate(self, sample):
        p = _point(sample["reference"], sample["candidate"], 0)
        t, r = self._edge(p)
        return {
            "atol": str(t),
            "rtol": str(r),
            "excess": str((p.d - r * p.x) / _UNIT - t),
        }

    def classify(self, a, b):
        """Inputs are unequal finite values. Never round an admission decision."""
        if self.edges == [(0, 0)]:
            return np.ones(a.size, dtype=bool)
        if a.dtype.kind != "f":
            return np.fromiter(
                (
                    self._fails(_point(int(x), int(y), 0))
                    for x, y in zip(a, b, strict=True)
                ),
                dtype=bool,
                count=a.size,
            )

        a, b = a.astype(np.float64, copy=False), b.astype(np.float64, copy=False)
        x = np.abs(a)
        j = np.searchsorted(self.xs, x, side="right") - 1
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            d = np.abs(b - a)
            lo = np.maximum(0, np.nextafter(self.low[1, j] * x, -np.inf))
            hi = np.nextafter(self.high[1, j] * x, np.inf)
            lo = np.nextafter(self.low[0, j] + lo, -np.inf)
            hi = np.nextafter(self.high[0, j] + hi, np.inf)
            lost = np.nextafter(d, -np.inf) > hi
            safe = np.nextafter(d, np.inf) <= lo

            # Exact subtraction on a constant tail is common for uniform shifts.
            nearby = (np.signbit(a) == np.signbit(b)) & (
                np.maximum(x, np.abs(b)) <= 2 * np.minimum(x, np.abs(b))
            )
            safe |= (
                (j == len(self.edges) - 1)
                & (nearby | (a == 0) | (b == 0))
                & (d <= self.low[0, -1])
            )
        for i in np.flatnonzero(~(lost | safe)):
            lost[i] = self._fails(_point(float(a[i]), float(b[i]), 0))
        return lost


@contextmanager
def _mask_file(destination):
    """Link the complete NPY into place only after all source checks succeed."""
    if destination is None:
        yield None
        return
    path = Path(destination)
    if path.suffix.lower() != ".npy":
        raise ValueError("mask path must end in .npy")
    if path.exists():
        raise FileExistsError(f"mask already exists: {path}")
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def locate(
    baseline: dict,
    reference: ArraySource,
    candidate: ArraySource,
    *,
    reference_dataset=None,
    candidate_dataset=None,
    chunk_elements: int = 262144,
    failure_samples: int = 8,
    return_mask: bool = False,
    mask_path=None,
    _view=None,
):
    """Map all losses against a saved baseline, without the old candidate.

    Return a summary, or (summary, boolean ndarray) with return_mask=True.
    mask_path streams a new .npy file without retaining a full mask in memory.
    True means the cell violates at least one tolerance pair that passed the
    entire baseline. The mask covers the saved region in local coordinates.
    """
    ceiling = _Ceiling(checked_points(baseline))
    digest, shape, region, equal_nan, mixed = _domain(baseline)
    if type(return_mask) is not bool:
        raise ValueError("return_mask must be a boolean")
    if type(chunk_elements) is not int or chunk_elements <= 0:
        raise ValueError("chunk_elements must be a positive integer")
    if type(failure_samples) is not int or not 0 <= failure_samples <= 1000:
        raise ValueError("failure_samples must be an integer from 0 to 1000")
    if mask_path is not None:
        destination = Path(mask_path).resolve()
        for source in (reference, candidate):
            if not isinstance(source, np.ndarray):
                path = Path(source)
                if path.is_dir() and destination.is_relative_to(path.resolve()):
                    raise ValueError("write the mask outside the input store")
    cache = Fingerprints()
    with _mask_file(mask_path) as writer, ExitStack() as stack:
        a, ref = _open_source(stack, reference, reference_dataset, fingerprints=cache)
        b, trial = _open_source(stack, candidate, candidate_dataset, fingerprints=cache)
        if list(a.shape) != shape or a.shape != b.shape:
            raise ValueError("locate requires the original shape for both inputs")
        if a.dtype.str != b.dtype.str and not (
            mixed and a.dtype.kind == b.dtype.kind == "f"
        ):
            raise ValueError(
                "locate requires compatible dtypes under the baseline policy"
            )
        offsets = None
        if region is not None:
            bounds = _validate_region(region, a.shape)
            a, b = _RegionView(a, bounds), _RegionView(b, bounds)
            offsets = tuple(lo for lo, _ in bounds)
        if _view is not None:
            _view.start(a.shape, a.dtype)
        if writer is not None:
            np.lib.format.write_array_header_2_0(
                writer,
                dict(descr=np.dtype(bool).str, fortran_order=False, shape=a.shape),
            )
        mask = np.empty(a.shape, dtype=bool) if return_mask else None
        diagnostics = Diagnostics(
            a.shape, a.dtype, failure_samples, offsets, candidate_dtype=b.dtype
        )
        count = 0
        for x, y in _paired_chunks(a, b, chunk_elements):
            equal = x == y
            finite = None
            if x.dtype.kind == "f":
                finite = np.isfinite(x) & np.isfinite(y)
                if equal_nan:
                    equal |= np.isnan(x) & np.isnan(y)
                if not (equal | finite).all():
                    raise ValueError(
                        "resolve nonfinite mismatches before locating regressions"
                    )
            changed = ~equal
            lost = np.zeros(x.size, dtype=bool)
            if changed.any():
                lost[changed] = ceiling.classify(x[changed], y[changed])
            if _view is not None:
                _view.update(count, x, y, lost)
            diagnostics.update(x, y, ~lost, count, finite, equal)
            if mask is not None:
                mask.flat[count : count + x.size] = lost
            if writer is not None:
                writer.write(lost.tobytes())
            count += x.size
        stats = diagnostics.result()
        if stats["logical_bit_sha256"]["reference"] != digest:
            raise ValueError(
                "locate requires the same logical reference as the baseline"
            )
        for sample in stats["first_failures"]:
            sample["certificate"] = ceiling.certificate(sample)
        result = {
            "schema_version": 1,
            "tool_version": VERSION,
            "mode": "locate",
            "domain": "nonnegative_real_tolerances",
            "reason": "compared",
            "reference": ref,
            "candidate": trial,
            "baseline_frontier_sha256": baseline["frontier"]["sha256"],
            "region": region,
            "compared_shape": list(a.shape),
            "elements": count,
            "regressed_elements": diagnostics.failures,
            "passed": diagnostics.failures == 0,
            "diagnostics": stats,
        }
    return (result, mask) if return_mask else result
