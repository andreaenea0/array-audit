"""A bounded, offline view of the exact 2-D regression mask."""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from importlib.resources import files

import numpy as np

from ..frontier import _point, checked_points
from ..localization import _UNIT, _Ceiling, locate
from . import _span

MAX_CELLS = 16_384


class _Map:
    """Collect all losses and a small regular sample for background contours."""

    def start(self, shape, dtype):
        if len(shape) != 2 or not all(shape):
            raise ValueError(
                "the HTML map needs a nonempty 2-D field, use --mask for other shapes"
            )
        self.width = shape[1]
        self.floating = dtype.kind == "f"
        rows, cols = (np.linspace(0, n - 1, min(n, 129), dtype=np.int64) for n in shape)
        self.indices = (rows[:, None] * self.width + cols).ravel()
        self.grid = np.empty((rows.size, cols.size), dtype=float)
        self.cells = []

    def update(self, offset, x, y, lost):
        start, stop = self.indices.searchsorted([offset, offset + x.size])
        self.grid.flat[start:stop] = x[self.indices[start:stop] - offset]
        indices = np.flatnonzero(lost)
        if len(self.cells) + indices.size > MAX_CELLS:
            raise ValueError(
                f"HTML supports up to {MAX_CELLS:,} affected cells, use --mask without HTML"
            )
        cast = float if self.floating else int
        for i in indices:
            self.cells.append(
                (*divmod(offset + int(i), self.width), cast(x[i]), cast(y[i]))
            )

    def context(self):
        # Quantization only affects the contour lines, never decisions or counts.
        grid = self.grid
        finite = np.isfinite(grid)
        scale = np.abs(grid[finite]).max(initial=0.0)
        if scale:
            grid[finite] /= scale
        grid[~finite] = -2
        return np.rint(1024 * grid).astype(np.int16).tolist()

    def data(self, result, baseline, membrane):
        points = checked_points(baseline)
        ceiling = _Ceiling(points)
        values = [_point(x, y, 0) for _, _, x, y in self.cells]
        # Center the slider on the edge that separates the first loss.
        slope = ceiling._edge(values[0])[1] if values else Fraction(0)
        span = _span(2 * slope)
        if not slope and points:
            span = _span(max((Fraction(p.d, p.x) for p, _ in points if p.x), default=1))
        if membrane:
            span = 0.001
        # A difference across opposite signs may exceed binary64. Scale only
        # the vertical tick labels, leaving integer residuals unchanged.
        ymax = Fraction(max((v.d for v in values), default=0), _UNIT)
        scale = 2 if ymax > sys.float_info.max else 1
        region = result["region"]
        return {
            "shape": result["compared_shape"],
            "offsets": [lo for lo, _ in region] if region else [0, 0],
            "cells": [(i, j, str(x), str(y)) for i, j, x, y in self.cells],
            "floating": self.floating,
            "context": self.context(),
            "points": [{"x": hex(p.x), "d": hex(p.d)} for p, _ in points],
            "xs": _span(Fraction(max((v.x for v in values), default=0), _UNIT)),
            "ys": _span(ymax / scale),
            "yscale": scale,
            "span": span,
            "membrane": membrane,
            "restored": [str(float(np.float16(x))) for _, _, x, _ in self.cells]
            if membrane
            else None,
            "baseline": result["baseline_frontier_sha256"],
            "hashes": result["diagnostics"]["logical_bit_sha256"],
        }


def render_location(baseline, reference, candidate, *, membrane=False, **kwargs):
    """Return a locate receipt and a self-contained HTML map for a 2-D field."""
    view = _Map()
    result = locate(baseline, reference, candidate, _view=view, **kwargs)
    data = view.data(result, baseline, membrane)
    encoded = json.dumps(
        data, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    root = files(__package__)
    template = root.joinpath("location.html").read_text(encoding="utf-8")
    script = "\n".join(
        root.joinpath(name).read_text(encoding="utf-8")
        for name in ("arithmetic.js", "location.js")
    )
    page = template.replace("@@SCRIPT@@", script).replace("@@DATA@@", encoded)
    return result, page.rstrip()
