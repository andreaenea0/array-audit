"""Out-of-core, basis-invariant regression of equal-dimensional subspaces."""

from __future__ import annotations

import math

import numpy as np


def _scale_pow2(x, exponent):
    # Scaling by a power of two avoids an overflowing reciprocal for subnormals.
    with np.errstate(under="ignore"):
        if np.iscomplexobj(x):
            out = np.empty_like(x)
            out.real = np.ldexp(x.real, exponent)
            out.imag = np.ldexp(x.imag, exponent)
            return out
        return np.ldexp(x, exponent)


def _block_exponent(x, row_exponents):
    if not np.isfinite(x).all():
        raise ValueError("subspace inputs must be finite")
    if row_exponents is not None:
        # A bound for the scaled row, without ever forming sqrt(w) * x
        # at its original magnitude. Ignore zero rows even at huge weights.
        peaks = np.max(np.abs(x.real), axis=1)
        if np.iscomplexobj(x):
            peaks = np.maximum(peaks, np.max(np.abs(x.imag), axis=1))
        active = peaks != 0
        if not active.any():
            return None
        exponents = np.frexp(peaks)[1] + row_exponents
        return int(exponents[active].max())
    largest = float(np.max(np.abs(x.real), initial=0.0))
    if np.iscomplexobj(x):
        largest = max(largest, float(np.max(np.abs(x.imag), initial=0.0)))
    return math.frexp(largest)[1] if largest else None


def _working_dtype(a, b):
    dtypes = (np.dtype(a.dtype), np.dtype(b.dtype))
    if any(
        not (
            d.kind == "f"
            and d.itemsize in (2, 4, 8)
            or d.kind == "c"
            and d.itemsize in (8, 16)
        )
        for d in dtypes
    ):
        raise ValueError(
            "subspace inputs must use IEEE real or complex floating dtypes"
        )
    return np.dtype("complex128" if any(d.kind == "c" for d in dtypes) else "float64")


def subspace_metrics(
    a, b, *, chunk_rows=4096, max_sin=1e-6, rank_rtol=1e-12, weights=None
):
    """Measure principal angles with an optional positive diagonal row metric.

    Sequential joint tall-skinny QR compresses [A B] into a small R. The
    same left isometry acts on both operands, preserving principal angles.
    Independent, changing power-of-two scalings protect very different
    operand magnitudes; scaling whole operands preserves their subspaces.
    Work buffers scale as O((chunk_rows + k) * k), not ambient dimension N.
    Metrics and rank decisions are floating-point estimates, not certificates.
    """
    if tuple(a.shape) != tuple(b.shape) or len(a.shape) != 2:
        raise ValueError("subspace inputs must have equal two-dimensional shape")
    n, k = map(int, a.shape)
    if not 1 <= k <= n:
        raise ValueError("subspace inputs must have 1 <= columns <= rows")
    if type(chunk_rows) is not int or chunk_rows <= 0:
        raise ValueError("chunk_rows must be a positive integer")
    max_sin, rank_rtol = float(max_sin), float(rank_rtol)
    if not math.isfinite(max_sin) or not 0 <= max_sin <= 1:
        raise ValueError("max_sin must be finite and in [0, 1]")
    if not math.isfinite(rank_rtol) or not 0 < rank_rtol < 1:
        raise ValueError("rank_rtol must be finite and in (0, 1)")
    if weights is not None:
        wd = np.dtype(weights.dtype)
        if tuple(weights.shape) != (n,) or wd.kind not in "biuf" or wd.itemsize > 8:
            raise ValueError("subspace weights must be a real vector of length N")
    dtype = _working_dtype(a, b)
    r = np.empty((0, 2 * k), dtype=dtype)
    exponents = [None, None]
    for lo in range(0, n, chunk_rows):
        hi = min(n, lo + chunk_rows)
        row_exponents = None
        if weights is not None:
            w = np.asarray(weights[lo:hi], dtype=np.float64)
            if w.shape != (hi - lo,) or not np.isfinite(w).all() or (w <= 0).any():
                raise ValueError(
                    "subspace weights must be finite and strictly positive"
                )
            row_factors, row_exponents = np.frexp(np.sqrt(w))
        blocks = []
        for j, source in enumerate((a, b)):
            x = np.asarray(source[lo:hi, :], dtype=dtype)
            if x.shape != (hi - lo, k):
                raise ValueError("array reader returned an unexpected block shape")
            exponent = _block_exponent(x, row_exponents)
            old = exponents[j]
            if exponent is not None and (old is None or exponent > old):
                if old is not None:
                    r[:, j * k : (j + 1) * k] = _scale_pow2(
                        r[:, j * k : (j + 1) * k], old - exponent
                    )
                exponents[j] = exponent
            offset = exponents[j] or 0
            if row_exponents is None:
                blocks.append(_scale_pow2(x, -offset))
            else:
                scaled = _scale_pow2(x, row_exponents[:, None] - offset)
                with np.errstate(under="ignore"):
                    blocks.append(scaled * row_factors[:, None])
        block = np.concatenate(blocks, axis=1)
        r = np.linalg.qr(np.concatenate((r, block), axis=0), mode="r")
        if not np.isfinite(r).all():
            raise ValueError("nonfinite joint QR factor")
    qa, sa, _ = np.linalg.svd(r[:, :k], full_matrices=False)
    qb, sb, _ = np.linalg.svd(r[:, k:], full_matrices=False)
    ra = sa / sa[0] if sa[0] else np.zeros_like(sa)
    rb = sb / sb[0] if sb[0] else np.zeros_like(sb)
    ranks = [int(np.count_nonzero(s > rank_rtol)) for s in (ra, rb)]
    out = {
        "method": "joint_sequential_tsqr_svd_v1",
        "shape": [n, k],
        "chunk_rows": chunk_rows,
        "working_dtype": dtype.name,
        "max_sin_threshold": max_sin,
        "rank_rtol": rank_rtol,
        "reference_rank": ranks[0],
        "candidate_rank": ranks[1],
        "reference_relative_smallest_singular_value": float(ra[-1]),
        "candidate_relative_smallest_singular_value": float(rb[-1]),
        "numerical_guarantee": "floating_point_estimate_not_certified",
    }
    if weights is not None:
        out["inner_product"] = "positive_diagonal"
    if ranks != [k, k]:
        out.update(
            passed=False,
            reason="rank_deficient_or_ill_conditioned",
            principal_sines=None,
            principal_angles_radians=None,
            max_sin=None,
            projector_frobenius_distance=None,
        )
        return out
    cross = qa.conj().T @ qb
    # Direct residual avoids cancellation in sqrt(1 - cos(theta)**2).
    residual = qb - qa @ cross
    sines = np.clip(np.linalg.svd(residual, compute_uv=False), 0.0, 1.0)
    cosines = np.clip(np.linalg.svd(cross, compute_uv=False)[::-1], 0.0, 1.0)
    angles = np.arctan2(sines, cosines)
    largest = float(sines[0])
    out.update(
        passed=bool(largest <= max_sin),
        reason="compared",
        principal_sines=sines.tolist(),
        principal_angles_radians=angles.tolist(),
        max_sin=largest,
        projector_frobenius_distance=float(np.sqrt(2.0) * np.linalg.norm(sines)),
    )
    return out
