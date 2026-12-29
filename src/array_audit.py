"""Reproducible, bounded-memory comparison of numeric arrays from local NPY, HDF5, Zarr and NetCDF stores."""

from __future__ import annotations

import argparse
import math
import sys
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import numpy as np

from array_audit_contracts import compare_balance as compare_balance
from array_audit_contracts import compare_subspace as compare_subspace
from array_audit_diagnostics import Diagnostics
from array_audit_frontier import Frontier
from array_audit_frontier import recheck as recheck
from array_audit_report import emit, report_options
from array_audit_storage import (
    Fingerprints,
    _c_order_slices,
    _open_source,
)
from array_audit_storage import fingerprint as fingerprint
from array_audit_storage import open_array as open_array
from array_audit_storage import snapshot_stamp as snapshot_stamp
from array_audit_suite import audit_suite as audit_suite
from array_audit_tolerance import certified_float_close

VERSION = "0.5.0"


def _paired_chunks(a, b, limit):
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        with np.nditer(
            [a, b],
            flags=["external_loop", "buffered", "zerosize_ok"],
            op_flags=[["readonly"], ["readonly"]],
            order="C",
            buffersize=limit,
        ) as iterator:
            yield from iterator
    else:
        for index in _c_order_slices(a.shape, limit):
            yield np.asarray(a[index]).reshape(-1), np.asarray(b[index]).reshape(-1)


class _RegionView:
    """Lazy unit-stride rectangular view in the common source index space."""

    def __init__(self, source, bounds):
        self.source = source
        self.bounds = bounds
        self.shape = tuple(hi - lo for lo, hi in bounds)
        self.dtype = source.dtype

    def __getitem__(self, index):
        adjusted = []
        for dim, part in enumerate(index):
            origin = self.bounds[dim][0]
            if isinstance(part, slice):
                lo, hi, step = part.indices(self.shape[dim])
                assert step == 1
                adjusted.append(slice(origin + lo, origin + hi))
            else:
                adjusted.append(origin + int(part))
        return self.source[tuple(adjusted)]


def _validate_region(region, shape):
    if not isinstance(region, (list, tuple)) or len(region) != len(shape):
        raise ValueError("region requires one [start, stop] pair per axis")
    result = []
    for bounds, size in zip(region, shape, strict=True):
        if (
            not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
            or any(type(x) is not int for x in bounds)
        ):
            raise ValueError("region bounds must be integer [start, stop] pairs")
        lo, hi = bounds
        if not 0 <= lo < hi <= size:
            raise ValueError("region bounds must be nonempty and inside the array")
        result.append((lo, hi))
    return tuple(result)


def _parse_region(value):
    try:
        return [[int(n) for n in pair.split(":")] for pair in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "region must be start:stop[,start:stop...]"
        ) from exc


def finite_float_or_none(x) -> float | None:
    val = float(x)
    return val if math.isfinite(val) else None


def compare(
    reference: Path,
    candidate: Path,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    equal_nan: bool = False,
    chunk_elements: int = 262144,
    reference_dataset=None,
    candidate_dataset=None,
    failure_samples: int = 8,
    region=None,
    allow_mixed_float: bool = False,
    frontier: bool = False,
    _fingerprints=None,
) -> dict:
    """Compare aligned arrays. Mixed real floating dtypes require explicit opt-in."""
    if type(frontier) is not bool:
        raise ValueError("frontier must be a boolean")
    if type(allow_mixed_float) is not bool or type(equal_nan) is not bool:
        raise ValueError("allow_mixed_float and equal_nan must be booleans")
    if _fingerprints is None:
        _fingerprints = Fingerprints()
    atol, rtol = float(atol), float(rtol)
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    if type(chunk_elements) is not int or chunk_elements <= 0:
        raise ValueError("chunk_elements must be a positive integer")
    if type(failure_samples) is not int or not 0 <= failure_samples <= 1000:
        raise ValueError("failure_samples must be an integer from 0 to 1000")
    with ExitStack() as stack:
        a, a_meta = _open_source(
            stack, reference, reference_dataset, fingerprints=_fingerprints
        )
        b, b_meta = _open_source(
            stack, candidate, candidate_dataset, fingerprints=_fingerprints
        )
        return _compare_open(
            a,
            b,
            a_meta,
            b_meta,
            atol,
            rtol,
            equal_nan,
            chunk_elements,
            failure_samples,
            region,
            allow_mixed_float,
            Frontier() if frontier else None,
        )


def _compare_open(
    a,
    b,
    a_meta,
    b_meta,
    atol,
    rtol,
    equal_nan,
    chunk_elements,
    failure_samples,
    region,
    allow_mixed_float,
    frontier,
):
    receipt = {
        "schema_version": 2,
        "tool_version": VERSION,
        "numpy_version": np.__version__,
        "floating_accumulator": {
            "mantissa_bits_excluding_implicit_bit": int(np.finfo(np.longdouble).nmant),
            "max_binary_exponent": int(np.finfo(np.longdouble).maxexp),
        },
        "reference": a_meta,
        "candidate": b_meta,
        "atol": atol,
        "rtol": rtol,
        "equal_nan": equal_nan,
        "failure_samples": failure_samples,
    }
    if allow_mixed_float:
        receipt["allow_mixed_float"] = True
    mixed = allow_mixed_float and a.dtype.kind == b.dtype.kind == "f"
    if a.shape != b.shape or (a.dtype.str != b.dtype.str and not mixed):
        receipt.update(
            passed=False,
            reason="shape_or_dtype_mismatch",
            statistics=None,
            diagnostics=None,
        )
        return receipt

    offsets = (0,) * len(a.shape)
    if region is not None:
        bounds = _validate_region(region, a.shape)
        a, b = _RegionView(a, bounds), _RegionView(b, bounds)
        offsets = tuple(lo for lo, _ in bounds)
        receipt["region"] = [list(pair) for pair in bounds]
        receipt["compared_shape"] = list(a.shape)
    diagnostics = Diagnostics(
        a.shape, a.dtype, failure_samples, offsets, candidate_dtype=b.dtype
    )
    count = exact = tolerant = finite = nan_pairs = inf_pairs = 0
    nonfinite_mismatch = undefined_relative = 0
    max_abs = 0
    max_rel = np.longdouble(0)
    rel_overflow = abs_overflow = False
    first_exact = first_tolerant = None
    floating = a.dtype.kind == "f"
    atol_fraction, rtol_fraction = Fraction(atol), Fraction(rtol)
    for x, y in _paired_chunks(a, b, chunk_elements):
        n = x.size
        if floating:
            fin = np.isfinite(x) & np.isfinite(y)
            both_nan = np.isnan(x) & np.isnan(y)
            same_inf = np.isinf(x) & np.isinf(y) & (x == y)
            eq = (x == y) | (both_nan & equal_nan)
            ok = eq.copy()
            finite += int(fin.sum())
            nan_pairs += int(both_nan.sum())
            inf_pairs += int(same_inf.sum())
            nonfinite_mismatch += int((~fin & ~eq).sum())
            # Exact finite pairs contribute zero error to every maximum.
            # Skip expensive arithmetic for the common regression-check case.
            indices = np.flatnonzero(fin & ~eq)
            if indices.size:
                # Widen float32/64 arithmetic where supported, without
                # changing equality semantics of original values.
                v = x[indices].astype(np.longdouble)
                w = y[indices].astype(np.longdouble)
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    d = np.abs(v - w)
                    local_abs = d.max()
                    abs_overflow |= not np.isfinite(local_abs)
                    max_abs = max(max_abs, local_abs)
                    undef = (v == 0) & (d != 0)
                    undefined_relative += int(undef.sum())
                    nz = v != 0
                    if nz.any():
                        ratios = d[nz] / np.abs(v[nz])
                        overflow_diff = ~np.isfinite(d[nz])
                        if overflow_diff.any():
                            # Dividing first avoids overflow of a
                            # representable relative error (e.g. 2).
                            ratios[overflow_diff] = np.abs(
                                1 - w[nz][overflow_diff] / v[nz][overflow_diff]
                            )
                        rel_overflow |= not np.isfinite(ratios).all()
                        finite_ratios = ratios[np.isfinite(ratios)]
                        if finite_ratios.size:
                            max_rel = max(max_rel, finite_ratios.max())
                ok[indices] = certified_float_close(x[indices], y[indices], atol, rtol)
        else:
            # Exact integer differences, including opposite int64 limits
            # and uint64 values indistinguishable as float64.
            eq = x == y
            ok = eq.copy()
            finite += n
            indices = np.flatnonzero(~eq)
            for j in indices:
                ref, cand = int(x[j]), int(y[j])
                d = abs(cand - ref)
                max_abs = max(max_abs, d)
                if ref:
                    max_rel = max(max_rel, np.longdouble(d) / np.longdouble(abs(ref)))
                elif d:
                    undefined_relative += 1
                ok[j] = d <= atol_fraction + rtol_fraction * abs(ref)
        if frontier is not None:
            frontier.update(x, y, indices, count)
        exact += int(eq.sum())
        tolerant += int(ok.sum())
        if first_exact is None and not eq.all():
            first_exact = count + int(np.flatnonzero(~eq)[0])
        if first_tolerant is None and not ok.all():
            first_tolerant = count + int(np.flatnonzero(~ok)[0])
        diagnostics.update(x, y, ok, count, fin if floating else None, eq)
        count += n

    def unravel(index):
        return (
            None
            if index is None
            else [
                int(i) + o
                for i, o in zip(np.unravel_index(index, a.shape), offsets, strict=True)
            ]
        )

    # JSON has no standard numeric Infinity/NaN. Null is accompanied by
    # a reason flag/count so it cannot be confused with a zero error.
    abs_value = finite_float_or_none(max_abs) if floating else int(max_abs)
    rel_value = (
        None if undefined_relative or rel_overflow else finite_float_or_none(max_rel)
    )
    receipt.update(
        passed=(tolerant == count),
        reason="compared",
        diagnostics=diagnostics.result(),
        statistics={
            "elements": count,
            "exact_matches": exact,
            "tolerance_matches": tolerant,
            "finite_pairs": finite,
            "nan_pairs": nan_pairs,
            "same_sign_inf_pairs": inf_pairs,
            "nonfinite_mismatches": nonfinite_mismatch,
            "first_exact_mismatch": None
            if first_exact is None
            else [int(i) for i in unravel(first_exact)],
            "first_tolerance_mismatch": None
            if first_tolerant is None
            else [int(i) for i in unravel(first_tolerant)],
            "max_absolute_error": abs_value if finite else None,
            "max_absolute_error_overflow": bool(
                abs_overflow or (floating and finite and abs_value is None)
            ),
            "max_reference_relative_error": rel_value if finite else None,
            "relative_error_overflow": bool(
                rel_overflow
                or (finite and not undefined_relative and rel_value is None)
            ),
            "zero_reference_nonzero_candidate": undefined_relative,
        },
    )
    if frontier is not None:
        receipt["frontier"] = frontier.result(receipt, unravel)
    return receipt


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "recheck":
        from array_audit_frontier import recheck_main

        return recheck_main(argv[1:])
    if argv and argv[0] == "demo":
        from array_audit_demo import demo_main

        return demo_main(argv[1:])
    if argv and argv[0] in ("subspace", "balance"):
        from array_audit_contracts import contract_main

        return contract_main(argv[0], argv[1:])
    if argv and argv[0] == "suite":
        from array_audit_suite import suite_main

        return suite_main(argv[1:])
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Other commands (use --help after the command)
  demo       Reproduce hidden regressions on synthetic data
  recheck    Query new tolerances using a saved frontier, without the arrays
  balance    Compare exact sums or weighted integrals, optionally per slice
  subspace   Measure principal angles between invariant spaces
  suite      Run a JSON policy with any combination of checks

Exit codes    0 pass    1 regression    2 invalid input or execution error""",
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--reference-dataset",
        help="internal HDF5/Zarr dataset or NetCDF raw variable path",
    )
    parser.add_argument(
        "--candidate-dataset",
        help="internal HDF5/Zarr dataset or NetCDF raw variable path",
    )
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument(
        "--atol", type=float, default=0.0, help="absolute tolerance (default 0)"
    )
    parser.add_argument(
        "--rtol", type=float, default=0.0, help="relative to the reference (default 0)"
    )
    parser.add_argument("--equal-nan", action="store_true")
    parser.add_argument(
        "--allow-mixed-float",
        action="store_true",
        help="allow different real floating dtypes, preserving stored values",
    )
    parser.add_argument(
        "--region",
        type=_parse_region,
        help="compare a shared region, one start:stop per axis",
    )
    parser.add_argument(
        "--failure-samples",
        type=int,
        default=8,
        help="include at most 0–1000 failing coordinates and values",
    )
    parser.add_argument("--chunk-elements", type=int, default=262144)
    parser.add_argument(
        "--frontier",
        action="store_true",
        help="retain the exact tolerance frontier for offline rechecks",
    )
    report_options(parser, html=True)
    args = parser.parse_args(argv)
    try:
        result = compare(
            args.reference,
            args.candidate,
            atol=args.atol,
            rtol=args.rtol,
            equal_nan=args.equal_nan,
            allow_mixed_float=args.allow_mixed_float,
            frontier=args.frontier or args.format == "html",
            chunk_elements=args.chunk_elements,
            reference_dataset=args.reference_dataset,
            candidate_dataset=args.candidate_dataset,
            failure_samples=args.failure_samples,
            region=args.region,
        )
        return emit(result, args)
    except (ValueError, OSError, TypeError, OverflowError) as exc:
        print(f"array-audit: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
