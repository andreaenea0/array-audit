"""Scientific comparison modes for local arrays, with input provenance."""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .report import emit, report_options
from .storage import ArraySource, Fingerprints, _open_source


def _contract(
    reference,
    candidate,
    mode,
    reference_dataset,
    candidate_dataset,
    fingerprints,
    *,
    weights=None,
    weights_dataset=None,
    **policy,
):
    from .version import VERSION

    if weights_dataset is not None and weights is None:
        raise ValueError("weights_dataset requires weights")
    if fingerprints is None:
        fingerprints = Fingerprints()
    with ExitStack() as stack:
        sources = {}

        def read(role, path, dataset):
            array, sources[role] = _open_source(
                stack,
                path,
                dataset,
                allow_complex=mode == "subspace" and role != "weights",
                fingerprints=fingerprints,
            )
            return array

        a = read("reference", reference, reference_dataset)
        b = read("candidate", candidate, candidate_dataset)
        w = None if weights is None else read("weights", weights, weights_dataset)
        if mode == "subspace":
            from .subspace import subspace_metrics

            metrics = subspace_metrics(a, b, weights=w, **policy)
        elif mode == "balance":
            from .balance import balance_metrics

            metrics = balance_metrics(a, b, weights=w, **policy)
        else:
            raise ValueError(f"unknown comparison mode: {mode}")
        return {
            "schema_version": 2 if weights is not None or "per_slice" in policy else 1,
            "tool_version": VERSION,
            "numpy_version": np.__version__,
            "mode": mode,
            **sources,
            "policy": policy,
            **metrics,
        }


def compare_subspace(
    reference: ArraySource,
    candidate: ArraySource,
    *,
    max_sin,
    rank_rtol=1e-12,
    chunk_rows=4096,
    weights: ArraySource | None = None,
    weights_dataset=None,
    reference_dataset=None,
    candidate_dataset=None,
    _fingerprints=None,
):
    """Compare column spaces in a Euclidean or positive diagonal metric."""
    return _contract(
        reference,
        candidate,
        "subspace",
        reference_dataset,
        candidate_dataset,
        _fingerprints,
        weights=weights,
        weights_dataset=weights_dataset,
        max_sin=float(max_sin),
        rank_rtol=float(rank_rtol),
        chunk_rows=chunk_rows,
    )


def compare_balance(
    reference: ArraySource,
    candidate: ArraySource,
    *,
    atol=0.0,
    rtol=0.0,
    chunk_elements=262144,
    weights: ArraySource | None = None,
    weights_dataset=None,
    per_slice=None,
    reference_dataset=None,
    candidate_dataset=None,
    _fingerprints=None,
):
    """Compare exact totals with optional cell weights and per-axis checks."""
    return _contract(
        reference,
        candidate,
        "balance",
        reference_dataset,
        candidate_dataset,
        _fingerprints,
        weights=weights,
        weights_dataset=weights_dataset,
        atol=float(atol),
        rtol=float(rtol),
        **({} if per_slice is None else {"per_slice": per_slice}),
        chunk_elements=chunk_elements,
    )


def contract_main(mode, argv):
    parser = argparse.ArgumentParser(
        prog=f"array-audit {mode}",
        description=(
            "Compare subspaces in a Euclidean or positive diagonal metric."
            if mode == "subspace"
            else "Compare exact sums or weighted integrals, globally or slice by slice."
        ),
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference-dataset")
    parser.add_argument("--candidate-dataset")
    parser.add_argument(
        "--weights",
        type=Path,
        help="positive diagonal metric (one weight per row)"
        if mode == "subspace"
        else "shared nonnegative volumes or quadrature weights",
    )
    parser.add_argument(
        "--weights-dataset", help="internal path in the weights container"
    )
    if mode == "subspace":
        parser.add_argument(
            "--max-sin",
            type=float,
            required=True,
            help="maximum allowed sine of a principal angle",
        )
        parser.add_argument("--rank-rtol", type=float, default=1e-12)
        parser.add_argument("--chunk-rows", type=int, default=4096)
        func = compare_subspace
    else:
        parser.add_argument("--atol", type=float, default=0.0)
        parser.add_argument("--rtol", type=float, default=0.0)
        parser.add_argument("--chunk-elements", type=int, default=262144)
        parser.add_argument(
            "--per-slice",
            type=int,
            metavar="AXIS",
            help="test each index along this axis independently (e.g. 0 for time)",
        )
        func = compare_balance
    report_options(parser)
    args = parser.parse_args(argv)
    options = {k: v for k, v in vars(args).items() if k not in ("format", "summary")}
    try:
        result = func(**options)
        return emit(result, args)
    except (
        ValueError,
        OSError,
        TypeError,
        OverflowError,
        np.linalg.LinAlgError,
    ) as exc:
        print(f"array-audit {mode}: {exc}", file=sys.stderr)
        return 2
