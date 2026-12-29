"""Scientific comparison modes for local arrays, with input provenance."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def _contract(
    reference, candidate, mode, reference_dataset, candidate_dataset, **policy
):
    from array_audit import VERSION, _open_source

    with ExitStack() as stack:
        a, ad, astamp, arestamp, ameta = _open_source(
            stack, reference, reference_dataset, allow_complex=mode == "subspace"
        )
        b, bd, bstamp, brestamp, bmeta = _open_source(
            stack, candidate, candidate_dataset, allow_complex=mode == "subspace"
        )
        if mode == "subspace":
            from array_audit_subspace import subspace_metrics

            metrics = subspace_metrics(a, b, **policy)
        elif mode == "balance":
            from array_audit_balance import balance_metrics

            metrics = balance_metrics(a, b, **policy)
        else:
            raise ValueError(f"unknown comparison mode: {mode}")
        if arestamp() != astamp or brestamp() != bstamp:
            raise ValueError("input changed during comparison")
        return {
            "schema_version": 1,
            "tool_version": VERSION,
            "numpy_version": np.__version__,
            "mode": mode,
            "reference": {
                "sha256": ad,
                "shape": list(a.shape),
                "dtype": a.dtype.str,
                **ameta,
            },
            "candidate": {
                "sha256": bd,
                "shape": list(b.shape),
                "dtype": b.dtype.str,
                **bmeta,
            },
            "policy": policy,
            **metrics,
        }


def compare_subspace(
    reference,
    candidate,
    *,
    max_sin,
    rank_rtol=1e-12,
    chunk_rows=4096,
    reference_dataset=None,
    candidate_dataset=None,
):
    """Compare equal-dimensional column spaces in a common Euclidean basis."""
    return _contract(
        reference,
        candidate,
        "subspace",
        reference_dataset,
        candidate_dataset,
        max_sin=max_sin,
        rank_rtol=rank_rtol,
        chunk_rows=chunk_rows,
    )


def compare_balance(
    reference,
    candidate,
    *,
    atol=0.0,
    rtol=0.0,
    chunk_elements=262144,
    reference_dataset=None,
    candidate_dataset=None,
):
    """Compare exact mathematical sums on a shared unweighted index space."""
    return _contract(
        reference,
        candidate,
        "balance",
        reference_dataset,
        candidate_dataset,
        atol=atol,
        rtol=rtol,
        chunk_elements=chunk_elements,
    )


def contract_main(mode, argv):
    parser = argparse.ArgumentParser(
        prog=f"array-audit {mode}",
        description=(
            "Compare equal-dimensional subspaces in a common Euclidean row basis."
            if mode == "subspace"
            else "Compare exact sums of finite real stored values."
        ),
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference-dataset")
    parser.add_argument("--candidate-dataset")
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
        func = compare_balance
    try:
        result = func(**vars(parser.parse_args(argv)))
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return 0 if result["passed"] else 1
    except (
        ValueError,
        OSError,
        TypeError,
        OverflowError,
        np.linalg.LinAlgError,
    ) as exc:
        print(f"array-audit {mode}: {exc}", file=sys.stderr)
        return 2
