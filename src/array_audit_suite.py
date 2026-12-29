"""Run named pointwise, balance and subspace checks from a local JSON policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from array_audit_report import emit, report_options
from array_audit_storage import Fingerprints

_FIELDS = {
    "pointwise": (
        "atol",
        "rtol",
        "equal_nan",
        "region",
        "failure_samples",
        "allow_mixed_float",
        "frontier",
    ),
    "balance": ("atol", "rtol", "weights", "per_slice"),
    "subspace": ("max_sin", "rank_rtol", "chunk_rows", "weights"),
}


def _unique_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate JSON key: " + k)
        out[k] = v
    return out


def _reject_constant(value):
    raise ValueError("invalid JSON numeric constant: " + value)


def _keys(obj, required, optional=()):
    if not isinstance(obj, dict):
        raise ValueError("expected an object in regression policy")
    extra = set(obj) - set(required) - set(optional)
    missing = set(required) - set(obj)
    if extra or missing:
        raise ValueError(
            f"policy keys: missing={sorted(missing)}, unexpected={sorted(extra)}"
        )


def _source(obj, root):
    _keys(obj, ("path",), ("dataset",))
    path = obj["path"]
    dataset = obj.get("dataset")
    if not isinstance(path, str) or not path or "\0" in path:
        raise ValueError("source path must be a nonempty local path")
    if dataset is not None and (
        not isinstance(dataset, str) or not dataset or "\0" in dataset
    ):
        raise ValueError("dataset must be a nonempty string without NUL characters")
    return root / Path(path), dataset


def _number(case, key, default=None):
    value = case.get(key, default)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be a finite nonnegative number")
    return value


def _options(case, mode):
    if mode == "subspace":
        threshold = _number(case, "max_sin")
        rank = _number(case, "rank_rtol", 1e-12)
        rows = case.get("chunk_rows", 4096)
        if threshold > 1 or not 0 < rank < 1:
            raise ValueError("max_sin must be in [0, 1] and rank_rtol in (0, 1)")
        if type(rows) is not int or rows <= 0:
            raise ValueError("chunk_rows must be a positive integer")
        return {"max_sin": threshold, "rank_rtol": rank, "chunk_rows": rows}

    opts = {key: _number(case, key, 0.0) for key in ("atol", "rtol")}
    if mode == "balance":
        if "per_slice" in case:
            axis = case["per_slice"]
            if type(axis) is not int or axis < 0:
                raise ValueError("per_slice must be a nonnegative axis number")
            opts["per_slice"] = axis
        return opts

    for key in ("equal_nan", "allow_mixed_float", "frontier"):
        if type(case.get(key, False)) is not bool:
            raise ValueError(f"{key} must be a boolean")
        opts[key] = case.get(key, False)
    samples = case.get("failure_samples", 8)
    if type(samples) is not int or not 0 <= samples <= 1000:
        raise ValueError("failure_samples must be 0–1000")
    region = case.get("region")
    if region is not None and (
        not isinstance(region, list)
        or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(v) is not int for v in pair)
            or pair[0] < 0
            or pair[0] >= pair[1]
            for pair in region
        )
    ):
        raise ValueError("region must contain nonempty integer [start,stop] pairs")
    return {**opts, "failure_samples": samples, "region": region}


def read_policy(path):
    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("policy exceeds 1 MiB")
    obj = json.loads(
        raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant
    )
    _keys(obj, ("version", "cases"))
    if type(obj["version"]) is not int or obj["version"] != 1:
        raise ValueError("unsupported policy version")
    cases = obj["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("policy must contain one or more cases")
    names = set()
    prepared = []
    root = path.resolve().parent
    for case in cases:
        mode = case.get("mode", "pointwise") if isinstance(case, dict) else None
        if not isinstance(mode, str) or mode not in _FIELDS:
            raise ValueError("expected a pointwise, balance or subspace case")
        _keys(
            case, ("name", "reference", "candidate"), ("mode", "units", *_FIELDS[mode])
        )
        name = case["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("case names must be nonempty and unique")
        names.add(name)
        units = case.get("units")
        if units is not None and not isinstance(units, str):
            raise ValueError("units must be a string")
        reference, rd = _source(case["reference"], root)
        candidate, cd = _source(case["candidate"], root)
        try:
            options = _options(case, mode)
            if "weights" in case:
                options["weights"], options["weights_dataset"] = _source(
                    case["weights"], root
                )
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"case {name!r}: {exc}") from exc
        options.update(reference_dataset=rd, candidate_dataset=cd)
        prepared.append((name, units, mode, reference, candidate, options))
    return hashlib.sha256(raw).hexdigest(), prepared


def audit_suite(path, *, chunk_elements=262144):
    """Run all cases, keeping compact receipts and hashing each container once."""
    from array_audit import VERSION, compare, compare_balance, compare_subspace

    if type(chunk_elements) is not int or chunk_elements <= 0:
        raise ValueError("chunk_elements must be a positive integer")
    methods = {
        "pointwise": compare,
        "balance": compare_balance,
        "subspace": compare_subspace,
    }
    digest, cases = read_policy(path)
    fingerprints = Fingerprints()
    results = []
    errors = 0
    for name, units, mode, a, b, kwargs in cases:
        if mode != "subspace":
            kwargs["chunk_elements"] = chunk_elements
        try:
            result = methods[mode](a, b, _fingerprints=fingerprints, **kwargs)
            results.append({"name": name, "units": units, "receipt": result})
        except (
            ValueError,
            OSError,
            TypeError,
            OverflowError,
            np.linalg.LinAlgError,
        ) as exc:
            errors += 1
            # Keep machine-local paths out of portable receipts.
            print(f"array-audit: case {name!r}: {exc}", file=sys.stderr)
            results.append(
                {"name": name, "units": units, "error": {"type": type(exc).__name__}}
            )
    passed = sum(int(x.get("receipt", {}).get("passed", False)) for x in results)
    return {
        "suite_schema_version": 1,
        "tool_version": VERSION,
        "policy_sha256": digest,
        "passed": passed == len(results),
        "passed_cases": passed,
        "failed_cases": len(results) - passed - errors,
        "error_cases": errors,
        "cases": results,
    }


def suite_main(argv=None):
    parser = argparse.ArgumentParser(prog="array-audit suite", description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--chunk-elements", type=int, default=262144)
    report_options(parser)
    args = parser.parse_args(argv)
    try:
        result = audit_suite(args.policy, chunk_elements=args.chunk_elements)
        return emit(result, args)
    except (ValueError, OSError, TypeError, OverflowError) as exc:
        print(f"array-audit suite: {exc}", file=sys.stderr)
        return 2
