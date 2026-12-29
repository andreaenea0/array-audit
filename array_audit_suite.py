"""Portable declarative regression contracts with named fields and regions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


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
    if not (dataset is None or isinstance(dataset, str)):
        raise ValueError("dataset must be a string")
    return root / Path(path), dataset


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
    for case in cases:
        _keys(
            case,
            ("name", "reference", "candidate"),
            ("atol", "rtol", "equal_nan", "region", "units", "failure_samples"),
        )
        name = case["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("case names must be nonempty and unique")
        names.add(name)
        reference, rd = _source(case["reference"], path.resolve().parent)
        candidate, cd = _source(case["candidate"], path.resolve().parent)
        atol, rtol = case.get("atol", 0.0), case.get("rtol", 0.0)
        if any(
            type(t) not in (int, float) or not math.isfinite(t) or t < 0
            for t in (atol, rtol)
        ):
            raise ValueError("case tolerances must be finite nonnegative numbers")
        equal_nan = case.get("equal_nan", False)
        if type(equal_nan) is not bool:
            raise ValueError("equal_nan must be a boolean")
        units = case.get("units")
        if units is not None and not isinstance(units, str):
            raise ValueError("units must be a string")
        samples = case.get("failure_samples", 8)
        if type(samples) is not int or not 0 <= samples <= 1000:
            raise ValueError("failure_samples must be 0–1000")
        region = case.get("region")
        if region is not None and (
            not isinstance(region, list)
            or any(
                not isinstance(p, list)
                or len(p) != 2
                or any(type(v) is not int for v in p)
                or p[0] < 0
                or p[0] >= p[1]
                for p in region
            )
        ):
            raise ValueError("region must contain nonempty integer [start,stop] pairs")
        prepared.append(
            (
                name,
                units,
                reference,
                candidate,
                dict(
                    reference_dataset=rd,
                    candidate_dataset=cd,
                    atol=atol,
                    rtol=rtol,
                    equal_nan=equal_nan,
                    failure_samples=samples,
                    region=region,
                ),
            )
        )
    return hashlib.sha256(raw).hexdigest(), prepared


def audit_suite(path, *, chunk_elements=262144):
    """Run a local JSON contract; keep only compact receipts, not source arrays."""
    from array_audit import VERSION, compare

    digest, cases = read_policy(path)
    results = []
    errors = 0
    for name, units, a, b, kwargs in cases:
        try:
            result = compare(a, b, chunk_elements=chunk_elements, **kwargs)
            results.append({"name": name, "units": units, "receipt": result})
        except (ValueError, OSError, TypeError, OverflowError) as exc:
            errors += 1
            # The stderr message helps the operator without embedding local paths
            # in reproducibility receipts.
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
    args = parser.parse_args(argv)
    try:
        if args.chunk_elements <= 0:
            raise ValueError("chunk_elements must be positive")
        result = audit_suite(args.policy, chunk_elements=args.chunk_elements)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return 2 if result["error_cases"] else (0 if result["passed"] else 1)
    except (ValueError, OSError, TypeError, OverflowError) as exc:
        print(f"array-audit suite: {exc}", file=sys.stderr)
        return 2
