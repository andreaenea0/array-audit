"""Compare aligned NumPy arrays in NPY, HDF5, Zarr and NetCDF files."""

import argparse
import json
import sys
from pathlib import Path

from .dominance import diff
from .localization import locate
from .pointwise import compare
from .report import emit, report_options, summary
from .version import VERSION


def _diff_main(argv):
    parser = argparse.ArgumentParser(prog="array-audit diff", description=diff.__doc__)
    parser.add_argument("baseline", type=Path, help="first pointwise frontier JSON")
    parser.add_argument(
        "candidate", type=Path, help="second frontier for the same reference"
    )
    report_options(parser, html=True)
    args = parser.parse_args(argv)
    try:
        with args.baseline.open("rb") as left, args.candidate.open("rb") as right:
            baseline, candidate = json.load(left), json.load(right)
        if args.format == "html":
            from .view import render_comparison

            result, document = render_comparison(baseline, candidate)
            if args.summary:
                print(summary(result), file=sys.stderr)
            print(document)
            return 0 if result["passed"] else 1
        result = diff(baseline, candidate)
        return emit(result, args)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"array-audit diff: {exc}", file=sys.stderr)
        return 2


def _parse_region(value):
    try:
        return [[int(n) for n in pair.split(":")] for pair in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "region must be start:stop[,start:stop...]"
        ) from exc


def _array_inputs(parser):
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
    parser.add_argument(
        "--failure-samples",
        type=int,
        default=8,
        help="include at most 0–1000 failing coordinates and values",
    )
    parser.add_argument("--chunk-elements", type=int, default=262144)


def _pointwise_inputs(parser):
    _array_inputs(parser)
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


def _locate_main(argv):
    parser = argparse.ArgumentParser(
        prog="array-audit locate",
        description="Find all cells losing any tolerance pair the baseline passed.",
    )
    parser.add_argument("baseline", type=Path, help="saved frontier JSON")
    _array_inputs(parser)
    parser.add_argument(
        "--mask", type=Path, help="write the exact boolean mask to a new .npy file"
    )
    report_options(parser, html=True)
    args = parser.parse_args(argv)
    try:
        baseline = json.loads(args.baseline.read_bytes())
        options = dict(
            reference_dataset=args.reference_dataset,
            candidate_dataset=args.candidate_dataset,
            failure_samples=args.failure_samples,
            chunk_elements=args.chunk_elements,
            mask_path=args.mask,
        )
        if args.format == "html":
            from .view.location import render_location

            result, document = render_location(
                baseline, args.reference, args.candidate, **options
            )
            if args.summary:
                print(summary(result), file=sys.stderr)
            print(document)
            return 0 if result["passed"] else 1
        return emit(locate(baseline, args.reference, args.candidate, **options), args)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"array-audit locate: {exc}", file=sys.stderr)
        return 2


def _record_main(argv):
    parser = argparse.ArgumentParser(
        prog="array-audit record",
        description="Write a reusable frontier. Exit 0 when capture succeeds, even for unequal values.",
    )
    _pointwise_inputs(parser)
    parser.set_defaults(failure_samples=0)
    args = parser.parse_args(argv)
    try:
        result = compare(**vars(args), frontier=True)
        if result["reason"] != "compared":
            raise ValueError("record requires compatible shapes and dtypes")
        if result["statistics"]["nonfinite_mismatches"]:
            raise ValueError("resolve nonfinite mismatches before recording a baseline")
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"array-audit record: {exc}", file=sys.stderr)
        return 2


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "record":
        return _record_main(argv[1:])
    if argv and argv[0] == "locate":
        return _locate_main(argv[1:])
    if argv and argv[0] == "diff":
        return _diff_main(argv[1:])
    if argv and argv[0] == "recheck":
        from .frontier import recheck_main

        return recheck_main(argv[1:])
    if argv and argv[0] == "demo":
        from .demo import demo_main

        return demo_main(argv[1:])
    if argv and argv[0] in ("subspace", "balance"):
        from .contracts import contract_main

        return contract_main(argv[0], argv[1:])
    if argv and argv[0] == "suite":
        from .suite import suite_main

        return suite_main(argv[1:])
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Other commands (use --help after the command)
  demo       Reproduce hidden regressions on synthetic data
  record     Capture tolerance constraints for a later diff or recheck
  diff       Find tolerance policies lost or gained between two runs
  locate     Map every cell that loses a previously passing policy
  recheck    Query new tolerances using a saved frontier, without the arrays
  balance    Compare exact sums or weighted integrals, optionally per slice
  subspace   Measure principal angles between invariant spaces
  suite      Run a JSON policy with any combination of checks

Exit codes    0 pass    1 regression    2 invalid input or execution error""",
    )
    _pointwise_inputs(parser)
    parser.add_argument("--version", action="version", version=VERSION)
    parser.add_argument(
        "--atol", type=float, default=0.0, help="absolute tolerance (default 0)"
    )
    parser.add_argument(
        "--rtol", type=float, default=0.0, help="relative to the reference (default 0)"
    )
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
