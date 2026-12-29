"""Small, deterministic console and JUnit views of an audit receipt."""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from decimal import Decimal, localcontext
from fractions import Fraction


def _display(value):
    """Short decimal for people. The JSON retains exact dyadics."""
    with localcontext() as ctx:
        ctx.prec = 7
        number = Decimal(value["mantissa"]) * Decimal(2) ** value["exponent2"]
        return str(number.normalize()).lower()


def _ratio(value):
    """Keep long regression witnesses readable even for subnormals."""
    if len(value) <= 8:
        return value
    ratio = Fraction(value)
    with localcontext() as ctx:
        ctx.prec = 7
        return str(
            (Decimal(ratio.numerator) / Decimal(ratio.denominator)).normalize()
        ).lower()


def _describe(r):
    if r.get("mode") == "locate":
        detail = f"{r['regressed_elements']:,}/{r['elements']:,} cells lose at least one baseline tolerance pair"
        samples = r["diagnostics"]["first_failures"]
        if samples:
            detail += f", first at {samples[0]['coordinate']}"
        return detail
    if r.get("mode") == "diff":
        change = r["regression"] or r["improvement"]
        if change is None:
            return "equal tolerance frontiers"
        detail = (
            f"{r['relation']}, maximum {'loss' if r['regression'] else 'gain'} "
            f"{_ratio(change['gap'])} in atol at rtol {_ratio(change['rtol'])}, "
            f"cell {change['binding_witness']['coordinate']}"
        )
        replay = change["replay"]
        if replay:
            detail += f", replay --atol {replay['atol']} --rtol {replay['rtol']}"
        return detail
    if "slices" in r:
        if r["passed"]:
            return f"{r['slices']}/{r['slices']} slices within budget"
        first, worst = r["first_failure"], r["worst_finite_slice"]
        detail = f"{r['failed_slices']}/{r['slices']} slices failed on axis {r['slice_axis']}"
        detail += f", first at {first['index']} ({_describe(first)})"
        if (
            worst is not None
            and not worst["passed"]
            and first["index"] != worst["index"]
        ):
            detail += f", worst at {worst['index']} ({_describe(worst)})"
        if r["reason"] == "nonfinite_input" and first["reason"] != "nonfinite_input":
            detail += ", nonfinite input"
        return detail
    if r["reason"] == "shape_or_dtype_mismatch":
        a, b = r["reference"], r["candidate"]
        return f"expected {a['shape']} {a['dtype']}, got {b['shape']} {b['dtype']}"
    if r["reason"] != "compared":
        return r["reason"].replace("_", " ")
    if r.get("mode") == "recheck":
        witness = r["binding_witness"]
        point = "" if witness is None else f", binding cell {witness['coordinate']}"
        floor = r["minimum_atol"]
        label = "no finite atol" if floor is None else f"minimum atol {floor}"
        return f"{label} at rtol {r['rtol']}{point}"
    if "drift" in r:
        return f"drift {_display(r['drift'])}, budget {_display(r['budget'])}"
    if r.get("mode") == "subspace":
        return f"max sin {r['max_sin']:.6g}, limit {r['max_sin_threshold']:.6g}"
    s = r["statistics"]
    detail = f"{s['tolerance_matches']}/{s['elements']} within tolerance"
    if not r["passed"]:
        detail += f", first mismatch at {s['first_tolerance_mismatch']}"
    return detail


def _clean(text):
    # Keep one physical line per case and only XML 1.0 printable characters.
    return re.sub(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\ufffe\uffff]", "?", text)


def _rows(result):
    if "cases" not in result:
        cases = [{"name": result.get("mode", "pointwise"), "receipt": result}]
    else:
        cases = result["cases"]
    for case in cases:
        name = _clean(case["name"])
        if "error" in case:
            yield name, "ERROR", case["error"]["type"]
        else:
            r = case["receipt"]
            detail = _describe(r)
            if case.get("units"):
                detail += f" [{_clean(case['units'])}]"
            yield name, "PASS" if r["passed"] else "FAIL", detail


def summary(result):
    lines = [f"{state:<5} {name}  {detail}" for name, state, detail in _rows(result)]
    if "cases" in result:
        errors = result["error_cases"]
        lines.append(
            f"{result['passed_cases']} passed, {result['failed_cases']} failed, "
            f"{errors} error{'' if errors == 1 else 's'}"
        )
    return "\n".join(lines)


def junit(result):
    rows = list(_rows(result))
    root = ET.Element(
        "testsuite",
        name="array-audit",
        tests=str(len(rows)),
        failures=str(sum(status == "FAIL" for _, status, _ in rows)),
        errors=str(sum(status == "ERROR" for _, status, _ in rows)),
    )
    for name, status, detail in rows:
        case = ET.SubElement(root, "testcase", classname="array-audit", name=name)
        if status != "PASS":
            tag = "failure" if status == "FAIL" else "error"
            ET.SubElement(case, tag, message=detail).text = detail
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def report_options(parser, *, html=False):
    parser.add_argument(
        "--format",
        choices=("json", "text", "junit", "html")
        if html
        else ("json", "text", "junit"),
        default="json",
        help="stdout format (default: json)",
    )
    parser.add_argument(
        "--summary", action="store_true", help="also print the verdict to stderr"
    )


def emit(result, args):
    if args.format == "html":
        from .frontier import recheck
        from .view import render

        if result["reason"] != "compared":
            if args.summary:
                print(summary(result), file=sys.stderr)
            print(
                "<!doctype html><meta charset=utf-8><title>Array Audit</title>"
                "<h1>FAIL</h1><p>Incompatible shapes or dtypes. A tolerance frontier requires aligned values.</p>"
            )
            return 1
        decision = recheck(result, atol=result["atol"], rtol=result["rtol"])
        if args.summary:
            print(summary(decision), file=sys.stderr)
        print(render(result))
        return 0 if decision["passed"] else 1
    if args.summary:
        print(summary(result), file=sys.stderr)
    if args.format == "text":
        print(summary(result))
    elif args.format == "junit":
        print(junit(result))
    else:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 2 if result.get("error_cases") else (0 if result["passed"] else 1)
