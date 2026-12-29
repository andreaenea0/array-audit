"""Self-contained reports. Plot coordinates are approximate, verdicts are exact."""

import json
import math
import sys
from fractions import Fraction
from importlib.resources import files

from ..dominance import diff
from ..frontier import checked_points, segments


def _span(value):
    """Choose a finite, nonzero axis range. Exact queries can exceed this window."""
    if value >= sys.float_info.max:
        return sys.float_info.max
    if value <= 0:
        return 1.0
    value = max(float(value), math.ulp(0.0))
    scale = 10.0 ** max(-323, math.floor(math.log10(value)))
    for k in (1, 2, 3, 5, 10):
        if k * scale >= value:
            return min(k * scale, sys.float_info.max)
    return sys.float_info.max


def _label(value):
    return (
        "0" if value == 0 else f"{value:.3g}".replace("e-0", "e-").replace("e+0", "e+")
    )


def _vertices(lines, xs, ys):
    """Clip the exact knots to the visible window before rounding to pixels."""
    active = lines[0][1]
    result = []

    def pixel(r):
        value = (active.d - r * active.x) / (1 << 1074)
        x = 96 + 560 * float(r / Fraction(xs))
        y = 282 - 240 * float(min(1, value / Fraction(ys)))
        return f"{x:.3f},{y:.3f}"

    for start, line, _ in lines:
        if start >= xs:
            break
        active = line
        result.append(pixel(start))
    result.append(pixel(Fraction(xs)))
    return result


def _chart(curves, policies):
    unit = 1 << 1074
    first = [lines[0][1] for lines in curves]
    xextent = max(2 * p["rtol"] for p in policies)
    # With a replay, focus on the distinguishing policy. A single-run plot
    # instead includes the x-intercept of the largest error when possible.
    if len(policies) > 1 and xextent:
        xs = _span(2 * xextent)
    else:
        xs = _span(max([xextent] + [Fraction(3 * p.d, 2 * p.x) for p in first if p.x]))
    ys = _span(
        max(
            [1.1 * p["atol"] for p in policies]
            + [Fraction(11 * p.d, 10 * unit) for p in first]
        )
    )
    vertices = [_vertices(lines, xs, ys) for lines in curves]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" id="chart" viewBox="0 0 688 350" role="img" aria-label="Minimum absolute tolerance versus relative tolerance for finite pairs">',
        '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(35)"><path d="M0 0V6" class="hatch"/></pattern></defs>',
        '<text x="96" y="23">Absolute tolerance</text>',
        '<text x="656" y="340" text-anchor="end">Relative tolerance</text>',
    ]
    for i in range(5):
        x, y = 96 + i * 140, 282 - i * 60
        parts += [
            f'<path d="M{x} 42V282 M96 {y}H656" class="grid"/>',
            f'<text x="{x}" y="307" text-anchor="middle">{_label(xs * (i / 4))}</text>',
            f'<text x="84" y="{y + 5}" text-anchor="end">{_label(ys * (i / 4))}</text>',
        ]
    if len(vertices) == 2:
        between = " ".join([*vertices[0], *reversed(vertices[1])])
        parts.append(
            f'<polygon points="{between}" fill="url(#hatch)" fill-rule="evenodd"/>'
        )
    for index, coords in enumerate(vertices):
        path = " ".join(coords)
        parts.append(f'<polyline points="{path}" class="curve run{index}"/>')
    parts += ['<g id="marker"></g>', "</svg>"]
    return "\n".join(parts), xs, ys


def _evidence(receipt, points):
    # No filenames or sample failures are needed in the browser.
    return {
        "bad": receipt["statistics"]["nonfinite_mismatches"],
        "id": receipt["frontier"]["sha256"],
        "reference": receipt["reference"]["sha256"],
        "candidate": receipt["candidate"]["sha256"],
        "points": [
            {
                "x": hex(p.x),
                "d": hex(p.d),
                "coord": str(w["coordinate"]),
                "a": str(p.reference),
                "b": str(p.candidate),
            }
            for p, w in points
        ],
    }


def _document(receipt, candidate=None, comparison=None):
    points = checked_points(receipt)
    data = _evidence(receipt, points)
    curves = [list(segments(points))]
    original = {"atol": receipt["atol"], "rtol": receipt["rtol"]}
    policies = [original]
    if comparison is not None:
        other = checked_points(candidate)
        data["other"] = _evidence(candidate, other)
        data["relation"] = comparison["relation"]
        curves.append(list(segments(other)))
        for key in ("regression", "improvement"):
            change = comparison[key]
            if change and change["replay"]:
                data[key] = change["replay"]
                policies.append(change["replay"])
    chart, xs, ys = _chart(curves, policies)
    data.update(
        **original,
        xs=xs,
        ys=ys,
        elements=str(receipt["statistics"]["elements"]),
        shape=receipt.get("compared_shape", receipt["reference"]["shape"]),
    )
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False).replace(
        "<", r"\u003c"
    )
    root = files(__package__)
    template = root.joinpath("report.html").read_text(encoding="utf-8")
    script = root.joinpath("arithmetic.js").read_text(encoding="utf-8")
    script += "\n" + root.joinpath("frontier.js").read_text(encoding="utf-8")
    return (
        template.replace("@@CHART@@", chart)
        .replace("@@SCRIPT@@", script)
        .replace("@@DATA@@", encoded)
        .rstrip()
    )


def render_comparison(baseline, candidate):
    """Return both the global diff and its interactive two-curve HTML view."""
    result = diff(baseline, candidate)
    return result, _document(baseline, candidate, result)


def render(receipt, candidate=None):
    """Explore a single frontier, or compare it with a second run."""
    if candidate is None:
        return _document(receipt)
    return render_comparison(receipt, candidate)[1]
