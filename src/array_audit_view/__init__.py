"""Portable pointwise report. The diagram is approximate, the verdict uses integers."""

import json
import math
import sys
from fractions import Fraction
from importlib.resources import files

from array_audit_frontier import checked_points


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


def chart(points, atol, rtol):
    """Compute intersections as exact rationals before mapping to SVG pixels."""
    pairs = [(p.x, p.d) for p, _ in reversed(points)]
    if not pairs or pairs[-1][0]:
        pairs.append((0, 0))
    largest, error = pairs[0]
    unit = 1 << 1074
    xspan = _span(max(2 * rtol, Fraction(3 * error, 2 * largest) if largest else 0))
    yspan = _span(max(1.1 * atol, Fraction(11 * error, 10 * unit)))
    width, height = 560, 240
    left, top = 96, 42

    def pixel(x, y):
        return (
            left + width * float(x / Fraction(xspan)),
            top + height * (1 - min(1.0, float(y / Fraction(yspan)))),
        )

    coords = [pixel(0, Fraction(error, unit))]
    for (x, d), (nx, nd) in zip(pairs[:-1], pairs[1:], strict=True):
        t = Fraction(d - nd, x - nx)
        if t >= xspan:
            break
        coords.append(pixel(t, (d - t * x) / unit))
    right = max(d - Fraction(xspan) * x for x, d in pairs)
    coords.append(pixel(Fraction(xspan), right / unit))
    path = " ".join(f"{x:.3f},{y:.3f}" for x, y in coords)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" id="chart" viewBox="0 0 688 350" role="img" aria-label="Minimum absolute tolerance versus relative tolerance for finite pairs">',
        '<g font-family="DejaVu Sans, Arial, sans-serif" font-size="15" fill="#41566a">',
        '<rect x="96" y="42" width="560" height="240" fill="#fff5ec"/>',
        f'<polygon points="96,42 {path} 656,42" fill="#dbf2ed"/>',
        '<text x="96" y="25" font-weight="bold">Absolute tolerance</text>',
        '<text x="656" y="340" text-anchor="end" font-weight="bold">Relative tolerance</text>',
    ]
    for i in range(5):
        x, y = left + i * width / 4, top + height - i * height / 4
        parts += [
            f'<path d="M{x:g} 42V282 M96 {y:g}H656" stroke="#163b52" stroke-opacity="0.13"/>',
            f'<text x="{x:g}" y="307" text-anchor="middle">{_label(xspan * (i / 4))}</text>',
            f'<text x="84" y="{y + 5:g}" text-anchor="end">{_label(yspan * (i / 4))}</text>',
        ]
    parts.append(
        f'<polyline points="{path}" stroke="#086b62" stroke-width="3.5" stroke-linejoin="round" fill="none"/>'
    )
    for x, y in coords[1:-1]:
        parts.append(
            f'<circle cx="{x:.3f}" cy="{y:.3f}" r="4" fill="white" stroke="#086b62" stroke-width="2.5"/>'
        )
    parts += ['<g id="marker"></g>', "</g></svg>"]
    return "\n".join(parts), xspan, yspan


def render(receipt):
    points = checked_points(receipt)
    chart_svg, xs, ys = chart(points, receipt["atol"], receipt["rtol"])
    # The browser only needs hull witnesses, never the full array or filenames.
    data = {
        "atol": receipt["atol"],
        "rtol": receipt["rtol"],
        "xs": xs,
        "ys": ys,
        "bad": receipt["statistics"]["nonfinite_mismatches"],
        "elements": str(receipt["statistics"]["elements"]),
        "shape": receipt.get("compared_shape", receipt["reference"]["shape"]),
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
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False).replace(
        "<", r"\u003c"
    )
    root = files("array_audit_view")
    template = root.joinpath("report.html").read_text(encoding="utf-8")
    script = root.joinpath("frontier.js").read_text(encoding="utf-8")
    return (
        template.replace("@@CHART@@", chart_svg)
        .replace("@@SCRIPT@@", script)
        .replace("@@DATA@@", encoded)
        .rstrip()
    )
