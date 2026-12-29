"""Build the opening plate from a fresh membrane experiment and the TikZ labels."""

from __future__ import annotations

import tempfile
from pathlib import Path

import contourpy
import numpy as np
from draw import HERE, compile_plate

from array_audit import compare, locate
from array_audit.demo import membrane_fields


def path(line):
    return "M" + " ".join(f"{x:.1f},{y:.1f}" for x, y in line)


def relief(field):
    """Hidden-line projection of every third row with a fixed zero boundary."""
    field = np.pad(field, 1)
    n = len(field) - 1

    def ground(u, v):
        return 160 + 307 * (0.65 * u - 0.35 * v), 242 - 125 * (0.35 * u + 0.65 * v)

    corners = [
        ground(u, v) for u, v in [(-0.5, 0.5), (0.5, 0.5), (0.5, -0.5), (-0.5, -0.5)]
    ]
    layers = [
        f'<path d="{path(corners)}Z" fill="none" stroke="BLUE" stroke-width=".75" opacity=".6"/>'
    ]
    for x, y in corners:
        layers.append(
            f'<path d="M{x} {y}v-83" stroke="BLUE" stroke-dasharray="2,2" stroke-width=".7" opacity=".58"/>'
        )
    lines = contourpy.contour_generator(z=field)
    for level in np.linspace(-0.9, 0.9, 19):
        geometry = "".join(
            path(
                [
                    ground(x / n - 0.5, y / n - 0.5)
                    for x, y in np.vstack((line[::5], line[-1]))
                ]
            )
            for line in lines.lines(level)
        )
        if abs(level) < 0.01:
            layers.append(
                f'<path d="{geometry}" fill="none" stroke="COPPER" stroke-width="1.1"/>'
            )
        else:
            layers.append(
                f'<path d="{geometry}" fill="none" stroke="BLUE" stroke-width=".68" opacity=".43"/>'
            )

    previous = None
    for j in sorted({*range(0, n, 3), n}, reverse=True):
        v = j / n - 0.5
        row = []
        for i in [*range(0, n, 2), n]:
            u = i / n - 0.5
            z = field[j, i]
            row.append(
                (
                    160 + 307 * (0.65 * u - 0.35 * v),
                    159 - 125 * (0.35 * u + 0.65 * v) - 70 * z,
                )
            )
        if previous is not None:
            layers.append(
                f'<path d="{path([*row, *reversed(previous)])}Z" fill="PAPER"/>'
            )
        previous = row
        layers.append(
            f'<path d="{path(row)}" stroke="BLUE" stroke-width="1.55" fill="none"/>'
        )
    return '<g stroke-linejoin="round">' + "".join(layers) + "</g>"


def scatter(reference, trial, lost, baseline):
    mag = abs(reference)
    error = abs(trial - reference)
    # Symmetry puts many samples on top of each other. Draw each mark once.
    layers = []
    for mask, color, size, alpha in [
        (~lost, "BLUE", 1.9, 0.45),
        (lost, "COPPER", 2.65, 0.96),
    ]:
        m = mask & (mag <= 0.04)
        points = sorted(
            {
                (round(48 + 6000 * x, 1), round(276 - 11e6 * d, 1))
                for x, d in zip(mag[m], error[m], strict=True)
            }
        )
        marks = "".join(f"M{x} {y}h.01" for x, y in points)
        layers.append(
            f'<path d="{marks}" stroke-linecap="round" stroke="{color}" stroke-width="{size}" opacity="{alpha}"/>'
        )
    knots = baseline["frontier"]["witnesses"]
    xs = [0] + [abs(p["reference"]) for p in knots]
    ds = [0] + [abs(p["candidate"] - p["reference"]) for p in knots]
    x = np.interp(184 / 11e6, ds, xs)
    line = [
        (48 + 6000 * v, 276 - 11e6 * np.interp(v, xs, ds))
        for v in [*(v for v in xs if v < x), x]
    ]
    for ink, w in [("PAPER", 4.4), ("BLUE", 2.2)]:
        layers.append(
            f'<path d="{path(line)}" stroke="{ink}" stroke-width="{w}" fill="none"/>'
        )
    return '<g transform="translate(320 0)">' + "".join(layers) + "</g>"


def contours(field, lost, compact):
    transform = "translate(80 370) scale(1.5)" if compact else "translate(640 0)"
    layers = [f'<g transform="{transform}"><g transform="translate(32 55)">']
    lines = contourpy.contour_generator(z=field)
    for level in np.r_[np.arange(-0.96, -0.001, 0.05), np.arange(0.01, 0.98, 0.05)]:
        curves = []
        for line in lines.lines(level):
            pts = line[::3] + 0.5
            curves.append(path(np.vstack((pts, line[-1] + 0.5))))
        layers.append(
            f'<path d="{"".join(curves)}" stroke="BLUE" fill="none" stroke-width=".8" opacity="{0.42 + abs(level) * 0.58:.2f}"/>'
        )
    pixels = "".join(f"M{x}.5 {y}.5h.01" for y, x in zip(*np.where(lost), strict=True))
    layers.append(
        f'<path d="{pixels}" stroke-linecap="square" stroke-width="1.72" stroke="COPPER"/></g></g>'
    )
    return "".join(layers)


def main():
    a, b, c = membrane_fields()
    baseline = compare(a, b, frontier=True)
    result, mask = locate(baseline, a, c, return_mask=True)
    assert result["regressed_elements"] == 2060 and mask[64, 3]
    assert np.isclose(abs(a[64, 3]) * 6000 + 368, 543.327)
    assert np.isclose(276 - abs(c[64, 3] - a[64, 3]) * 11e6, 111.2774)
    layer = relief(a) + scatter(a, c, mask, baseline)
    with tempfile.TemporaryDirectory() as work:
        for compact in (False, True):
            geometry = layer + contours(a, mask, compact)
            for dark in (False, True):
                compile_plate(Path(work), "membrane", dark, compact)
                ink, blue, copper = (
                    ("#0d1117", "#84b4fa", "#ff9366")
                    if dark
                    else ("#fff", "#214983", "#c44320")
                )
                artwork = (
                    geometry.replace("PAPER", ink)
                    .replace("BLUE", blue)
                    .replace("COPPER", copper)
                )
                file = HERE / (
                    "membrane"
                    + ("-compact" if compact else "")
                    + ("-dark" if dark else "")
                    + ".svg"
                )
                plate = file.read_text(encoding="utf-8")
                data = f'<rect width="100%" height="100%" fill="{ink}"/>' + artwork
                file.write_text(
                    plate.replace("</defs>", "</defs>" + data, 1), encoding="utf-8"
                )


if __name__ == "__main__":
    main()
