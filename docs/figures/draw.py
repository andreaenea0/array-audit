"""Rebuild the TikZ plates from the two recorded numerical experiments."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import contourpy
import numpy as np

from array_audit import compare_subspace, diff, recheck
from array_audit.frontier import checked_points, segments

R = 3e-7
HERE = Path(__file__).resolve().parent


def path(points):
    return " -- ".join(f"({x:.3f},{y:.3f})" for x, y in points)


def draw_stack(field, y, index):
    # Oblique projection. Each top plane is a section through the binding cell.
    def project(x, z):
        return 122 + 126 * x - 74 * z, y + 22 * x + 47 * z

    pane = [project(x, z) for x, z in [(0, 0), (1, 0), (1, 1), (0, 1)]]
    code = []
    for layer in (4, 3, 2, 1):
        outline = [(x, z - layer * 7) for x, z in pane]
        code.append(
            rf"\path[draw=blue!52!paper,line width=.55bp,fill=blue!{2 * layer}!paper] {path(outline)} -- cycle;"
        )
        for i, j in [(0, 1), (0, 3)]:
            p, q = outline[i], outline[j]
            for f in np.arange(1, 16) / 16:
                x0, y0 = np.array(p) + (np.array(q) - p) * f
                code.append(
                    rf"\draw[blue!30!paper,line width=.35bp] ({x0:.2f},{y0:.2f}) -- ++(0,7);"
                )
    code.append(
        rf"\path[fill=blue!5!paper,draw=deep,line width=.8bp] {path(pane)} -- cycle;"
    )
    plane = field[index[0]].astype(float)
    cs = contourpy.contour_generator(z=plane / plane.max())
    for i, level in enumerate(np.linspace(0.01, 0.985, 25)):
        for data in cs.lines(level):
            pts = [
                project(x / (plane.shape[1] - 1), z / (plane.shape[0] - 1))
                for x, z in data[:: max(1, len(data) // 66)]
            ]
            code.append(
                rf"\path[fill=blue!{9 + i * 3.5:.1f}!paper,draw=blue!{48 + 1.9 * i:.1f}!paper,line width=.4bp] {path(pts)} -- cycle;"
            )
    fx, fz = index[2] / (plane.shape[1] - 1), index[1] / (plane.shape[0] - 1)
    for start, end in [((0, fz), (1, fz)), ((fx, 0), (fx, 1))]:
        code.append(
            rf"\draw[white,line width=.65bp] {path([project(*start), project(*end)])};"
        )
    px, py = project(index[2] / (plane.shape[1] - 1), index[1] / (plane.shape[0] - 1))
    code.append(rf"\node[target] at ({px:.3f},{py:.3f}) {{}};")
    return code, (px, py)


def workflow(inputs, root):
    a, b = inputs / "reference.npy", inputs / "candidate.npy"
    receipt, changed = [
        json.loads((inputs / name).read_text())
        for name in ("heat.json", "changed.json")
    ]
    outcome = diff(receipt, changed)
    if outcome["relation"] != "regressed":
        raise ValueError("the illustration requires a controlled regression")
    choice = recheck(receipt, rtol=R)
    floor = choice["minimum_atol"] * 1e7
    idx = choice["binding_witness"]["coordinate"]
    edit = outcome["regression"]["binding_witness"]
    if edit["coordinate"] != idx:
        raise ValueError("the editable cell has changed, review the annotation")
    A, B = [np.load(p, mmap_mode="r") for p in (a, b)]
    ca, pa = draw_stack(A, 176, idx)
    cb, pb = draw_stack(B, 60, idx)
    code = cb + ca + [rf"\draw[link] {path([(pa[0], pa[1] - 5), (pb[0], pb[1] + 5)])};"]
    (root / "layers.tex").write_text("\n".join(code))
    # Aggregate quantized error bands into fine cells at the scale of the plate.
    bins = np.zeros((195, 146))
    for a0, b0 in zip(A, B, strict=True):
        bins += np.histogram2d(
            a0.ravel(),
            np.abs(a0.astype(float) - b0).ravel() * 1e7,
            bins=bins.shape,
            range=[[0, 0.75], [0, 2.6]],
        )[0]
    code = []
    levels = np.ceil(8 * np.log1p(bins) / np.log1p(bins.max()))
    for tone in range(1, 9):
        pieces = []
        for i, j in np.argwhere(levels == tone):
            pieces.append(
                f"({240 * i / 195:.2f},{182 * j / 146:.2f}) rectangle ++(1.38,1.35)"
            )
        code.append(rf"\fill[blue!{22 + tone * 9}!paper] " + " ".join(pieces) + ";")
    points = [
        (abs(w["reference"]), abs(w["candidate"] - w["reference"]) * 1e7)
        for w in receipt["frontier"]["witnesses"]
    ]
    code.append(
        rf"\draw[blue,line width=1.3bp] {path([(320 * x, 70 * d) for x, d in points])};"
    )
    for x, d in points:
        if x > 1e-4:
            code.append(rf"\fill[blue] ({320 * x:.3f},{70 * d:.3f}) circle (2.4bp);")
    x = abs(choice["binding_witness"]["reference"])
    d = floor + R * 1e7 * x
    after = abs(edit["reference"] - edit["candidate"]) * 1e7
    code.append(
        rf"\draw[signal,line width=1.4bp] ({320 * x:.3f},{70 * d:.3f}) -- ({320 * x:.3f},{70 * after:.3f});"
    )
    code.append(
        rf"\filldraw[draw=blue,fill=paper,line width=1.4bp] ({320 * x:.3f},{70 * d:.3f}) circle (3.4bp);"
    )
    code.append(rf"\node[target] at ({320 * x:.3f},{70 * after:.3f}) {{}};")
    code.append(
        rf"\node[anchor=south,text=signal] at ({320 * x:.3f},{70 * after + 8:.3f}) {{$+3\,\mathrm{{ulp}}$}};"
    )
    (root / "cloud.tex").write_text("\n".join(code))

    # Draw the entire exact boundary within the right panel's display window.
    def boundary(data):
        curve = []
        for r, line, _ in segments(checked_points(data)):
            if r >= 8e-7:
                break
            value = (line.d - r * line.x) / (1 << 1074)
            curve.append((30 * float(r) * 1e7, 130 * (float(value) * 1e7 - 1.2)))
        t = recheck(data, rtol=8e-7)["minimum_atol"]
        return curve + [(240, 130 * (t * 1e7 - 1.2))]

    base, updated = boundary(receipt), boundary(changed)
    code = [
        r"\begin{scope}\clip (0,0) rectangle (240,182);",
        r"\begin{scope}",
        rf"\clip {path([*base, *reversed(updated)])} -- cycle;",
        r"\foreach \k in {-180,-175,...,240} {\draw[signal!56!paper,line width=.7bp] (\k,0) -- ++(183,183);}",
        r"\end{scope}",
        rf"\draw[signal,line width=2bp,line join=round] {path(updated)};",
        rf"\draw[blue,line width=2bp,line join=round] {path(base)};",
    ]
    x = 30 * R * 1e7
    low = 130 * (floor - 1.2)
    high = 130 * (recheck(changed, rtol=R)["minimum_atol"] * 1e7 - 1.2)
    code.extend(
        [
            rf"\draw[link] ({x:.3f},0) -- ({x:.3f},{high:.3f});",
            rf"\filldraw[draw=blue,fill=paper,line width=1.4bp] ({x:.3f},{low:.3f}) circle (3.4bp);",
            rf"\node[target] at ({x:.3f},{high:.3f}) {{}};",
            rf"\draw[signal,line width=.75bp] ({x + 3:.3f},{high + 4:.3f}) -- ++(25,27) -- ++(8,0) node[anchor=west,xshift=4bp] {{Changed}};",
            rf"\draw[blue,line width=.75bp] ({x - 3:.3f},{low - 4:.3f}) -- ++(-11,-28) -- ++(-6,0) node[anchor=east,xshift=-4bp] {{Original}};",
            r"\end{scope}",
        ]
    )
    (root / "dual.tex").write_text("\n".join(code))


def engraved(field, cx, cy, width, depth, amplitude, color):
    # The boundary of a Dirichlet mode is zero. Draw sections back to front,
    # blanking out parts of the preceding cross sections hidden by the surface.
    height = np.pad(field.reshape(64, 64), 1)
    n = len(height)
    code = []
    for j in range(n - 1, -1, -1):
        v = j / (n - 1) - 0.5
        row = []
        for i, z in enumerate(height[j]):
            u = i / (n - 1) - 0.5
            row.append(
                (
                    cx + width * (0.66 * u - 0.34 * v),
                    cy + depth * (0.34 * u + 0.66 * v) + amplitude * z,
                )
            )
        bottom = cy - max(depth * 0.55, -amplitude * height.min() + depth / 2)
        code.append(rf"\def\trace{{{path(row)}}}")
        code.append(
            rf"\fill[white] \trace -- ({row[-1][0]:.3f},{bottom:.3f}) -- ({row[0][0]:.3f},{bottom:.3f}) -- cycle;"
        )
        code.append(rf"\draw[{color},line width=.73bp,line join=round] \trace;")
    return code


def modes(inputs, root):
    U, V = [np.load(inputs / name) for name in ("reference.npy", "equivalent.npy")]
    assert compare_subspace(U, V, max_sin=1e-6)["passed"]
    assert np.allclose((U**2).sum(axis=1), (V**2).sum(axis=1), rtol=1e-9, atol=1e-16)
    code = []
    for matrix, cx, ink in ((U, 151, "blue"), (V, 438, "signal")):
        for i, cy in [(1, 108), (0, 236)]:
            code.extend(engraved(matrix[:, i] * 32.5, cx, cy, 224, 94, 34, ink))
    density = (U**2).sum(axis=1)
    code.extend(engraved(density / density.max(), 747, 126, 318, 145, 112, "deep"))
    (root / "surfaces.tex").write_text("\n".join(code))


def compile_plate(root, name, dark, compact=False):
    """Compile the source with outlined glyphs so GitHub needs no custom fonts."""
    for file in ("type.tex", f"{name}.tex"):
        shutil.copyfile(HERE / file, root / file)
    stem = name + ("-compact" if compact else "") + ("-dark" if dark else "")
    source = (r"\def\darkpaper{1}" if dark else "") + rf"\input{{{name}.tex}}"
    if compact:
        source = r"\def\compactplate{1}" + source
    subprocess.run(
        [
            "xelatex",
            "-halt-on-error",
            "-interaction=nonstopmode",
            f"-jobname={stem}",
            source,
        ],
        cwd=root,
        check=True,
    )
    subprocess.run(
        ["pdftocairo", "-svg", stem + ".pdf", stem + ".svg"], cwd=root, check=True
    )
    subprocess.run(
        [
            "scour",
            "-i",
            stem + ".svg",
            "-o",
            str(HERE / (stem + ".svg")),
            "--set-precision=5",
            "--enable-id-stripping",
            "--enable-comment-stripping",
            "--shorten-ids",
            "--strip-xml-prolog",
            "--no-line-breaks",
            "--indent=none",
        ],
        cwd=root,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--heat", type=Path, help="output of array-audit demo --frontier"
    )
    parser.add_argument(
        "--modes", type=Path, help="output of eigenmode_contract.py --n 64"
    )
    args = parser.parse_args()
    if not (args.heat or args.modes):
        parser.error("provide at least one experiment directory")
    for inputs, draw in ((args.heat, workflow), (args.modes, modes)):
        if inputs is None:
            continue
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            draw(inputs, root)
            for dark in (False, True):
                if draw is workflow:
                    compile_plate(root, draw.__name__, dark, compact=True)
                compile_plate(root, draw.__name__, dark)


if __name__ == "__main__":
    main()
