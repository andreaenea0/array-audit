"""Generate the README vector figure directly from the demo's dyadic inputs."""

import argparse
import json
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from array_audit_demo import generate

INK = "#122e44"
MUTED = "#456275"
TEAL = "#006c68"
RUST = "#b43b1d"


def draw(root):
    policy = json.loads(generate(root).read_text(encoding="utf-8"))
    budget = policy["cases"][2]["atol"] * 1000  # grams
    volumes = np.load(root / "volumes.npy")
    a, b = [np.load(root / f"{stem}.npy") for stem in ("reference", "candidate")]
    drift = [
        float(
            sum(
                (Fraction(float(y)) - Fraction(float(x))) * Fraction(float(w))
                for x, y, w in zip(old, new, volumes, strict=True)
            )
        )
        * 1000
        for old, new in zip(a, b, strict=True)
    ]
    error = b[3, :2] - a[3, :2]
    assert error[0] == -error[1] and error[0] < 0
    assert np.array_equal(volumes, np.tile(volumes[:2], len(volumes) // 2))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="358" viewBox="0 0 1120 358" role="img" aria-labelledby="title description">',
        '<title id="title">Mass regression on a nonuniform grid</title>',
        '<desc id="description">Opposite density errors in cells of volume 1 and 4 cubic metres leave a mass drift that exceeds the budget at steps 3 and 4.</desc>',
        '<rect width="1120" height="358" rx="14" fill="#f3f7fa"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
    ]

    def text(x, y, label, size=17, fill=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{fill}" text-anchor="{anchor}">{label}</text>'
        )

    def line(x1, y1, x2, y2, stroke, width=1, dash="none"):
        svg.append(
            f'<path d="M{x1:g} {y1:g} L{x2:g} {y2:g}" stroke="{stroke}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    text(32, 43, "Two adjacent cells at step 3", 24, INK, True)
    text(32, 75, "Density errors have equal magnitude.", 18, MUTED)
    line(491, 28, 491, 330, "#c7d7e1")
    x = 32
    for v, sign, color in zip(volumes[:2], ("−", "+"), ("#134b71", TEAL), strict=True):
        width = 422 * v / sum(volumes[:2])
        svg.append(
            f'<rect x="{x:g}" y="108" width="{width:g}" height="84" fill="{color}" stroke="#f3f7fa" stroke-width="2"/>'
        )
        text(x + width / 2, 160, sign + "δ", 31, "white", True, "middle")
        text(x + width / 2, 221, f"{v:g} m³", 18, INK, True, "middle")
        x += width
    text(32, 270, f"δ = {error[1] * 1e6:.4f} mg/m³", 18, MUTED)
    text(
        32,
        309,
        f"Mass gain per pair   +{np.dot(error, volumes[:2]) * 1e6:.3f} mg",
        20,
        TEAL,
        True,
    )

    text(523, 43, "Mass drift across all 128 cells", 24, INK, True)
    text(523, 75, f"The shaded band allows ±{budget:.2f} g per step.", 18, MUTED)
    left, right, mid, scale = 618, 1074, 195, 422
    dy = budget * scale
    svg.append(
        f'<rect x="{left - 12}" y="{mid - dy:g}" width="{right - left + 24}" height="{2 * dy:g}" fill="#d2ece8"/>'
    )
    for offset in (-dy, dy):
        line(left - 12, mid + offset, right + 12, mid + offset, TEAL, 1.3, "5 5")
        text(
            left - 24,
            mid + offset + 6,
            ("+" if offset < 0 else "−") + f"{budget:.2f}",
            16,
            TEAL,
            False,
            "end",
        )
    line(left - 12, mid, right + 12, mid, "#9ab4c2", 1)
    text(left - 24, mid + 6, "0", 16, MUTED, False, "end")
    coords = [
        (left + i * (right - left) / (len(drift) - 1), mid - v * scale)
        for i, v in enumerate(drift)
    ]
    for (x1, y1), (x2, y2) in zip(coords[:-1], coords[1:], strict=True):
        line(x1, y1, x2, y2, INK, 3)
    for i, ((x, y), value) in enumerate(zip(coords, drift, strict=True)):
        if abs(value) > budget:
            svg.append(
                f'<rect x="{x - 7:g}" y="{y - 7:g}" width="14" height="14" fill="{RUST}" stroke="white" stroke-width="2" transform="rotate(45 {x:g} {y:g})"/>'
            )
            text(
                x + 18,
                y + 6,
                ("+" if value > 0 else "−") + f"{abs(value):.3f} g",
                18,
                RUST,
                True,
            )
        else:
            svg.append(
                f'<circle cx="{x:g}" cy="{y:g}" r="6" fill="{INK}" stroke="white" stroke-width="2"/>'
            )
        text(x, 316, str(i), 17, MUTED, False, "middle")
    text(left - 24, 316, "Step", 17, MUTED, False, "end")
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/mass-demo.svg"))
    with tempfile.TemporaryDirectory() as folder:
        parser.parse_args().out.write_text(draw(Path(folder)), encoding="utf-8")
