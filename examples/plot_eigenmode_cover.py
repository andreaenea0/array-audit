"""Editorial figure from the actual eigenmode_contract.py outputs.

Usage: python examples/plot_eigenmode_cover.py /path/to/experiment docs/eigenmode-cover.png
Requires Matplotlib and NumPy; no generated or stock imagery.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap

from array_audit import compare
from array_audit_contracts import compare_subspace

DARK = "#15232a"
PAPER = "#f4f1e7"
MUTED = "#b6c7c7"
GOLD = "#e9b56b"
BLUE = "#558ca2"
SANS = "DejaVu Sans"
SERIF = "Cormorant Garamond"


def draw(root, output):
    a = np.load(root / "reference.npy")
    b = np.load(root / "equivalent.npy")
    n = int(round(np.sqrt(a.shape[0])))
    assert a.shape == b.shape == (n * n, 2)
    point = compare(
        root / "reference.npy", root / "equivalent.npy", atol=1e-6, rtol=1e-5
    )
    invariant = compare_subspace(
        root / "reference.npy", root / "equivalent.npy", max_sin=1e-6, chunk_rows=256
    )
    failures = a.size - point["statistics"]["tolerance_matches"]
    angle = invariant["max_sin"]
    assert invariant["passed"] and angle > 0
    sig, exponent = f"{angle:.2e}".split("e")
    a = a.reshape(n, n, 2)
    b = b.reshape(n, n, 2)
    density_a = (a * a).sum(axis=2)
    density_b = (b * b).sum(axis=2)
    np.testing.assert_allclose(density_a, density_b, atol=5e-14)
    x = np.arange(1, n + 1) / (n + 1)
    X, Y = np.meshgrid(x, x)
    density = density_a / density_a.max()
    signed = LinearSegmentedColormap.from_list(
        "signed", ["#2e7391", "#1a2e36", "#c8c0aa", "#d79a52", "#f3dfae"]
    )
    positive = LinearSegmentedColormap.from_list(
        "positive", ["#1b3842", "#386575", "#90a9a0", "#e8c07a", "#f6e8c6"]
    )
    plt.rcParams["mathtext.fontset"] = "stix"
    fig = plt.figure(figsize=(16, 9.3), facecolor=DARK, dpi=130)
    fig.text(
        0.055,
        0.923,
        "ARRAY AUDIT",
        color=PAPER,
        fontsize=15,
        fontweight="medium",
        fontfamily=SANS,
    )
    fig.text(
        0.945,
        0.923,
        "01  /  INVARIANT SUBSPACES",
        color=MUTED,
        fontsize=12,
        ha="right",
        fontfamily=SANS,
    )
    fig.add_artist(
        plt.Line2D(
            [0.055, 0.945],
            [0.897, 0.897],
            color="#57747a",
            lw=0.8,
            transform=fig.transFigure,
        )
    )
    fig.text(
        0.055,
        0.833,
        "One space, many bases.",
        color=PAPER,
        fontsize=53,
        fontfamily=SERIF,
        weight="semibold",
    )
    fig.text(
        0.058,
        0.783,
        "Degenerate eigenmodes of a square-domain Laplacian",
        color=MUTED,
        fontsize=17,
        fontfamily=SANS,
    )
    # Four signed modes use the same color scale; the central quantity is a
    # basis-invariant projector diagonal, not an individual eigenmode.
    vmax = max(np.abs(a).max(), np.abs(b).max())
    for source, lx, heading in (
        (a, 0.073, "Analytic basis"),
        (b, 0.766, "Numerical basis"),
    ):
        fig.text(
            lx + 0.079,
            0.737,
            heading,
            ha="center",
            color=PAPER,
            fontsize=17,
            fontfamily=SERIF,
            weight="semibold",
        )
        for j, ly in enumerate((0.479, 0.225)):
            ax = fig.add_axes([lx, ly, 0.158, 0.222], facecolor=DARK)
            ax.imshow(
                source[:, :, j],
                origin="lower",
                cmap=signed,
                vmin=-vmax,
                vmax=vmax,
                interpolation="bilinear",
                extent=[x.min(), x.max(), x.min(), x.max()],
            )
            ax.contour(
                X,
                Y,
                source[:, :, j],
                levels=[0],
                colors=["#f0e2c9"],
                linewidths=0.85,
                alpha=0.86,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#738283")
                spine.set_linewidth(0.5)
            fig.text(
                lx + 0.079,
                ly - 0.022,
                r"$" + ("u" if lx < 0.5 else "v") + f"_{j + 1}$",
                ha="center",
                color=MUTED,
                fontsize=10,
                fontfamily=SANS,
            )
    ax = fig.add_axes([0.235, 0.176, 0.53, 0.555], projection="3d", facecolor=DARK)
    ax.set_axis_off()
    light = LightSource(azdeg=305, altdeg=42)
    rgba = light.shade(density, cmap=positive, vert_exag=0.5, blend_mode="soft")
    ax.plot_surface(
        X,
        Y,
        density,
        facecolors=rgba,
        linewidth=0.15,
        antialiased=True,
        rstride=1,
        cstride=1,
        shade=False,
    )
    ax.contour(
        X,
        Y,
        density,
        zdir="z",
        offset=-0.18,
        levels=np.linspace(0.05, 0.95, 9),
        cmap=positive,
        linewidths=0.8,
        alpha=0.9,
    )
    ax.view_init(elev=31, azim=-128)
    ax.set_zlim(-0.18, 1.05)
    ax.set_box_aspect((1, 1, 0.65), zoom=1.20)
    ax.set_proj_type("ortho")
    fig.text(
        0.5,
        0.723,
        "Invariant spectral density",
        color=GOLD,
        fontsize=20,
        ha="center",
        fontfamily=SERIF,
        weight="semibold",
    )
    fig.text(
        0.5,
        0.192,
        r"$\rho(x,y)=|u_1(x,y)|^2+|u_2(x,y)|^2$",
        color=PAPER,
        fontsize=17,
        ha="center",
    )
    fig.text(
        0.5,
        0.161,
        "Normalized height; identical for either orthonormal basis",
        ha="center",
        color=MUTED,
        fontsize=11,
        fontfamily=SANS,
    )
    fig.add_artist(
        plt.Line2D(
            [0.055, 0.945],
            [0.128, 0.128],
            color="#57747a",
            lw=0.8,
            transform=fig.transFigure,
        )
    )
    fig.text(
        0.055,
        0.085,
        f"{failures:,} / {a.size:,}",
        color=PAPER,
        fontsize=23,
        fontfamily=SERIF,
        weight="semibold",
    )
    fig.text(
        0.055, 0.055, "pointwise failures", color=MUTED, fontsize=12, fontfamily=SANS
    )
    fig.text(
        0.50,
        0.085,
        rf"${sig}\times 10^{{{int(exponent)}}}$",
        color=GOLD,
        fontsize=23,
        fontfamily=SERIF,
        weight="semibold",
        ha="center",
    )
    fig.text(
        0.50,
        0.055,
        "largest principal sine",
        color=MUTED,
        fontsize=12,
        fontfamily=SANS,
        ha="center",
    )
    fig.text(
        0.945,
        0.085,
        "Same subspace",
        color=PAPER,
        fontsize=23,
        fontfamily=SERIF,
        weight="semibold",
        ha="right",
    )
    fig.text(
        0.945,
        0.055,
        f"{n} × {n} discrete eigenproblem",
        color=MUTED,
        fontsize=12,
        fontfamily=SANS,
        ha="right",
    )
    fig.savefig(output, dpi=130, facecolor=DARK, bbox_inches=None, pad_inches=0)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    draw(args.experiment, args.output)
