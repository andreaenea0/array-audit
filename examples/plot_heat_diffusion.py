"""Generate the README figure from the actual manufactured heat-equation slice."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/heat-diffusion.svg"))
    args = parser.parse_args()
    nx, ny, nz = 128, 256, 256
    x = np.linspace(0, 1, nx)[nx // 2]
    y, z = np.linspace(0, 1, ny), np.linspace(0, 1, nz)
    decay = np.exp(-3 * np.pi**2 * 0.01)
    ref = (
        np.sin(np.pi * x)
        * (np.sin(np.pi * y)[:, None] * np.sin(np.pi * z)[None, :])
        * decay
    ).astype("f4")
    candidate = (
        np.sin(np.float32(np.pi) * np.float32(x))
        * (
            np.sin(np.float32(np.pi) * y.astype("f4"))[:, None]
            * np.sin(np.float32(np.pi) * z.astype("f4"))[None, :]
        )
        * np.float32(decay)
    )
    error = np.abs(candidate.astype("f8") - ref.astype("f8"))
    corrupted = candidate.copy()
    row, col = ny // 2, nz // 2
    corrupted[row, col] += np.float32(0.01)
    failure = np.abs(corrupted.astype("f8") - ref.astype("f8")) > (
        5e-7 + 1e-6 * np.abs(ref.astype("f8"))
    )
    assert failure.sum() == 1 and failure[row, col]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "array-audit-heat-v1",
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.2))
    fig.patch.set_facecolor("#f8fafc")
    fig.text(
        0.055,
        0.951,
        "Numerical regression with a known physical solution",
        fontsize=18,
        weight="bold",
        color="#13283d",
        va="top",
    )
    fig.text(
        0.055,
        0.875,
        "Manufactured 3-D heat equation  |  Central x slice  |  128 × 256 × 256 float32 field",
        fontsize=10,
        color="#475569",
    )
    fig.subplots_adjust(left=0.055, right=0.965, top=0.75, bottom=0.18, wspace=0.46)
    im = axes[0].imshow(
        ref,
        origin="lower",
        cmap="viridis",
        vmin=0,
        vmax=0.75,
        extent=(-0.5, 255.5, -0.5, 255.5),
        interpolation="nearest",
    )
    fig.colorbar(im, ax=axes[0], fraction=0.047, pad=0.03, label="u (normalized)")
    axes[0].set_title("A  Analytical field", loc="left", weight="bold")
    im = axes[1].imshow(
        error * 1e7,
        origin="lower",
        cmap="magma",
        extent=(-0.5, 255.5, -0.5, 255.5),
        vmin=0,
        vmax=2.5,
        interpolation="nearest",
    )
    fig.colorbar(im, ax=axes[1], fraction=0.047, pad=0.03, label="Absolute error × 10⁷")
    axes[1].set_title("B  Precision difference", loc="left", weight="bold")
    axes[2].imshow(
        failure,
        origin="lower",
        cmap=ListedColormap(["#e2edf0", "#da481b"]),
        extent=(-0.5, 255.5, -0.5, 255.5),
        interpolation="nearest",
        vmin=0,
        vmax=1,
    )
    axes[2].scatter(
        [col], [row], s=180, facecolors="none", edgecolors="#d44820", linewidth=1.5
    )
    axes[2].annotate(
        "One failure\n[64, 128, 128]",
        xy=(col, row),
        xytext=(150, 198),
        color="#9d301a",
        weight="bold",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "#9d301a", "lw": 1.1},
    )
    axes[2].set_title("C  Injected regression", loc="left", weight="bold")
    for ax in axes:
        ax.set_xlabel("z index")
        ax.set_ylabel("y index")
        ax.set_xticks([0, 128, 255])
        ax.set_yticks([0, 128, 255])
        ax.tick_params(length=3, color="#64748b")
        for spine in ax.spines.values():
            spine.set_color("#94a3b8")
    fig.text(
        0.055,
        0.04,
        "Tolerance: 5 × 10⁻⁷ + 10⁻⁶ |reference|  •  Full field: 8,388,608 values  •  Synthetic analytic benchmark, not experimental data",
        fontsize=9,
        color="#475569",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor=fig.get_facecolor(), metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
