"""Generate the README figures from reproducible numerical experiment inputs."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy.io import netcdf_file

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "mathtext.fontset": "stix",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "normal",
        "axes.labelcolor": "#273a42",
        "text.color": "#273a42",
        "xtick.color": "#273a42",
        "ytick.color": "#273a42",
        "axes.edgecolor": "#9ba9ad",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)
BLUE = "#236f94"
ORANGE = "#bd5e32"
FIELD = LinearSegmentedColormap.from_list(
    "thermal", ["#143d59", "#397c99", "#99bdb5", "#e7dcb6", "#dba659", "#a24a32"]
)
SIGNED = LinearSegmentedColormap.from_list(
    "signed", ["#18577d", "#73a9c2", "#f7f6f1", "#e1a47d", "#a7432e"]
)


def pointwise(nc, out):
    with netcdf_file(nc, "r", mmap=False) as f:
        lat = f.variables["lat"].data.copy()
        lon = f.variables["lon"].data.copy()
        air = f.variables["air"].data[20].astype(np.float64) * 0.01
    altered = air.copy()
    altered[10:13, 20:25] += 0.1
    error = np.abs(altered - air)
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11.5, 4.0), width_ratios=(1.35, 1), layout="constrained"
    )
    cf = a.contourf(lon, lat, air, levels=18, cmap=FIELD, extend="both")
    a.contour(lon, lat, air, levels=12, colors="white", linewidths=0.38, alpha=0.60)
    c = fig.colorbar(cf, ax=a, pad=0.02, shrink=0.93)
    c.set_label("Temperature (K)")
    a.set_title("Reference temperature field", loc="left", pad=9)
    b.pcolormesh(
        lon,
        lat,
        np.ma.masked_where(error == 0, error),
        cmap="Oranges",
        vmin=0,
        vmax=0.1,
        shading="nearest",
    )
    b.set_facecolor("#f6f7f5")
    b.contour(lon, lat, air, levels=12, colors="#82969e", linewidths=0.45, alpha=0.55)
    b.scatter(*np.meshgrid(lon[20:25], lat[10:13]), s=9, color="#923d24", marker="s")
    b.set_title("Injected error: 15 affected cells", loc="left", pad=9)
    b.annotate(
        "0.1 K",
        xy=(lon[22], lat[11]),
        xytext=(lon[37], lat[4]),
        color=ORANGE,
        arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.1},
    )
    for ax in (a, b):
        ax.set(
            xlabel="Longitude (°E)",
            ylabel="Latitude (°N)",
            xlim=(lon.min(), lon.max()),
            ylim=(lat.min(), lat.max()),
        )
        ax.set_xticks([200, 230, 260, 290, 320])
        ax.set_yticks([15, 30, 45, 60, 75])
        ax.set_aspect("equal", adjustable="box")
    fig.savefig(out, dpi=180)
    plt.close(fig)


def subspaces(root, out):
    a = np.load(root / "reference.npy")
    b = np.load(root / "equivalent.npy")
    n = int(round(np.sqrt(a.shape[0])))
    assert a.shape == b.shape == (n * n, 2)
    a = a.reshape(n, n, 2)
    b = b.reshape(n, n, 2)
    maximum = max(np.abs(a).max(), np.abs(b).max())
    fig = plt.figure(figsize=(11.5, 4.45), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1.35))
    axes = [fig.add_subplot(gs[j, i]) for j in range(2) for i in range(2)]
    for ax, data, title in zip(
        axes,
        (a[:, :, 0], b[:, :, 0], a[:, :, 1], b[:, :, 1]),
        ("Analytic mode 1", "Numerical mode 1", "Analytic mode 2", "Numerical mode 2"),
        strict=True,
    ):
        ax.imshow(
            data,
            origin="lower",
            extent=[0, 1, 0, 1],
            cmap=SIGNED,
            vmin=-maximum,
            vmax=maximum,
            interpolation="bilinear",
        )
        ax.contour(
            np.linspace(0, 1, n),
            np.linspace(0, 1, n),
            data,
            levels=[0],
            colors=["#273a42"],
            linewidths=0.65,
        )
        ax.set_title(title, fontsize=10, pad=5)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.tick_params(length=2, labelsize=9)
    d = (a * a).sum(axis=2)
    np.testing.assert_allclose(d, (b * b).sum(axis=2), atol=5e-14)
    ax = fig.add_subplot(gs[:, 2], projection="3d")
    x = np.arange(1, n + 1) / (n + 1)
    X, Y = np.meshgrid(x, x)
    ax.plot_surface(
        X,
        Y,
        d / d.max(),
        cmap=FIELD,
        linewidth=0,
        antialiased=True,
        rstride=1,
        cstride=1,
    )
    ax.contour(
        X, Y, d / d.max(), levels=7, zdir="z", offset=-0.1, cmap=FIELD, linewidths=0.6
    )
    ax.set_title("Common projector density", pad=6)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel(r"$\rho/\rho_{\max}$")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_zticks([0, 0.5, 1])
    ax.set_box_aspect((1, 1, 0.65))
    ax.view_init(elev=27, azim=-128)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    fig.savefig(out, dpi=180)
    plt.close(fig)


def balance(root, out):
    reference = np.load(root / "mass_after.npy")
    candidate = np.load(root / "mass_biased.npy")
    delta = (candidate - reference).ravel()
    local_tol = 1e-8
    global_tol = 1e-7
    cumulative = np.cumsum(delta)
    i = np.arange(1, len(delta) + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 3.55), layout="constrained")
    a.plot(i, delta, color=BLUE, lw=2, label="Cell error")
    a.axhline(local_tol, color=ORANGE, ls="--", lw=1.4, label="Pointwise tolerance")
    a.set(xlabel="Cell index", ylabel="Absolute error", title="Every cell passes")
    a.set_ylim(0, local_tol * 1.14)
    a.legend(frameon=False, loc="center right")
    b.plot(i, cumulative, color=BLUE, lw=2, label="Cumulative drift")
    b.axhline(global_tol, color=ORANGE, ls="--", lw=1.4, label="Global budget")
    b.fill_between(
        i,
        global_tol,
        cumulative,
        where=cumulative > global_tol,
        color=ORANGE,
        alpha=0.13,
    )
    b.set(xlabel="Accumulated cells", ylabel="Sum error", title="The total fails")
    b.legend(frameon=False, loc="upper left")
    for ax in (a, b):
        ax.grid(axis="y", color="#dce4e5", lw=0.6)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True, type=Path)
    p.add_argument("--netcdf", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    pointwise(args.netcdf, args.out / "pointwise-field.png")
    subspaces(args.experiment, args.out / "subspace-modes.png")
    balance(args.experiment, args.out / "conservation-balance.png")
