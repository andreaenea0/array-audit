"""Plot the NCEP storage round trip and periodic conservation experiment."""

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
    balance(args.experiment, args.out / "conservation-balance.png")
