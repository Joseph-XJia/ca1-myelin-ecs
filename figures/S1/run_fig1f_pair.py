# -*- coding: utf-8 -*-
"""S. radiatum geometry 1 on one colour scale (top; MY+ left, MY- right) and the streamlines of the same fields under each map.

Speed |u| over the fluid in units of 10^expo u_ref, expo and colour-bar end from the MY- 99th percentile as in run_rev_panels.plot_f
(nice_ceil), plasma, solid nodes in the axes face colour; streamlines as postprocess_visualisation.plot_streamlines (seeds every
min(lx, ly) // 350 nodes, density 25, solid nodes masked).  Axes in um, 20 um per side (5 nm lattice spacing).  Arial bold 7 pt.
Canvas (inches) from the columns LEFT, SIDE, MID, CB_GAP, CB_W, RIGHT and rows TOP, SIDE, ROW_GAP, SIDE, BOTTOM: by default
4.28 x 3.88 in (map side 1.64 in).  FIG1F_SIDE sets the map side alone; FIG1F_COLS and FIG1F_ROWS set all columns or rows, and
FIG1F_SL the streamline density and line width, for smaller maps (the 15:20 layout: 0.82 in maps, density 13, so that the lines are as
far apart on paper as at 1.64 in with density 25).  FIG1F_CBAR=below puts the colour bar horizontally under the speed maps (its
ticks and label under it, FIG1F_CBROWS gap, bar, ticks and label, gap to the streamlines), so the panel is taller than wide.

    FIG1F_FIELDS=<rep_fields_1_stratum_radiatum.npz> FIG_OUT_DIR=<dir> [FIG1F_SIDE=<in>] [FIG1F_COLS=l,side,mid,cbgap,cbw,r]
        [FIG1F_ROWS=top,rowgap,bottom] [FIG1F_SL=density,linewidth] [FIG1F_CBAR=below FIG1F_CBROWS=gap,bar,label,gap]
        python run_fig1f_pair.py"""
import os
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _tiff_export_patch  # noqa: E402,F401

FIELDS = Path(os.environ.get("FIG1F_FIELDS", "figures_data/s1_fig1/rep_fields_1_stratum_radiatum.npz"))
OUT = Path(os.environ.get("FIG_OUT_DIR", "figures_rev/Fig1"))
STEM = "Fig1f_speed_and_streamlines"
SIDE_UM = 20.0
FS, LW = 7.0, 0.6
AX_FACE_COLOR = (0.94, 0.94, 0.96)          # postprocess_visualisation.AX_FACE_COLOR
def env_floats(name, default):
    v = os.environ.get(name)
    return tuple(float(x) for x in v.split(",")) if v else default


SL_COLOR, SL_STEP_DIV = "#1f77b4", 350
SL_DENSITY, SL_LW = env_floats("FIG1F_SL", (25.0, 0.25))
NICE = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
# inches: y ticks and label | map | gap | map | gap | colour bar | its ticks and label; title | map | gap | map | x ticks and label
LEFT, SIDE, MID, CB_GAP, CB_W, RIGHT = env_floats("FIG1F_COLS", (0.34, 1.64, 0.16, 0.06, 0.08, 0.36))
SIDE = float(os.environ.get("FIG1F_SIDE", SIDE))
TOP, ROW_GAP, BOTTOM = env_floats("FIG1F_ROWS", (0.16, 0.14, 0.30))
CBAR = os.environ.get("FIG1F_CBAR", "right")
CB_ABOVE, CB_H, CB_LAB, CB_BELOW = env_floats("FIG1F_CBROWS", (0.06, 0.07, 0.27, 0.08))

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": FS, "font.weight": "bold",
                     "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": FS, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.linewidth": LW, "xtick.major.width": LW,
                     "ytick.major.width": LW, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 1.5,
                     "ytick.major.pad": 1.5, "axes.labelpad": 2.0, "axes.titlepad": 3.0, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.unicode_minus": True, "mathtext.fontset": "custom", "mathtext.rm": "Arial:bold",
                     "mathtext.it": "Arial:italic:bold", "mathtext.bf": "Arial:bold", "mathtext.default": "rm"})


def nice_ceil(x):
    e = np.floor(np.log10(x))
    return next(m for m in NICE if m >= x / 10 ** e - 1e-9) * 10 ** e


def style(ax, col, bottom):
    ax.set_xlim(0, SIDE_UM)
    ax.set_ylim(0, SIDE_UM)
    ax.set_aspect("equal")
    ax.set_xticks((0, 10, 20))
    ax.set_yticks((0, 10, 20))
    if bottom:
        ax.set_xlabel("$\\mathit{x}$ (\u00b5m)")
    else:
        ax.tick_params(labelbottom=False)
    if col == 0:
        ax.set_ylabel("$\\mathit{y}$ (\u00b5m)", labelpad=1.0)
    else:
        ax.tick_params(labelleft=False)


def streamlines(ax, z, cond, um):
    u, v = z[f"ux_{cond}"].astype(np.float64).T, z[f"uy_{cond}"].astype(np.float64).T
    solid = z[f"obst_{cond}"].astype(bool).T
    u[solid] = np.nan
    v[solid] = np.nan
    ly, lx = u.shape
    step = max(1, min(lx, ly) // SL_STEP_DIV)
    sx, sy = np.meshgrid(np.arange(1, lx + 1, step) * um, np.arange(1, ly + 1, step) * um)
    ax.streamplot(np.arange(1, lx + 1) * um, np.arange(1, ly + 1) * um, u, v, start_points=np.column_stack([sx.ravel(), sy.ravel()]),
                  density=SL_DENSITY, color=SL_COLOR, linewidth=SL_LW, arrowsize=0.4, arrowstyle="-", minlength=0.1)
    return step


def main():
    z = np.load(FIELDS)
    conds = [("MY+", "myelin"), ("MY\u2212", "bare")]
    speed, p99 = {}, {}
    for _, cond in conds:
        s = np.hypot(z[f"ux_{cond}"].astype(np.float64), z[f"uy_{cond}"].astype(np.float64))
        s[z[f"obst_{cond}"].astype(bool)] = np.nan
        speed[cond], p99[cond] = s, float(np.nanpercentile(s, 99))
    lx, ly = speed["bare"].shape
    assert lx == ly, (lx, ly)
    um = SIDE_UM / lx
    expo = int(np.floor(np.log10(p99["bare"])))
    k = 10.0 ** -expo
    vmax = nice_ceil(p99["bare"] * k)

    if CBAR == "below":
        w = LEFT + 2 * SIDE + MID + RIGHT
        y_sl = TOP + SIDE + CB_ABOVE + CB_H + CB_LAB + CB_BELOW
    else:
        w = LEFT + 2 * SIDE + MID + CB_GAP + CB_W + RIGHT
        y_sl = TOP + SIDE + ROW_GAP
    h = y_sl + SIDE + BOTTOM
    fig = plt.figure(figsize=(w, h), facecolor="white")

    def axes(x, y, aw, ah):
        return fig.add_axes([x / w, 1.0 - (y + ah) / h, aw / w, ah / h])

    for col, (tag, cond) in enumerate(conds):
        x = LEFT + col * (SIDE + MID)
        ax = axes(x, TOP, SIDE, SIDE)
        ax.set_facecolor(AX_FACE_COLOR)
        im = ax.imshow((speed[cond] * k).T, extent=(0, SIDE_UM, 0, SIDE_UM), origin="lower", cmap="plasma", vmin=0, vmax=vmax,
                       interpolation="antialiased")
        ax.set_title(tag)
        style(ax, col, bottom=False)
        fluid = speed[cond][np.isfinite(speed[cond])] * k
        print(f"{tag}: speed x10^{expo} u_ref over {fluid.size} fluid nodes: mean {fluid.mean():.4f}, 99th percentile "
              f"{np.percentile(fluid, 99):.3f}, max {fluid.max():.3f}; above {vmax:g}: {np.mean(fluid > vmax) * 100:.2f} %; "
              f"above 1: {np.mean(fluid > 1) * 100:.2f} %")
        ax = axes(x, y_sl, SIDE, SIDE)
        ax.set_facecolor("white")
        step = streamlines(ax, z, cond, um)
        style(ax, col, bottom=True)
        print(f"{tag}: streamlines from seeds every {step} nodes")
    if CBAR == "below":
        cax = axes(LEFT, TOP + SIDE + CB_ABOVE, 2 * SIDE + MID, CB_H)
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=np.linspace(0, vmax, 4))
    else:
        cax = axes(LEFT + 2 * SIDE + MID + CB_GAP, TOP, CB_W, SIDE)
        cb = fig.colorbar(im, cax=cax, ticks=np.linspace(0, vmax, 4))
    cb.set_label(f"Speed ($\\times10^{{{expo}}}$ $\\mathit{{u}}_{{\\mathrm{{ref}}}}$)", labelpad=2.0)
    cb.outline.set_linewidth(LW)
    cb.ax.tick_params(width=LW, length=2.0, pad=1.5)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    inside = bb.x0 >= -1e-3 and bb.y0 >= -1e-3 and bb.x1 <= w + 1e-3 and bb.y1 <= h + 1e-3
    print(f"ink {bb.x0:.3f}-{bb.x1:.3f} x {bb.y0:.3f}-{bb.y1:.3f} in of {w:.2f} x {h:.2f}" + ("" if inside else "  CLIPPED")
          + f"; streamline density {SL_DENSITY:g}, line width {SL_LW:g} pt")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext, dpi in ((".png", 1000), (".svg", 900), (".pdf", 900)):
        fig.savefig(OUT / f"{STEM}{ext}", dpi=dpi, facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"lattice {lx} x {ly} ({um * 1000:g} nm); colour bar 0-{vmax:g} x10^{expo} u_ref; canvas {w:.2f} x {h:.2f} in; "
          f"saved {OUT / STEM}.png/.tiff/.svg/.pdf")


if __name__ == "__main__":
    main()
