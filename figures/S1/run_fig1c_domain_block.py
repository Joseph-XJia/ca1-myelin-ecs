# -*- coding: utf-8 -*-
"""Fig 1c for the 15:20 layout: S. radiatum geometry 1, MY+, with the ECS coloured by local width (top) and its
2 x 2 um window (bottom), one panel in the left column above the flow panel.

Drawn as the Fig 4.1C (compose_thesis_fig4_1_layout.py): ECS coloured by width (twice the distance to the nearest solid node)
on Blues, coarse processes and their myelin dark grey (solid of the source geometry), fine processes of the fill light grey; the window
has no ticks, a 0.5 um scale bar and a frame on the full domain; one colour bar (beside the full domain) for both.  Axes in um (20 um
per side, as the flow panel); the journal panels drew lattice units.  Arial bold 7 pt on a W x H in canvas (default 2.55 x 4.19 in,
map side 1.62 in); no panel letter.
axes on both maps, each with its own colour bar, the window with ticks and the 0.5 um scale bar; ticks every 2000 (window 200) nodes
so that the labels do not touch at about 1 in; the legend once, under the window.

    FIG1C_DATA=<dir with dense20_1_stratum_radiatum.npz, its .ref.json and source npz> FIG_OUT_DIR=<dir> [FIG1C_SIDE=<in>]         [FIG1C_STYLE=journal] python run_fig1c_domain_block.py"""
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

REV = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("FIG1C_DATA", REV / "figures_data" / "thesis_fig4_1"))
OUT = Path(os.environ.get("FIG_OUT_DIR", REV / "Figures" / "Figure_1"))
FS, LW = 7.0, 0.6
CELL_GREY, FILL_GREY = 0.45, 0.80
SIDE = float(os.environ.get("FIG1C_SIDE", 1.62))
# inches: y ticks and label | map | gap | colour bar | its ticks and label
LEFT, CB_GAP, CB_W, RIGHT = 0.38, 0.05, 0.08, 0.42
# title | map | x ticks and label | title | window | gap | legend (two rows)
TITLE, XLAB, LEG_GAP, LEG = 0.15, 0.30, 0.05, 0.30
WIN_UM = (9.0, 2.0)                                # window origin and side (um): lattice 1800-2200 of 4000
STYLE = os.environ.get("FIG1C_STYLE", "block")
if STYLE == "journal":
    LEFT, XLAB_WIN = 0.42, 0.30                    # "4000" tick labels; the window has ticks and a label too
else:
    XLAB_WIN = 0.0
LEGEND = os.environ.get("FIG1C_LEGEND", "1") != "0"
if not LEGEND:
    LEG_GAP, LEG = 0.01, 0.0                       # the axis label of the window ends at the bottom edge otherwise
# FIG1C_MYELIN=1: myelin in the near-black of d, i.e. the
# solid of the MY+ source geometry that is not solid in the MY- source (the wraps MY- lacks, about nine tenths of the MY+ sheath; the
# thin MY- sheath stays in the grey of the coarse processes)
MYELIN = os.environ.get("FIG1C_MYELIN", "0") == "1"
MYELIN_GREY = 0.15

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": FS, "font.weight": "bold",
                     "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": FS, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.linewidth": LW,
                     "xtick.major.width": LW, "ytick.major.width": LW, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2.0, "axes.titlepad": 3.0,
                     "svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": True, "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial:bold", "mathtext.it": "Arial:italic:bold", "mathtext.bf": "Arial:bold",
                     "mathtext.default": "rm"})


def domain():
    z = np.load(DATA / "dense20_1_stratum_radiatum.npz")
    solid = z["obst_myelin"].astype(bool)
    scale_nm = float(z["scale"]) * 1e3
    ref = json.load(open(DATA / "dense20_1_stratum_radiatum.ref.json"))
    src = np.load(DATA / ref["source"])
    cells = src["obst_myelin"].astype(bool)
    k = solid.shape[0] // cells.shape[0]
    cells = np.repeat(np.repeat(cells, k, axis=0), k, axis=1)
    if cells.shape != solid.shape or (cells & ~solid).any():
        raise SystemExit("source solid does not sit inside the filled solid")
    width = ndimage.distance_transform_edt(~solid) * 2.0 * scale_nm
    vmax = float(np.ceil(np.percentile(width[~solid], 99) / 10.0) * 10.0)
    img = plt.cm.Blues(np.clip(width / vmax, 0, 1) * 0.85 + 0.1)[..., :3].astype(np.float32)
    img[solid & ~cells] = FILL_GREY
    img[cells] = CELL_GREY
    if MYELIN:
        bare = np.repeat(np.repeat(src["obst_bare"].astype(bool), k, axis=0), k, axis=1)
        if (bare & ~cells).any():
            raise SystemExit("MY- source solid does not sit inside the MY+ source solid")
        myelin = cells & ~bare
        img[myelin] = MYELIN_GREY
        print(f"myelin drawn {MYELIN_GREY}: {100 * myelin.mean():.1f} % of the domain (MY+ cells and myelin {100 * cells.mean():.1f} %, "
              f"MY- {100 * bare.mean():.1f} %)")
    side_um = solid.shape[0] * scale_nm / 1000.0
    print(f"domain {solid.shape} at {scale_nm:g} nm ({side_um:g} um); ECS {100 * (~solid).mean():.1f} %, colour bar 0-{vmax:g} nm "
          f"(99th percentile of the width {np.percentile(width[~solid], 99):.1f} nm)")
    return np.transpose(img, (1, 0, 2)), side_um, vmax


def style(ax):
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")


def colour_bar(fig, cax, vmax):
    cmap = mpl.colors.ListedColormap(plt.cm.Blues(np.linspace(0.1, 0.95, 256)))
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(0, vmax)), cax=cax)
    cb.set_label("ECS width (nm)", labelpad=2.0)
    cb.outline.set_linewidth(LW)
    cb.ax.tick_params(width=LW, length=2.0, pad=1.5)
    style(cb.ax)


def journal(img, side_um, vmax):
    """Both maps in lattice units with their own colour bars, as the journal panels."""
    n_lat = img.shape[0]
    w = LEFT + SIDE + CB_GAP + CB_W + RIGHT
    h = TITLE + SIDE + XLAB + TITLE + SIDE + XLAB_WIN + LEG_GAP + LEG
    fig = plt.figure(figsize=(w, h), facecolor="white")

    def axes(x, y, aw, ah):
        return fig.add_axes([x / w, 1.0 - (y + ah) / h, aw / w, ah / h])

    px = n_lat / side_um
    x0, n = (int(round(v * px)) for v in WIN_UM)
    for k, (title, extent, sub, ticks) in enumerate((
            ("S. radiatum, repeat 1 (MY+)", [0, n_lat, 0, n_lat], img, [0, 2000, 4000]),
            ("2 \u00d7 2 \u00b5m window", [x0, x0 + n, x0, x0 + n], img[x0:x0 + n, x0:x0 + n], [x0, x0 + n // 2, x0 + n]))):
        y = TITLE + k * (SIDE + XLAB + TITLE)
        ax = axes(LEFT, y, SIDE, SIDE)
        ax.imshow(sub, extent=extent, origin="lower", aspect="equal", interpolation="antialiased" if k == 0 else "nearest")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("$\\mathit{x}$ (lattice)")
        ax.set_ylabel("$\\mathit{y}$ (lattice)", labelpad=1.0)
        ax.set_title(title)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        style(ax)
        if k == 0:
            ax.add_patch(mpl.patches.Rectangle((x0, x0), n, n, fill=False, edgecolor="black", lw=0.8))
        else:
            bar = 0.5 * px
            bx, by = x0 + 0.06 * n, x0 + 0.07 * n
            ax.plot([bx, bx + bar], [by, by], color="black", lw=1.6, solid_capstyle="butt")
            ax.text(bx + bar / 2, by + 0.03 * n, "0.5 \u00b5m", ha="center", va="bottom")
        colour_bar(fig, axes(LEFT + SIDE + CB_GAP, y, CB_W, SIDE), vmax)
    if not LEGEND:
        return fig, w, h
    yl = TITLE + SIDE + XLAB + TITLE + SIDE + XLAB_WIN + LEG_GAP
    lax = axes(0.05, yl, w - 0.05, LEG)
    lax.set_axis_off()
    handles = [mpl.patches.Patch(facecolor=str(CELL_GREY), label="Coarse processes and myelin"),
               mpl.patches.Patch(facecolor=str(FILL_GREY), label="Fine processes (fill)")]
    lax.legend(handles=handles, loc="upper left", ncol=1, frameon=False, handlelength=1.2, handleheight=0.9, borderaxespad=0.0,
               borderpad=0.0, handletextpad=0.4, labelspacing=0.3)
    return fig, w, h


def main():
    img, side_um, vmax = domain()
    if STYLE == "journal":
        fig, w, h = journal(img, side_um, vmax)
        return finish(fig, w, h)
    w = LEFT + SIDE + CB_GAP + CB_W + RIGHT
    h = TITLE + SIDE + XLAB + TITLE + SIDE + LEG_GAP + LEG
    fig = plt.figure(figsize=(w, h), facecolor="white")

    def axes(x, y, aw, ah):
        return fig.add_axes([x / w, 1.0 - (y + ah) / h, aw / w, ah / h])

    ax = axes(LEFT, TITLE, SIDE, SIDE)
    ax.imshow(img, extent=[0, side_um, 0, side_um], origin="lower", aspect="equal", interpolation="antialiased")
    ax.set_xticks([0, 10, 20])
    ax.set_yticks([0, 10, 20])
    ax.set_xlabel("$\\mathit{x}$ (\u00b5m)")
    ax.set_ylabel("$\\mathit{y}$ (\u00b5m)", labelpad=1.0)
    ax.set_title("S. radiatum, geometry 1 (MY+)")
    style(ax)
    x0, n = WIN_UM
    ax.add_patch(mpl.patches.Rectangle((x0, x0), n, n, fill=False, edgecolor="black", lw=0.8))
    cmap = mpl.colors.ListedColormap(plt.cm.Blues(np.linspace(0.1, 0.95, 256)))
    cax = axes(LEFT + SIDE + CB_GAP, TITLE, CB_W, SIDE)
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(0, vmax)), cax=cax)
    cb.set_label("ECS width (nm)", labelpad=2.0)
    cb.outline.set_linewidth(LW)
    cb.ax.tick_params(width=LW, length=2.0, pad=1.5)
    style(cb.ax)

    yz = TITLE + SIDE + XLAB + TITLE
    axz = axes(LEFT, yz, SIDE, SIDE)
    px = img.shape[0] / side_um
    i0, m = int(round(x0 * px)), int(round(n * px))
    axz.imshow(img[i0:i0 + m, i0:i0 + m], extent=[x0, x0 + n, x0, x0 + n], origin="lower", aspect="equal", interpolation="nearest")
    axz.set_xticks([])
    axz.set_yticks([])
    axz.set_title("2 \u00d7 2 \u00b5m window")
    bx, by = x0 + 0.06 * n, x0 + 0.07 * n
    axz.plot([bx, bx + 0.5], [by, by], color="black", lw=1.6, solid_capstyle="butt")
    axz.text(bx + 0.25, by + 0.03 * n, "0.5 \u00b5m", ha="center", va="bottom")

    lax = axes(LEFT, yz + SIDE + LEG_GAP, SIDE + CB_GAP + CB_W + RIGHT, LEG)
    lax.set_axis_off()
    handles = [mpl.patches.Patch(facecolor=str(CELL_GREY), label="Coarse processes and myelin"),
               mpl.patches.Patch(facecolor=str(FILL_GREY), label="Fine processes (fill)")]
    lax.legend(handles=handles, loc="upper left", ncol=1, frameon=False, handlelength=1.2, handleheight=0.9, borderaxespad=0.0,
               borderpad=0.0, handletextpad=0.4, labelspacing=0.3)
    finish(fig, w, h)


def finish(fig, w, h):
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    inside = bb.x0 >= -1e-3 and bb.y0 >= -1e-3 and bb.x1 <= w + 1e-3 and bb.y1 <= h + 1e-3
    stem = f"Fig1c_domain_and_window_{w:.2f}x{h:.2f}in"
    print(f"{stem}: ink {bb.x0:.3f}-{bb.x1:.3f} x {bb.y0:.3f}-{bb.y1:.3f} in of {w:.2f} x {h:.2f}" + ("" if inside else "  CLIPPED"))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".png", {"dpi": 1000}), (".svg", {"dpi": 900}), (".pdf", {"dpi": 900}),
                    (".tiff", {"dpi": 900, "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(OUT / f"{stem}{ext}", facecolor="white", **kw)
    plt.close(fig)


if __name__ == "__main__":
    main()
