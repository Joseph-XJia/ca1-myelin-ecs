# -*- coding: utf-8 -*-
"""That layout keeps the flow panel and the four comparison panels at their printed size (its screenshot is at 100 px per inch: map side
164 px for 1.64 in, y axes of the comparison panels 156 px for 1.56 in) and stacks four scaled-down panels left of the flow panel.  Each
when the panels are stacked flush left.  Every text is Arial bold 7 pt; no panel letters.  The values are those of Fig 1d and 1e
(mean +- SD, n = 8 geometries per layer):
  area composition     Fig1d_area_composition_MYplus.csv (run_rev_fig1d_area.py); legend shortened to Coarse / Myelin / Fine / ECS
  ECS volume fraction  Fig1d_widths_MYplus.npz (run_rev_fig1d_composition.py), with the RTI values of Saghyan et al. (2012)
  width distribution   same cache, pooled medial-axis widths of the 32 MY+ geometries, 20 nm packing gap dashed
  myelin fraction      myelin_statistics_summary_<layer>.json (run_rev_fig1e_myelin.py), both bars from 0, as Fig 1e

    FIG1_COL_DATA=<dir> FIG_OUT_DIR=<dir> python run_fig1_column_panels.py"""
import csv
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REV = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("FIG1_COL_DATA", REV / "figures_data" / "thesis_fig4_1"))
OUT = Path(os.environ.get("FIG_OUT_DIR", REV / "Figures" / "Figure_1"))
FS, LW = 7.0, 0.6
LAYERS = ["SO", "SP", "SR", "SLM"]
# edges keep the pale SLM visible on white. : hues estimated from a screenshot of the schematic of panel (a)
# (SO #D4ACBC, SP #F0B088, SR #A6BCCB, SLM #F3DCCC); before that matplotlib's tab10, as Supplementary Fig 7a, b still use.
LAYER_COLOR = {"SO": "#D6A8BF", "SP": "#F7BEBE", "SR": "#CDD4E3", "SLM": "#F8ECE0", "All": "0.45"}
RTI = {"SO": 0.218, "SP": 0.127, "SR": 0.218}        # Saghyan et al. (2012), rat hippocampal slices
AREA_PARTS = [("coarse", "Coarse", "0.45"), ("myelin", "Myelin", "0.15"), ("fine", "Fine", "0.80"), ("ecs", "ECS", plt.cm.Blues(0.5))]
MY = [("MY\u2212", (1.0, 0.0, 0.0)), ("MY+", (160 / 255, 160 / 255, 164 / 255))]
GAP_NM = 20.0
W_COL, AX_LEFT, AX_RIGHT = 1.80, 0.46, 0.04       # panel width, y axis from the left edge, margin right of a full-width axes
HEIGHTS = {"area": 0.79, "volume": 1.03, "width": 0.94, "myelin": 0.94}
# 15:20 layout, the four as a 2 x 2 block (area | width over volume | myelin): FIG1_COL_W=1.77 FIG1_COL_H=0.92,1.00,0.92,1.00
W_COL = float(os.environ.get("FIG1_COL_W", W_COL))
if os.environ.get("FIG1_COL_H"):
    HEIGHTS = dict(zip(HEIGHTS, (float(v) for v in os.environ["FIG1_COL_H"].split(","))))
# 15:30 layout (cells 1.77 x 1.69 in): the legends of the two horizontal-bar panels above the axes, so the bars keep the full width
LEGEND_TOP = os.environ.get("FIG1_COL_LEGEND") == "top"
LEGEND_ROW = os.environ.get("FIG1_COL_LEGEND") == "row"
# its canvas and is `height` in high, so the four line up with the maps of (c) (title band above, tick labels and axis label below)
COL_AX = tuple(float(v) for v in os.environ["FIG1_COL_AX"].split(",")) if os.environ.get("FIG1_COL_AX") else None


def ax_rect(top, bottom, panel_h):
    """Top offset and height of the axes: as given by FIG1_COL_AX, else from the panel's own margins."""
    return COL_AX if COL_AX else (top, panel_h - top - bottom)

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": FS, "font.weight": "bold",
                     "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": FS, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.linewidth": LW,
                     "xtick.major.width": LW, "ytick.major.width": LW, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2.0, "svg.fonttype": "none",
                     "pdf.fonttype": 42, "axes.unicode_minus": True, "legend.frameon": False, "legend.borderaxespad": 0.0,
                     "legend.borderpad": 0.0, "legend.handletextpad": 0.3, "legend.labelspacing": 0.2})


class Panel:
    """Figure of w x h inches; axes placed in inches from its top-left corner."""

    def __init__(self, name, w, h):
        self.name, self.w, self.h = name, w, h
        self.fig = plt.figure(figsize=(w, h), facecolor="white")

    def ax(self, x, y, aw, ah):
        return self.fig.add_axes([x / self.w, 1.0 - (y + ah) / self.h, aw / self.w, ah / self.h])

    def save(self):
        self.fig.canvas.draw()
        bb = self.fig.get_tightbbox(self.fig.canvas.get_renderer())
        inside = bb.x0 >= -1e-3 and bb.y0 >= -1e-3 and bb.x1 <= self.w + 1e-3 and bb.y1 <= self.h + 1e-3
        stem = f"{self.name}_{self.w:.2f}x{self.h:.2f}in"
        OUT.mkdir(parents=True, exist_ok=True)
        for ext, kw in ((".png", {"dpi": 1000}), (".svg", {}), (".pdf", {}),
                        (".tiff", {"dpi": 900, "pil_kwargs": {"compression": "tiff_lzw"}})):
            self.fig.savefig(OUT / f"{stem}{ext}", facecolor="white", **kw)
        plt.close(self.fig)
        print(f"{stem}: ink {bb.x0:.3f}-{bb.x1:.3f} x {bb.y0:.3f}-{bb.y1:.3f} in of {self.w} x {self.h}"
              + ("" if inside else "  CLIPPED"))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def area_composition():
    keys = [k for k, _, _ in AREA_PARTS]
    vals = {s: [] for s in LAYERS}
    with open(DATA / "Fig1d_area_composition_MYplus.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            vals[r["layer"]].append([float(r[k]) for k in keys])
    v = np.array([vals[s] for s in LAYERS]) * 100.0          # layer, repeat, part
    assert v.shape[1] == 8
    mean, sd = v.mean(axis=1), v.std(axis=1, ddof=1)
    for i, s in enumerate(LAYERS):
        print(f"area {s}: " + ", ".join(f"{k} {mean[i, j]:.1f} +- {sd[i, j]:.1f}" for j, k in enumerate(keys)))

    p = Panel("Fig1_area_composition", W_COL, HEIGHTS["area"])
    if LEGEND_TOP:
        ax = p.ax(AX_LEFT, 0.34, W_COL - AX_LEFT - 0.08, HEIGHTS["area"] - 0.34 - 0.29)
    elif LEGEND_ROW:
        top, ah = ax_rect(0.17, 0.29, HEIGHTS["area"])
        ax = p.ax(AX_LEFT, top, W_COL - AX_LEFT - 0.08, ah)
    else:
        top, ah = ax_rect(0.02, 0.29, HEIGHTS["area"])
        ax = p.ax(AX_LEFT, top, W_COL - AX_LEFT - 0.60, ah)
    yy = np.arange(len(LAYERS))
    bar_h = 0.7
    left = np.zeros(len(LAYERS))
    bounds = []
    for j, (_, label, color) in enumerate(AREA_PARTS):
        ax.barh(yy, mean[:, j], left=left, height=bar_h, color=color, edgecolor="white", linewidth=0.4, label=label, zorder=2,
                xerr=sd[:, j], error_kw={"ecolor": "black", "elinewidth": 0.45, "capsize": 1.2, "capthick": 0.45, "zorder": 3})
        left += mean[:, j]
        bounds.append(left.copy())
    for row in range(len(LAYERS) - 1):
        for b in bounds[:-1]:
            ax.plot([b[row], b[row + 1]], [yy[row] + bar_h / 2, yy[row + 1] - bar_h / 2], color="black", linewidth=0.45, zorder=1.5,
                    clip_on=False, solid_capstyle="butt")
    ax.set_yticks(yy)
    ax.set_yticklabels(LAYERS)
    ax.invert_yaxis()
    ax.set_xlim(0, 100 + sd[:, -1].max() + 1)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Area fraction (%)")
    style(ax)
    if LEGEND_TOP:
        hs, ls = ax.get_legend_handles_labels()
        order = [0, 2, 1, 3]                                       # rows Coarse | Myelin, Fine | ECS
        ax.legend([hs[i] for i in order], [ls[i] for i in order], loc="lower left", bbox_to_anchor=(0.0, 1.04), ncol=2,
                  handlelength=0.8, handleheight=0.8, columnspacing=1.0)
    elif LEGEND_ROW:
        hs, ls = ax.get_legend_handles_labels()
        p.fig.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.02 / p.h), ncol=len(hs), handlelength=0.8,
                     handleheight=0.8, columnspacing=0.8)
    else:
        ax.legend(loc="upper left", bbox_to_anchor=(1.04, 1.0), handlelength=0.8, handleheight=0.8)
    p.save()


def ecs_volume_fraction(alpha):
    names = LAYERS + ["All"]
    vals = {s: np.array([alpha[(s, r)] for r in range(1, 9)]) for s in LAYERS}
    vals["All"] = np.concatenate([vals[s] for s in LAYERS])
    print("ECS volume fraction: " + ", ".join(f"{s} {vals[s].mean():.3f} +- {vals[s].std(ddof=1):.3f}" for s in names))

    p = Panel("Fig1_ecs_volume_fraction", W_COL, HEIGHTS["volume"])
    top, ah = ax_rect(0.05, 0.15, HEIGHTS["volume"])
    ax = p.ax(AX_LEFT, top, W_COL - AX_LEFT - AX_RIGHT, ah)
    xx = np.arange(len(names))
    ax.bar(xx, [vals[s].mean() for s in names], yerr=[vals[s].std(ddof=1) for s in names], width=0.62,
           color=[LAYER_COLOR[s] for s in names], edgecolor="black", linewidth=0.45, capsize=1.5,
           error_kw={"elinewidth": 0.5, "capthick": 0.5}, zorder=2)
    ax.scatter([names.index(s) for s in RTI], list(RTI.values()), marker="D", s=9, facecolor="white", edgecolor="black", linewidth=0.6,
               zorder=4, label="RTI (Saghyan et al., 2012)")
    ax.set_xticks(xx)
    ax.set_xticklabels(names)
    ax.tick_params(axis="x", length=0, pad=2.0)
    ax.set_ylim(0, 0.3)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_ylabel("ECS volume\nfraction (MY+)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=0.8)
    style(ax)
    p.save()


def width_distribution(w):
    allw = np.concatenate([w[(s, r)] for s in LAYERS for r in range(1, 9)])
    q = np.percentile(allw, [10, 50, 90])
    print(f"medial-axis width: {len(allw)} px, P10/P50/P90 {q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f} nm, below {GAP_NM:g} nm "
          f"{100 * (allw < GAP_NM - 1e-6).mean():.1f} %")

    p = Panel("Fig1_ecs_width_distribution", W_COL, HEIGHTS["width"])
    top, ah = ax_rect(0.03, 0.29, HEIGHTS["width"])
    ax = p.ax(AX_LEFT, top, W_COL - AX_LEFT - AX_RIGHT, ah)
    hi = float(np.percentile(allw, 99.5))
    ax.hist(allw, bins=np.arange(0, hi + 10, 10), weights=np.full(len(allw), 100.0 / len(allw)), color=LAYER_COLOR["All"],
            edgecolor="white", linewidth=0.3, zorder=2)
    top = ax.get_ylim()[1] * 1.3
    ax.set_ylim(0, top)
    ax.axvline(GAP_NM, color="black", ls="--", lw=0.7, zorder=3)
    ax.text(GAP_NM + 4.0, top * 0.99, f"{GAP_NM:.0f} nm", ha="left", va="top")
    ax.set_yticks(np.arange(0, top, 10))
    ax.set_xlim(0, hi)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Medial-axis ECS width (nm)")
    ax.set_ylabel("Medial-axis\nlength (%)")
    style(ax)
    p.save()


def myelin_fraction():
    data = np.full((len(LAYERS), 2, 8), np.nan)                 # layer, (MY-, MY+), repeat
    for i, s in enumerate(LAYERS):
        for st in json.load(open(DATA / f"myelin_statistics_summary_{s}.json", encoding="utf-8"))["statistics"]:
            data[i, 0, st["sim_index"] - 1] = st["myelin_volume_fraction"]["MYminus_percent"]
            data[i, 1, st["sim_index"] - 1] = st["myelin_volume_fraction"]["MYplus_percent"]
    assert not np.isnan(data).any()
    mean, sd = data.mean(axis=2), data.std(axis=2, ddof=1)
    print("myelin volume fraction: " + ", ".join(f"{s} MY- {mean[i, 0]:.2f} / MY+ {mean[i, 1]:.2f} %" for i, s in enumerate(LAYERS)))

    p = Panel("Fig1_myelin_volume_fraction", W_COL, HEIGHTS["myelin"])
    if LEGEND_TOP:
        ax = p.ax(AX_LEFT, 0.20, W_COL - AX_LEFT - AX_RIGHT, HEIGHTS["myelin"] - 0.20 - 0.29)
    elif LEGEND_ROW:
        top, ah = ax_rect(0.17, 0.29, HEIGHTS["myelin"])
        ax = p.ax(AX_LEFT, top, W_COL - AX_LEFT - AX_RIGHT, ah)
    else:
        top, ah = ax_rect(0.03, 0.29, HEIGHTS["myelin"])
        ax = p.ax(AX_LEFT, top, W_COL - AX_LEFT - 0.44, ah)
    yy = np.arange(len(LAYERS))
    bar_h = 0.75
    bars = {}
    for j in (1, 0):                                             # both bars from 0, MY- drawn over MY+
        label, color = MY[j]
        bars[label] = ax.barh(yy, mean[:, j], height=bar_h, color=color, edgecolor="white", linewidth=0.4, zorder=2 + 0.2 * (1 - j),
                              xerr=sd[:, j], error_kw={"ecolor": "0.2", "elinewidth": 0.45, "capsize": 1.15, "capthick": 0.35,
                                                       "zorder": 3})
    for row in range(len(LAYERS) - 1):
        for j in range(2):
            ax.plot([mean[row, j], mean[row + 1, j]], [yy[row] + bar_h / 2, yy[row + 1] - bar_h / 2], color="black", linewidth=0.45,
                    zorder=1.5, clip_on=False, solid_capstyle="butt")
    ax.set_yticks(yy)
    ax.set_yticklabels(LAYERS)
    ax.set_yticks(np.arange(len(LAYERS) - 1) + 0.5, minor=True)
    ax.tick_params(axis="y", which="minor", length=0)
    ax.grid(which="minor", axis="y", linestyle="--", linewidth=0.45, alpha=0.7, color="gray", zorder=0)
    ax.set_xlim(0, float(np.max(mean + sd)) * 1.15)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("Myelin volume fraction (%)")
    style(ax)
    if LEGEND_TOP:
        ax.legend([bars[l] for l, _ in MY], [l for l, _ in MY], loc="lower right", bbox_to_anchor=(1.0, 1.04), ncol=2,
                  handlelength=1.0, handleheight=1.0, columnspacing=1.0)
    elif LEGEND_ROW:
        p.fig.legend([bars[l] for l, _ in MY], [l for l, _ in MY], loc="upper center", bbox_to_anchor=(0.5, 1.0 - 0.02 / p.h), ncol=2,
                     handlelength=0.8, handleheight=0.8, columnspacing=0.8)
    else:
        ax.legend([bars[l] for l, _ in MY], [l for l, _ in MY], loc="upper left", bbox_to_anchor=(1.06, 1.0), handlelength=1.0,
                  handleheight=1.0)
    p.save()


def main():
    c = np.load(DATA / "Fig1d_widths_MYplus.npz", allow_pickle=True)
    alpha, w = c["alpha"].item(), c["w"].item()
    area_composition()
    ecs_volume_fraction(alpha)
    width_distribution(w)
    myelin_fraction()


if __name__ == "__main__":
    main()
