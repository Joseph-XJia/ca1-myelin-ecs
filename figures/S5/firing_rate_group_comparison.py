#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 5f: mean (or median) firing rate across all cells, including silent cells.

The same repeat ID shares network and input seeds across the four conditions.
Use paired, two-sided within-repeat contrasts, with Holm(4) per cell type.
G1/G2 denote the two glial compositions (storage prefixes normal/csds).
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.gridspec import GridSpec

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
import _tiff_export_patch  # noqa: F401

from s5_inputs import GROUPS, XTICK_SHORT, RunIndex, output_dir
from s5_stats import CONTRASTS, analyse, to_matrix, write_results
from spike_train_qc import load_sim_spike_trains

S5_ROOT_DEFAULT = os.environ.get("S5_INPUT_ROOT")
OUT_DIR = os.environ.get("FIG_OUT_DIR")
DPI = 1000

COLORS = {"normal_low": "#9EC9E2", "csds_low": "#F4B183",
          "normal_high": "#1F5C8B", "csds_high": "#C9500E"}
XPOS = {"normal_low": 0.0, "csds_low": 1.0, "normal_high": 2.6, "csds_high": 3.6}
CELL_TYPES = [("pyramidal", "Pyramidal"), ("interneuron", "Interneuron")]

FONT_PT = 7
AXIS_LW = 0.8
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT_PT, "font.weight": "bold",
    "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT,
    "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
    "legend.fontsize": FONT_PT,
    "axes.linewidth": AXIS_LW, "axes.labelweight": "bold",
    "axes.titleweight": "bold", "svg.fonttype": "none",
})


def load_group_rates(s5_root, stat="mean"):
    agg = np.mean if stat == "mean" else np.median
    raw = {ct: {g: {} for g in GROUPS} for ct, _ in CELL_TYPES}
    index = RunIndex(s5_root)
    for g, rid, mat in index.files("sim_spike_trains", "mat"):
        cells_by_type, total_ms, _ = load_sim_spike_trains(mat, verbose=False)
        for ct, _ in CELL_TYPES:
            rates = [s.size * 1000.0 / total_ms for s in cells_by_type[ct]]
            raw[ct][g][rid] = float(agg(rates))
    return raw, index.blocks


def sig_stars(p):
    if not np.isfinite(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def draw_box(ax, values, x_center, width, facecolor, edgecolor="black", lw=0.5,
             zbase=2):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    st = mpl.cbook.boxplot_stats(v, whis=1.5)[0]
    lo, hi = float(st["whislo"]), float(st["whishi"])
    half = width / 2.0
    ax.plot([x_center, x_center], [lo, q1], color=edgecolor, lw=lw,
            solid_capstyle="round", zorder=zbase)
    ax.plot([x_center, x_center], [q3, hi], color=edgecolor, lw=lw,
            solid_capstyle="round", zorder=zbase)
    ax.add_patch(patches.Rectangle((x_center - half, q1), width, q3 - q1,
                                   linewidth=lw, edgecolor=edgecolor,
                                   facecolor=facecolor, alpha=0.85, zorder=zbase))
    ax.plot([x_center - half, x_center + half], [med, med], color=edgecolor,
            lw=lw * 1.6, solid_capstyle="round", zorder=zbase + 0.1)


def beeswarm_x(y, x_center, y_span, spread=0.06):
    y = np.asarray(y, dtype=float)
    n = y.size
    if n == 0:
        return np.array([])
    order = np.argsort(y)
    x_out = np.zeros(n)
    scale = spread / max(float(y_span), 1e-12)
    min_r = spread * 0.9
    placed = []
    deltas = [0.0]
    for k in range(1, 22):
        d = k * spread * 0.2
        deltas.extend((-d, d))
    for idx in order:
        yi = float(y[idx])
        xb = x_center
        for delta in deltas:
            cand = x_center + delta
            if all((cand - xb2) ** 2 + ((yi - yb2) * scale) ** 2 >= min_r ** 2
                   for xb2, yb2 in placed):
                xb = cand
                break
        x_out[idx] = xb
        placed.append((xb, yi))
    return x_out


def draw_group(ax, mat, group, span, point_size=6, mean_size=12):
    """Descriptive layer only: never put a missing measurement at zero."""
    vals = mat[:, GROUPS.index(group)]
    vals = vals[np.isfinite(vals)]
    x0 = XPOS[group]
    if not vals.size:
        ax.text(x0, 0.5, "N/A", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=FONT_PT - 1, color="0.45")
        return
    draw_box(ax, vals, x0, 0.50, COLORS[group], "black", 0.5, zbase=2)
    ax.scatter(beeswarm_x(vals, x0, span), vals, c=COLORS[group], s=point_size,
               alpha=0.95, edgecolors="#333333", linewidths=0.3, zorder=12)
    mean = float(vals.mean())
    if vals.size > 1:
        sd = float(vals.std(ddof=1))
        ax.plot([x0, x0], [mean - sd, mean + sd], color="black", lw=0.5,
                solid_capstyle="round", zorder=13)
    ax.scatter([x0], [mean], s=mean_size, facecolors="white", edgecolors="black",
               linewidths=0.6, zorder=14, marker="D")


def draw_effects(ax, effects):
    lines = []
    for lab, key in (("Myel.", "myelination"), ("Glial comp.", "glial_composition"),
                     ("Int.", "interaction")):
        p = effects[key]["p"]
        value = "N/A" if not np.isfinite(p) else ("< 0.001" if p < 0.001 else f"= {p:.3f}")
        lines.append(f"{lab} $p$ {value}")
    ax.text(0.03, 0.02, "\n".join(lines), transform=ax.transAxes, fontsize=FONT_PT,
            fontweight="bold", va="bottom", ha="left", zorder=25,
            bbox=dict(facecolor="white", edgecolor="0.5", linewidth=0.4,
                      boxstyle="round,pad=0.2", alpha=0.9))


def draw_brackets(ax, pairs, p_adj, y_start, y_step, lw=0.5):
    drawn = 0
    for (g1, g2, _), p in zip(pairs, p_adj):
        star = sig_stars(p)
        if star in ("ns", "n/a"):
            continue
        y = y_start + drawn * y_step
        x1, x2 = XPOS[g1], XPOS[g2]
        y_bar = y + y_step * 0.18
        ax.plot([x1, x1, x2, x2],
                [y, y_bar, y_bar, y],
                color="black", lw=lw, solid_capstyle="round", zorder=20,
                clip_on=False)
        ax.annotate(star, xy=((x1 + x2) / 2.0, y_bar), xytext=(0, -1.5),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=FONT_PT, fontweight="bold", zorder=21,
                    annotation_clip=False)
        drawn += 1
    return drawn


def plot_all(raw, blocks, stat, fig_h, ratio, out_noext,
             paired_lines=False, anova_box=False,
             compact=False):
    fig_w = fig_h * ratio
    if compact:
        fig_w *= 0.5 * 4 / 5
        fig_h *= 4 / 5
        # S5_FIG5F_H (inches) sets the height of the compact panel; unset keeps 2.08 in.  Margins are in inches,
        # so the axes take the change.
        fig_h = float(os.environ.get("S5_FIG5F_H", fig_h))
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    if compact:
        gs = GridSpec(1, len(CELL_TYPES), figure=fig, wspace=0.42,
                      left=0.46 / fig_w, right=1.0 - 0.04 / fig_w,
                      top=1.0 - 0.14 / fig_h, bottom=0.40 / fig_h)
    else:
        gs = GridSpec(1, len(CELL_TYPES), figure=fig, wspace=0.30,
                      left=0.095, right=0.985, top=0.90, bottom=0.20)

    results = {}
    for ci, (ct, ct_label) in enumerate(CELL_TYPES):
        ax = fig.add_subplot(gs[0, ci])
        mat = to_matrix(raw, ct, blocks)
        n = mat.shape[0]

        gi = {g: i for i, g in enumerate(GROUPS)}
        results[ct] = analyse(mat, blocks)
        p_show = results[ct]["p_adj"]

        y_hi = float(np.nanmax(mat))
        y_lo = min(0.0, float(np.nanmin(mat)))
        span = max(y_hi - y_lo, 1e-9)

        if paired_lines:
            for s_pref in ("normal", "csds"):
                x1, x2 = XPOS[f"{s_pref}_low"], XPOS[f"{s_pref}_high"]
                c1, c2 = gi[f"{s_pref}_low"], gi[f"{s_pref}_high"]
                for r in range(n):
                    ax.plot([x1, x2], [mat[r, c1], mat[r, c2]], color="#808080",
                            alpha=0.40, lw=0.4, solid_capstyle="round", zorder=1)

        for g in GROUPS:
            draw_group(ax, mat, g, span, point_size=7, mean_size=14)

        n_sig = sum(1 for p in p_show if sig_stars(p) not in ("ns", "n/a"))
        head = span * (0.10 + 0.095 * max(n_sig, 0))
        ax.set_ylim(y_lo - span * 0.04, y_hi + head)
        draw_brackets(ax, CONTRASTS, p_show, y_hi + span * 0.05, span * 0.095)

        if anova_box:
            draw_effects(ax, results[ct]["effects"])

        ax.set_xlim(-0.6, 4.2)
        ax.set_xticks([XPOS[g] for g in GROUPS])
        ax.set_xticklabels([XTICK_SHORT[g] for g in GROUPS], rotation=45, ha="right")
        stat_word = "mean" if stat == "mean" else "median"
        if compact:
            if ci == 0:
                ax.set_ylabel("Firing rate (Hz)", fontsize=FONT_PT,
                              fontweight="bold", labelpad=2)
            ax.set_title(ct_label, fontsize=FONT_PT, fontweight="bold", pad=2)
        else:
            ax.set_ylabel(f"Firing rate ({stat_word} across cells, Hz)",
                          fontsize=FONT_PT, fontweight="bold", labelpad=2)
            ax.set_title(f"{ct_label} (n={n} repeats)", fontsize=FONT_PT,
                         fontweight="bold", pad=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(width=AXIS_LW, length=2.5, labelsize=FONT_PT)
        ax.set_facecolor("white")

    fig.patch.set_facecolor("white")
    fig.savefig(f"{out_noext}.png", dpi=DPI, bbox_inches=None, facecolor="white")
    fig.savefig(f"{out_noext}.svg", bbox_inches=None, facecolor="white")
    fig.savefig(f"{out_noext}_preview.jpg", dpi=150, bbox_inches=None,
                facecolor="white")

    from matplotlib import font_manager
    resolved = font_manager.findfont(
        font_manager.FontProperties(family=plt.rcParams["font.sans-serif"]))
    sizes = set()
    for ax in fig.get_axes():
        for t in ([ax.xaxis.label, ax.yaxis.label, ax.title]
                  + ax.get_xticklabels() + ax.get_yticklabels() + list(ax.texts)):
            if t.get_text():
                sizes.add(round(t.get_fontsize(), 2))
    print(f"\nfont resolved -> {os.path.basename(resolved)};  "
          f"font sizes present = {sorted(sizes)} pt")
    print(f"figure = {fig_w:g} x {fig_h:g} in (H:W = 1:{ratio:g})")
    plt.close(fig)
    return results


def main():
    ap = argparse.ArgumentParser(
        description="Section 5 四组放电率比较（箱线图+数据点+2x2区组析因统计）")
    ap.add_argument("--root", default=S5_ROOT_DEFAULT, help="S5 结果根目录")
    ap.add_argument("--stat", choices=("mean", "median"), default="mean",
                    help="每个 group x repeat 内对细胞取的种群统计量（默认 mean）")
    ap.add_argument("--test", choices=("ttest",), default="ttest", help="双侧配对 t")
    ap.add_argument("--paired-lines", action="store_true",
                    help="画同一 repeat 跨 myelination 的连线（展示区组配对结构）")
    ap.add_argument("--anova-box", action="store_true",
                    help="在面板内标注 2×2 重复内析因对比的三个 p 值")
    ap.add_argument("--primary", choices=("blocked",), default="blocked",
                    help="按共享种子的重复做 2×2 重复内对比")
    ap.add_argument("--height", type=float, default=2.6, help="图高(in)")
    ap.add_argument("--ratio", type=float, default=1.7, help="宽/高")
    ap.add_argument("--tag", default="", help="输出文件名后缀")
    ap.add_argument("--compact", action="store_true",
                    help="主图 (f) 格紧凑版：按英寸给边距，缩短纵轴标题与小标题")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    raw, blocks = load_group_rates(args.root, stat=args.stat)
    print(f"同一编号共享输入和网络种子；配对重复 = {blocks}")
    dest = output_dir(args.root, OUT_DIR)
    dest.mkdir(parents=True, exist_ok=True)
    if any(c in args.tag for c in "/\\"):
        ap.error("--tag must be a filename suffix")
    out = dest / f"firing_rate_group_comparison_{args.stat}{args.tag}"
    results = plot_all(raw, blocks, args.stat, args.height, args.ratio,
                       out, paired_lines=args.paired_lines,
                       anova_box=args.anova_box, compact=args.compact)
    write_results(out, results)
    print(f"\n已保存: {out}.(png/tiff/svg) + _preview.jpg")


if __name__ == "__main__":
    main()
