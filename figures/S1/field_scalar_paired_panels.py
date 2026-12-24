#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import _tiff_export_patch  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib import patches
from matplotlib.lines import Line2D
from scipy import stats

_SCRIPT_DIR = Path(__file__).resolve().parent
S1_DIR = _SCRIPT_DIR.parent
OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", _SCRIPT_DIR))
CSV_PATH = Path(os.environ.get("S1_FIELD_CSV", S1_DIR / "field_scalar_pairing_summary.csv"))
PANELS = ("SO", "SP", "SR", "SLM")
LABEL_MY_PLUS = "Myelination (MY+)"
LABEL_MY_MINUS = "Demyelination (MY\u2212)"
LEGEND_LBL_PLUS = "MY+"
LEGEND_LBL_MINUS = "MY\u2212"

METRICS = [
    ("pressure_mean", "Mean ECS Pressure\n(equiv., a.u.)", 0.0, "field_pressure_comparison_all_layers", 1.6),
    ("velocity_x_absmean", "Mean |v_x| (\u03bcm/s)", 0.0, "field_velocity_x_comparison_all_layers", 1.6),
    ("velocity_y_absmean", "Mean |v_y| (\u03bcm/s)", 0.0, "field_velocity_y_comparison_all_layers", 1.6),
    ("vorticity_absmean", "Mean |Vorticity|\n(lattice units)", 0.0, "field_vorticity_comparison_all_layers", 1.6),
    ("peclet_mean", "Mean P\u00e9clet Number\n(a.u.)", 0.0, "field_peclet_comparison_all_layers", 1.6),
    ("reynolds_mean", "Mean Reynolds Number", 0.0, "field_reynolds_comparison_all_layers", 1.6),
]


def load_metric_all_layers(metric_key: str) -> dict[str, pd.DataFrame]:
    df = pd.read_csv(CSV_PATH)
    out = {}
    for layer in PANELS:
        sub = df[df["layer"] == layer].sort_values("repeat")
        out[layer] = pd.DataFrame({
            "Sample": sub["repeat"].to_numpy(int),
            "Before": sub[f"{metric_key}_myelin"].to_numpy(float),   # MY+
            "After": sub[f"{metric_key}_bare"].to_numpy(float),      # MY-
        })
    return out


def r_pretty(x, n=5):
    x = np.asarray(x, dtype=float)
    lo, hi = float(np.min(x)), float(np.max(x))
    if not np.isfinite(lo) or not np.isfinite(hi):
        return np.array([0.0])
    if hi <= lo:
        return np.array([lo])
    n = max(int(n), 1)
    cell = (hi - lo) / n
    if cell <= 0:
        return np.array([lo, hi])
    base = 10 ** np.floor(np.log10(cell))
    nd = cell / base
    u = 1 * base if nd < 1.5 else (2 * base if nd < 3 else (5 * base if nd < 7 else 10 * base))
    i, j = int(np.floor(lo / u)), int(np.ceil(hi / u))
    return np.arange(i, j + 1, dtype=float) * u


def run_paired_tests(before, after):
    before, after = np.asarray(before, float), np.asarray(after, float)
    diff = after - before
    sw = stats.shapiro(diff)
    shapiro_p = float(sw.pvalue)
    if shapiro_p >= 0.05:
        test = stats.ttest_rel(after, before)
        method, stat_name = "paired t-test", "t"
    else:
        test = stats.wilcoxon(after, before, zero_method="wilcox", alternative="two-sided",
                               method="auto", correction=False)
        method, stat_name = "Wilcoxon signed-rank", "V"
    return {"method": method, "shapiro_p": shapiro_p, "stat_name": stat_name,
            "stat": float(test.statistic), "p": float(test.pvalue),
            "mean_before": float(np.mean(before)), "sd_before": float(np.std(before, ddof=1)),
            "mean_after": float(np.mean(after)), "sd_after": float(np.std(after, ddof=1))}


def format_pval(p, digits=4):
    return f"< {10 ** (-digits):.{digits}g}" if p < 10 ** (-digits) else f"{p:.{digits}g}"


def draw_half_boxplot(ax, values, x_center, side, width, facecolor, edgecolor, linewidth=0.3, zbase=2):
    v = np.asarray(values, dtype=float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    st = mpl.cbook.boxplot_stats(v, whis=1.5)[0]
    whisker_low, whisker_high = float(st["whislo"]), float(st["whishi"])
    half_w = width / 2.0
    x_box_lo, x_box_hi = (x_center - half_w, x_center) if side == "l" else (x_center, x_center + half_w)
    ax.plot([x_center, x_center], [whisker_low, q1], color=edgecolor, linewidth=linewidth,
            solid_capstyle="round", solid_joinstyle="round", zorder=zbase)
    ax.plot([x_center, x_center], [q3, whisker_high], color=edgecolor, linewidth=linewidth,
            solid_capstyle="round", solid_joinstyle="round", zorder=zbase)
    rect = patches.Rectangle((x_box_lo, q1), x_box_hi - x_box_lo, q3 - q1, linewidth=linewidth,
                              edgecolor=edgecolor, facecolor=facecolor, alpha=1.0, zorder=zbase)
    ax.add_patch(rect)
    ax.plot([x_box_lo, x_box_hi], [med, med], color=edgecolor, linewidth=linewidth,
            solid_capstyle="round", solid_joinstyle="round", zorder=zbase)


def beeswarm_x(y, x_center, y_span, spread=0.028):
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0:
        return np.array([])
    order = np.argsort(y)
    x_out = np.zeros(n)
    scale = spread / max(float(y_span), 1e-12)
    min_r = spread * 0.88

    def too_close(xa, ya, placed):
        for xb, yb in placed:
            if (xa - xb) ** 2 + ((ya - yb) * scale) ** 2 < min_r ** 2:
                return True
        return False

    placed = []
    deltas = [0.0]
    for k in range(1, 22):
        d = k * spread * 0.18
        deltas.extend((-d, d))
    for idx in order:
        yi = float(y[idx])
        xb = x_center
        for delta in deltas:
            cand = x_center + delta
            if not too_close(cand, yi, placed):
                xb = cand
                break
        x_out[idx] = xb
        placed.append((xb, yi))
    return x_out


def needs_sci_notation(global_max: float) -> bool:
    """Same threshold matplotlib's own ScalarFormatter uses to decide whether a
    shared power-of-ten offset ('x10^-6' drawn once above the axis, Section 2
    T50/T90 style) is warranted, instead of repeating '1e-06' on every tick."""
    if not np.isfinite(global_max) or global_max <= 0:
        return False
    exp = int(np.floor(np.log10(global_max)))
    return exp <= -4 or exp >= 4


def plot_metric(metric_key: str, y_label: str, y_floor: float, out_stem: str, fig_width: float = 1.8):
    layer_data = load_metric_all_layers(metric_key)

    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["Arial"]
    mpl.rcParams["font.size"] = 8
    AXIS_LW = 0.8
    mpl.rcParams["axes.linewidth"] = AXIS_LW
    mpl.rcParams["svg.fonttype"] = "none"

    global_max = max(float(df[["Before", "After"]].values.max()) for df in layer_data.values())
    use_y_scientific = needs_sci_notation(global_max)
    # FIG_YMAX_FACTOR: more head room for the narrow wide-layout panels, whose legend otherwise sits on the SO marks
    y_axis_max = global_max * float(os.environ.get("FIG_YMAX_FACTOR", "1.15"))
    y_span = max(y_axis_max - y_floor, 1e-12)
    y_breaks = np.unique(np.concatenate([[y_floor], r_pretty(np.array([y_floor, y_axis_max]), n=5)]))

    col_before, col_after = "#A0A0A4", "#FF0000"
    SWARM_SPREAD, HALF_BOX_WIDTH = 0.028, 0.20

    fig = plt.figure(figsize=(fig_width, 2.6))
    wspace = 0.25 if fig_width >= 1.8 else (0.20 if fig_width >= 1.4 else 0.14)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0] * 4, wspace=wspace)
    show_flags = [(True, False), (False, False), (False, False), (False, True)]
    results = {}

    for i, name in enumerate(PANELS):
        ax = fig.add_subplot(gs[0, i])
        show_y, show_leg = show_flags[i]
        df = layer_data[name]
        before, after = df["Before"].to_numpy(float), df["After"].to_numpy(float)
        res = run_paired_tests(before, after)
        results[name] = res

        y_max_data = float(max(before.max(), after.max()))
        if res["p"] < 0.001:
            sig_label = "***"
        elif res["p"] < 0.01:
            sig_label = "**"
        elif res["p"] < 0.05:
            sig_label = "*"
        else:
            sig_label = "ns"

        x_before_pts = beeswarm_x(before, 0.8, y_span, spread=SWARM_SPREAD)
        x_after_pts = beeswarm_x(after, 1.2, y_span, spread=SWARM_SPREAD)
        for bi, ai, xbi, xai in zip(before, after, x_before_pts, x_after_pts):
            ax.plot([xbi, xai], [bi, ai], color="#808080", alpha=0.5, linewidth=0.5,
                    solid_capstyle="round", zorder=1)

        draw_half_boxplot(ax, before, 0.7, "l", HALF_BOX_WIDTH, col_before, "black", 0.3, zbase=2)
        draw_half_boxplot(ax, after, 1.3, "r", HALF_BOX_WIDTH, col_after, "black", 0.3, zbase=2)
        ax.scatter(x_before_pts, before, c=col_before, s=10, alpha=0.8, edgecolors="#333333",
                   linewidths=0.35, zorder=12, marker="o")
        ax.scatter(x_after_pts, after, c=col_after, s=10, alpha=0.8, edgecolors="#333333",
                   linewidths=0.35, zorder=12, marker="^")

        for xv, vals, c, mk in ((0.8, before, col_before, "o"), (1.2, after, col_after, "^")):
            m, sd = float(vals.mean()), float(vals.std(ddof=1))
            ax.scatter(xv, m, s=25, facecolors="white", edgecolors=c, linewidths=1.0, alpha=0.5,
                       zorder=14, marker=mk)
            ax.plot([xv, xv], [m - sd, m + sd], color=c, linewidth=0.5, solid_capstyle="round", zorder=13)

        ax.set_xlim(0.52, 1.5)
        ax.set_xticks([1.0])
        ax.set_xticklabels([name], rotation=45, ha="right")
        ax.set_ylim(y_floor, y_axis_max)
        ax.set_yticks(y_breaks)
        if use_y_scientific:
            ax.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter(useMathText=True))
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        else:
            ax.set_yticklabels([f"{t:g}" for t in y_breaks])
        ax.plot([0.8, 1.2], [y_max_data * 1.08, y_max_data * 1.08], color="black", linewidth=0.5,
                solid_capstyle="round", zorder=6)
        ax.text(1.0, y_max_data * 1.10, sig_label, ha="center", va="center", fontsize=8,
                fontweight="bold", color="black", zorder=7)
        ax.set_xlabel("")
        if show_y:
            ax.set_ylabel(y_label, fontsize=8, fontweight="bold", fontfamily="Arial")
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_linewidth(AXIS_LW); sp.set_color("black")
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.tick_params(axis="y", which="major", labelsize=8, width=AXIS_LW, length=3.5, colors="black")
            for lb in ax.get_yticklabels():
                lb.set_fontfamily("Arial"); lb.set_fontweight("bold"); lb.set_color("black")
            ax.tick_params(axis="x", width=AXIS_LW, length=3.5, colors="black")
        else:
            ax.set_ylabel("")
            ax.spines["left"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.spines["top"].set_visible(False)
            ax.spines["bottom"].set_linewidth(AXIS_LW); ax.spines["bottom"].set_color("black")
            ax.tick_params(axis="y", left=False, labelleft=False, length=0)
            ax.tick_params(axis="x", width=AXIS_LW, length=3.5, colors="black")
        for lb in ax.get_xticklabels():
            lb.set_fontfamily("Arial"); lb.set_fontweight("bold"); lb.set_fontsize(8); lb.set_color("black")
        ax.grid(False)
        ax.set_facecolor("white")

        if show_leg:
            handles = [
                Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=col_before,
                       markeredgecolor=col_before, markersize=3, alpha=0.8, label=LEGEND_LBL_PLUS),
                Line2D([0], [0], marker="^", linestyle="None", markerfacecolor=col_after,
                       markeredgecolor=col_after, markersize=3, alpha=0.8, label=LEGEND_LBL_MINUS),
            ]
            leg = ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.025),
                             frameon=False, ncol=2, fontsize=8, handletextpad=0.3, columnspacing=0.8)
            for t in leg.get_texts():
                t.set_fontfamily("Arial")

    fig.patch.set_facecolor("white")
    left_margin = min(0.30, 0.22 / fig_width)
    plt.subplots_adjust(left=left_margin, right=0.98, top=0.88, bottom=0.26)
    png_file = OUT_DIR / f"{out_stem}.png"
    svg_file = OUT_DIR / f"{out_stem}.svg"
    fig.savefig(png_file, dpi=600, facecolor="white", edgecolor="none", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(svg_file, facecolor="white", edgecolor="none", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    print(f"\n========== {metric_key}: paired tests (MY- vs MY+, n=8/layer, field-derived) ==========")
    for nm in PANELS:
        r = results[nm]
        print(f"--- {nm} ---  {r['method']} (Shapiro p={format_pval(r['shapiro_p'])}), "
              f"{r['stat_name']}={r['stat']:.4g}, p={format_pval(r['p'])}, "
              f"MY+ {r['mean_before']:.4g}\u00b1{r['sd_before']:.4g}, "
              f"MY- {r['mean_after']:.4g}\u00b1{r['sd_after']:.4g}")
    print(f"Saved: {png_file}")
    return results


if __name__ == "__main__":
    all_results = {}
    keep = [k for k in os.environ.get("S1_FIELD_METRICS", "").split(",") if k]
    for metric_key, y_label, y_floor, out_stem, fig_width in [m for m in METRICS if not keep or m[0] in keep]:
        # S1_FIELD_FIG_WIDTH: canvas width for wide-layout layout, the fonts unchanged
        all_results[metric_key] = plot_metric(metric_key, y_label, y_floor, out_stem,
                                              fig_width=float(os.environ.get("S1_FIELD_FIG_WIDTH", fig_width)))
