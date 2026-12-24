#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Supplementary Figure 5: the same within-repeat 2x2 and Holm(4) tests as Fig 5f.
Missing measurements remain undefined; only missing runs invalidate the input tree.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator

from firing_rate_group_comparison import (
    AXIS_LW, DPI, FONT_PT, XPOS, draw_group, draw_effects, draw_brackets, sig_stars,
)
from s5_inputs import GROUPS, XTICK_SHORT, RunIndex, output_dir
from s5_stats import CONTRASTS, analyse, to_matrix, write_results

ROOT_DEFAULT = os.environ.get("S5_INPUT_ROOT")
OUT_DIR = os.environ.get("FIG_OUT_DIR")

CONN_KEYS = {
    "plv_pyr_theta", "plv_pyr_gamma", "plv_int_theta", "plv_int_gamma",
    "pac_mi", "ppc_pyr_theta", "ppc_int_theta",
}

METRICS = [
    ("fr_pyr", "A1", "firing_rate.pyramidal.mean", r"FR$_{pyr}$ (Hz)"),
    ("fr_int", "A2", "firing_rate.interneuron.mean", r"FR$_{int}$ (Hz)"),
    ("fr_pop", "A3", "firing_rate.population.total_spike_rate_hz",
     "Population FR (Hz)"),
    ("isi_cv_pyr", "B1", "isi_cv.pyramidal.cv_mean", r"ISI-CV$_{pyr}$"),
    ("isi_cv_int", "B2", "isi_cv.interneuron.cv_mean", r"ISI-CV$_{int}$"),
    ("isi_mean_pyr", "B3", "isi_cv.pyramidal.isi_mean_ms",
     r"Mean ISI$_{pyr}$ (ms)"),
    ("psd_delta", "C1", "psd_band_power.band_power.delta",
     r"LFP $\delta$ power ($\mu$V$^2$)"),
    ("psd_theta", "C2", "psd_band_power.band_power.theta",
     r"LFP $\theta$ power ($\mu$V$^2$)"),
    ("psd_beta", "C3", "psd_band_power.band_power.beta",
     r"LFP $\beta$ power ($\mu$V$^2$)"),
    ("psd_gamma", "C4", "psd_band_power.band_power.gamma",
     r"LFP $\gamma$ power ($\mu$V$^2$)"),
    ("plv_pyr_theta", "D1", "phase_locking.pyramidal.theta.plv",
     r"PLV$_{pyr}$ ($\theta$)"),
    ("plv_pyr_gamma", "D2", "phase_locking.pyramidal.gamma.plv",
     r"PLV$_{pyr}$ ($\gamma$)"),
    ("plv_int_theta", "D3", "phase_locking.interneuron.theta.plv",
     r"PLV$_{int}$ ($\theta$)"),
    ("plv_int_gamma", "D4", "phase_locking.interneuron.gamma.plv",
     r"PLV$_{int}$ ($\gamma$)"),
    ("pac_mi", "D5", "pac.mi", "PAC (MI)"),
    ("fano_pyr", "E1", "fano.pyramidal.per_cell_median", r"Fano$_{pyr}$"),
    ("fano_int", "E2", "fano.interneuron.per_cell_median", r"Fano$_{int}$"),
    ("ppc_pyr_theta", "F1", "phase_locking.pyramidal.theta.ppc",
     r"PPC$_{pyr}$ ($\theta$)"),
    ("ppc_int_theta", "F2", "phase_locking.interneuron.theta.ppc",
     r"PPC$_{int}$ ($\theta$)"),
]


def dig(obj, dotted):
    for part in dotted.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return np.nan
        obj = obj[part]
    return np.nan if obj is None else float(obj)


def load_table(root):
    index = RunIndex(root)
    table = {k: {g: {} for g in GROUPS} for k, _, _, _ in METRICS}
    for g, rid, summary in index.summaries():
        for key, _pid, path, _lab in METRICS:
            table[key][g][rid] = dig(summary, path)
    return table, index.blocks


def plot_metric(mat, ylabel, title, out_noext, res, fig_h=2.45, fig_w=2.15,
                anova_box=True):
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    gs = GridSpec(1, 1, figure=fig, left=0.315, right=0.975, top=0.685 if anova_box else 0.90, bottom=0.235)
    ax = fig.add_subplot(gs[0])

    finite = mat[np.isfinite(mat)]
    y_hi = float(finite.max()) if finite.size else 1.0
    y_lo = min(0.0, float(finite.min())) if finite.size else 0.0
    if not finite.size:
        ax.set_yticks([])
    span = max(y_hi - y_lo, 1e-12)

    for g in GROUPS:
        draw_group(ax, mat, g, span)

    p_adj = res["p_adj"]
    n_sig = sum(1 for p in p_adj if sig_stars(p) not in ("ns", "n/a"))
    head = span * (0.17 + 0.17 * n_sig)
    bottom = y_lo - span * 0.04
    # Keep points exactly at zero visible; PPC can also be negative.
    if finite.size and float(finite.min()) > 0.0:
        bottom = max(bottom, 0.0)
    ax.set_ylim(bottom, y_hi + head)
    draw_brackets(ax, CONTRASTS, p_adj, y_hi + span * 0.06, span * 0.17)

    if anova_box:
        # Keep the annotation outside the data: low-myelin observations may
        # sit very close to zero and were occluded by the former inset.
        box = fig.add_axes([0.205, 0.79, 0.75, 0.18])
        box.axis("off")
        draw_effects(box, res["effects"])

    ax.set_xlim(-0.6, 4.2)
    ax.set_xticks([XPOS[g] for g in GROUPS])
    ax.set_xticklabels([XTICK_SHORT[g] for g in GROUPS], rotation=45, ha="right")
    ax.set_ylabel(ylabel, fontsize=FONT_PT, fontweight="bold", labelpad=2)
    ax.set_title(title, fontsize=FONT_PT, fontweight="bold", pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=AXIS_LW, length=2.5, labelsize=FONT_PT)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    fig.savefig(f"{out_noext}.png", dpi=DPI, bbox_inches=None, facecolor="white")
    fig.savefig(f"{out_noext}.svg", bbox_inches=None, facecolor="white")
    plt.close(fig)


BANDS = (("psd_delta", r"$\delta$"), ("psd_theta", r"$\theta$"), ("psd_beta", r"$\beta$"), ("psd_gamma", r"$\gamma$"))


def _main_power(ax, mat, res):
    """One band in 10^3 uV^2; the low-low bracket sits just above its own data, the others above the high groups."""
    mat = mat / 1000.0
    y_hi = float(np.nanmax(mat))
    for g in GROUPS:
        draw_group(ax, mat, g, y_hi)
    step, level = y_hi * 0.155, y_hi * 1.05
    for pair, p in zip(CONTRASTS, res["p_adj"]):
        if pair[0].endswith("_low") and pair[1].endswith("_low"):
            low = mat[:, [GROUPS.index(pair[0]), GROUPS.index(pair[1])]]
            draw_brackets(ax, [pair], [p], float(np.nanmax(low)) + y_hi * 0.06, step)
        else:
            level += step * draw_brackets(ax, [pair], [p], level, step)
    ax.set_ylim(0.0, level + y_hi * 0.03)
    ax.set_yticks([t for t in MaxNLocator(4, steps=[1, 2, 3, 5, 10]).tick_values(0, y_hi) if t <= y_hi])
    ax.set_xlim(-0.6, 4.2)
    ax.set_xticks([XPOS[g] for g in GROUPS])
    ax.set_xticklabels([XTICK_SHORT[g] for g in GROUPS], rotation=45, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=AXIS_LW, length=2.5, labelsize=FONT_PT)


def plot_main_bands(mats, results, out_noext, fig_w, fig_h):
    """Main Fig 5: the four band powers side by side, one y title, margins in inches, no p boxes."""
    left, right, gap, top, bottom = 0.40, 0.04, 0.22, 0.17, 0.55
    w = (fig_w - left - right - 3 * gap) / 4
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    for k, (key, label) in enumerate(BANDS):
        ax = fig.add_axes([(left + k * (w + gap)) / fig_w, bottom / fig_h, w / fig_w, (fig_h - top - bottom) / fig_h])
        _main_power(ax, mats[key], results[key])
        ax.set_title(label, fontsize=FONT_PT + 1, fontweight="bold", pad=2)
        if k == 0:
            ax.set_ylabel(r"LFP power (10$^3$ $\mu$V$^2$)", fontsize=FONT_PT, fontweight="bold", labelpad=2)
    fig.patch.set_facecolor("white")
    fig.savefig(f"{out_noext}.png", dpi=DPI, bbox_inches=None, facecolor="white")
    fig.savefig(f"{out_noext}.svg", bbox_inches=None, facecolor="white")
    plt.close(fig)


def plot_main_beta(mat, res, out_noext, fig_w, fig_h=2.5 * 2 / 3):
    """Main Fig 5j: beta power in the style and height of Fig 5i (margins in inches, no p box, no title)."""
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    ax = fig.add_axes([0.36 / fig_w, 0.55 / fig_h, 1.0 - 0.40 / fig_w, 1.0 - 0.61 / fig_h])
    _main_power(ax, mat, res)
    ax.set_ylabel(r"LFP $\beta$ power (10$^3$ $\mu$V$^2$)", fontsize=FONT_PT, fontweight="bold", labelpad=2)
    fig.patch.set_facecolor("white")
    fig.savefig(f"{out_noext}.png", dpi=DPI, bbox_inches=None, facecolor="white")
    fig.savefig(f"{out_noext}.svg", bbox_inches=None, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Section 5 全指标四组对比面板（统计与画法同主图）")
    ap.add_argument("--root", default=ROOT_DEFAULT, help="含 experimental_group_*/run_* 的根目录")
    ap.add_argument("--only", default="", help="逗号分隔的 metric key，只画这些")
    ap.add_argument("--height", type=float, default=2.45, help="单面板高(in)")
    ap.add_argument("--width", type=float, default=2.15, help="单面板宽(in)")
    ap.add_argument("--no-anova-box", action="store_true", help="不在面板内标注重复内对比 p")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    table, blocks = load_table(args.root)
    wanted = {s.strip() for s in args.only.split(",") if s.strip()}
    if wanted - table.keys():
        ap.error(f"Unknown metrics: {sorted(wanted - table.keys())}")
    out_dir = output_dir(args.root, OUT_DIR)
    (out_dir / "connectivity").mkdir(parents=True, exist_ok=True)
    results, metadata = {}, {}
    for key, pid, path, ylabel in METRICS:
        if wanted and key not in wanted:
            continue
        mat = to_matrix(table, key, blocks)
        results[key] = analyse(mat, blocks)
        metadata[key] = {"panel": pid, "json_path": path}
        dest = out_dir / "connectivity" if key in CONN_KEYS else out_dir
        counts = np.isfinite(mat).sum(axis=0)
        title = (f"n={len(blocks)} repeats" if np.all(counts == len(blocks))
                 else "n=" + "/".join(map(str, counts)) + " by group")
        plot_metric(mat, ylabel, title, dest / f"{pid}_{key}", results[key],
                    fig_h=args.height, fig_w=args.width,
                    anova_box=not args.no_anova_box)
        # S5_FIG5J_W (inches) also writes the main-figure version; unset draws the supplementary panels only.
        if key == "psd_beta" and os.environ.get("S5_FIG5J_W"):
            plot_main_beta(mat, results[key], out_dir / "J_beta_power", float(os.environ["S5_FIG5J_W"]))
    # S5_FIG5BANDS_W (inches): the four-band main-figure panel
    if os.environ.get("S5_FIG5BANDS_W") and all(k in results for k, _ in BANDS):
        plot_main_bands({k: to_matrix(table, k, blocks) for k, _ in BANDS}, results, out_dir / "J_band_power",
                        float(os.environ["S5_FIG5BANDS_W"]), float(os.environ.get("S5_FIG5BANDS_H", 2.5 * 2 / 3)))
    write_results(out_dir / "s5_all_metrics", results, metadata)


if __name__ == "__main__":
    main()
