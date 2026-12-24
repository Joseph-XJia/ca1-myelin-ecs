#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 5i and nonlinear supplements. Pair by group and repeat, never CSV order.
The same paired contrasts and Holm family as Fig 5f apply to each metric.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

import _tiff_export_patch  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.special import nctdtrinc

from firing_rate_group_comparison import (
    AXIS_LW, DPI, FONT_PT, XPOS, draw_group, draw_effects, draw_brackets, sig_stars,
)
from s5_inputs import GROUPS, XTICK_SHORT, RunIndex, output_dir, repeat_id, aligned_repeats
from s5_stats import CONTRASTS, analyse, to_matrix, write_results

OUT_MAIN = os.environ.get("FIG_OUT_DIR")
OUT_SUPP = os.path.join(OUT_MAIN, "nonlinear_dynamics") if OUT_MAIN else None

MAIN_METRICS = [
    ("hurst", "Hurst exponent", "Long-range temporal correlation", 0.5,
     "0.5"),
    ("wavelet_ent", "Wavelet entropy", "Spectral energy dispersion", None, None),
]

SUPP_METRICS = [
    ("hurst", "I01", "Hurst exponent"),
    ("wavelet_ent", "I02", "Wavelet entropy"),
    ("permen", "I03", "Permutation entropy"),
    ("hfd", "I04", "Higuchi fractal dimension"),
    ("shannon", "I05", "Shannon entropy"),
    ("apen", "I06", "Approximate entropy"),
    ("rqa_det", "I07", "RQA determinism"),
    ("plzc", "I08", "Permutation LZ complexity"),
    ("rqa_lam", "I09", "RQA laminarity"),
    ("sampen", "I10", "Sample entropy"),
    ("hht_ent", "I11", "HHT spectral entropy"),
]

FOREST_METRICS = SUPP_METRICS + [
    ("rqa_rr", None, "RQA recurrence rate"),
    ("lzc", None, "Lempel-Ziv complexity"),
]


def load_table(index, path, keys):
    """No stale standalone CSV: every row must identify its batch, group and repeat."""
    table = {key: {g: {} for g in GROUPS} for key in keys}
    seen = {g: set() for g in GROUPS}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        fields = rows.fieldnames or []
        missing = {"group", "repeat", *keys} - set(fields)
        if missing or len(fields) != len(set(fields)):
            raise ValueError(f"Missing {missing} or duplicate nonlinear CSV columns: {fields}")
        for row in rows:
            index.check_auxiliary(path, row.get("source_batch"))
            g, r = row["group"], repeat_id(row["repeat"])
            if g not in GROUPS or r in seen[g]:
                raise ValueError(f"Unknown or duplicate condition: {g} r{r}")
            seen[g].add(r)
            for key in keys:
                value = row[key]
                if value is None:
                    raise ValueError(f"Truncated CSV row: {g} r{r}")
                table[key][g][r] = np.nan if value.strip().lower() in ("", "na", "nan", "null") else float(value)
    aligned_repeats(seen, index.blocks)
    return table


def bh_fdr(p):
    p = np.asarray(p, dtype=float)
    m = p.size
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    adj = np.full_like(p, np.nan)
    raw = p[order] * m / np.arange(1, order.size + 1)
    adj[order] = np.minimum(1.0, np.minimum.accumulate(raw[::-1])[::-1])
    return adj


def draw_metric(ax, mat, res, ylabel, title=None, anova_box=True,
                hline=None, hline_label=None, yaxis_side="left"):
    finite = mat[np.isfinite(mat)]
    if not finite.size:
        ax.set_yticks([])
        hline = None
    y_hi, y_lo = (float(finite.max()), float(finite.min())) if finite.size else (1.0, 0.0)
    if hline is not None:
        y_hi, y_lo = max(y_hi, hline), min(y_lo, hline)
    span = max(y_hi - y_lo, 1e-12)

    if hline is not None:
        ax.axhline(hline, color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=1)

    for g in GROUPS:
        draw_group(ax, mat, g, span)

    p_adj = res["p_adj"]
    n_sig = sum(1 for p in p_adj if sig_stars(p) not in ("ns", "n/a"))
    n_box = 3 if anova_box else 0
    ax.set_ylim(y_lo - span * (0.06 + 0.095 * n_box),
                y_hi + span * (0.10 + 0.11 * n_sig))
    draw_brackets(ax, CONTRASTS, p_adj, y_hi + span * 0.05, span * 0.11)

    if hline is not None and hline_label:
        ax.text(-0.55, hline, hline_label, fontsize=FONT_PT - 1.5, color="0.4",
                fontweight="bold", va="bottom", ha="left", zorder=3)

    if anova_box:
        draw_effects(ax, res["effects"])

    ax.set_xlim(-0.6, 4.2)
    ax.set_xticks([XPOS[g] for g in GROUPS])
    ax.set_xticklabels([XTICK_SHORT[g] for g in GROUPS], rotation=45, ha="right")
    ax.set_ylabel(ylabel, fontsize=FONT_PT, fontweight="bold", labelpad=2)
    if title:
        ax.text(0.03, 0.02, title, transform=ax.transAxes, fontsize=FONT_PT,
                fontweight="bold", va="bottom", ha="left", zorder=25)
    ax.spines["top"].set_visible(False)
    if yaxis_side == "right":
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(True)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.tick_params(axis="y", which="both", left=False, labelleft=False,
                       right=True, labelright=True,
                       width=AXIS_LW, length=2.5, labelsize=FONT_PT)
        ax.tick_params(axis="x", width=AXIS_LW, length=2.5, labelsize=FONT_PT)
    else:
        ax.spines["right"].set_visible(False)
        ax.tick_params(width=AXIS_LW, length=2.5, labelsize=FONT_PT)
    ax.set_facecolor("white")


def _save(fig, out_noext):
    fig.patch.set_facecolor("white")
    fig.savefig(f"{out_noext}.png", dpi=DPI, facecolor="white")
    fig.savefig(f"{out_noext}.svg", facecolor="white")
    plt.close(fig)
    print(f"    -> {os.path.basename(out_noext)}.png/.svg/.tiff")


def plot_main(table, blocks, results, fig_h=2.5 * 2 / 3, fig_w=2.65 * 2 / 3):
    """Hurst exponent and wavelet entropy."""
    # S5_FIG5I_W (inches) widens the panel; default (unset) keeps the size
    fig_w = float(os.environ.get("S5_FIG5I_W", fig_w))
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    m_y = 0.38
    gs = GridSpec(1, 2, figure=fig, left=m_y / fig_w, right=1.0 - m_y / fig_w,
                  top=1.0 - 0.06 / fig_h, bottom=0.55 / fig_h, wspace=0.28)
    for i, (key, ylabel, _title, hline, hlab) in enumerate(MAIN_METRICS):
        ax = fig.add_subplot(gs[i])
        draw_metric(ax, to_matrix(table, key, blocks), results[key], ylabel,
                    title=None, anova_box=False, hline=hline, hline_label=hlab,
                    yaxis_side="right" if i == 1 else "left")
    _save(fig, os.path.join(OUT_MAIN, "I_nonlinear_dynamics"))


def plot_singles(table, blocks, results, fig_h=2.45, fig_w=2.15):
    for key, pid, label in SUPP_METRICS:
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
        gs = GridSpec(1, 1, figure=fig, left=0.30, right=0.975, top=0.955,
                      bottom=0.235)
        ax = fig.add_subplot(gs[0])
        hline = 0.5 if key == "hurst" else None
        draw_metric(ax, to_matrix(table, key, blocks), results[key], label,
                    hline=hline, hline_label="0.5" if hline else None)
        _save(fig, os.path.join(OUT_SUPP, f"{pid}_{key}"))


def effect_metadata(results):
    """Paired d_z: noncentral-t interval for the repeat-level high−low contrast."""
    metadata = {}
    effects = [res["effects"]["myelination"] for res in results.values()]
    q = (bh_fdr([e["p"] for e in effects]) if len(results) == len(FOREST_METRICS)
         else np.full(len(results), np.nan))
    for (key, _pid, label), effect, adjusted in zip(
            (m for m in FOREST_METRICS if m[0] in results), effects, q):
        lo = hi = np.nan
        if effect["status"] == "ok":
            lo, hi = nctdtrinc(effect["df"], [0.975, 0.025], effect["t"]) / np.sqrt(effect["n"])
        metadata[key] = dict(label=label, q_myelination_BH13=adjusted,
                             dz_high_minus_low=effect["dz"], dz_ci_lo=lo, dz_ci_hi=hi)
    return metadata


def plot_forest(metadata):
    rows = sorted(metadata.values(), key=lambda r: abs(r["dz_high_minus_low"])
                  if np.isfinite(r["dz_high_minus_low"]) else -1)
    fig, ax = plt.subplots(figsize=(4.0, 2.9), dpi=DPI)
    fig.subplots_adjust(left=0.36, right=0.96, top=0.98, bottom=0.17)
    ax.axvline(0, color="0.6", lw=0.5)
    for i, row in enumerate(rows):
        dz, lo, hi = row["dz_high_minus_low"], row["dz_ci_lo"], row["dz_ci_hi"]
        if not np.isfinite([dz, lo, hi]).all():
            text = "Fixed at 5%" if row["label"] == "RQA recurrence rate" else "N/A"
            ax.text(0.98, i, text, transform=ax.get_yaxis_transform(), ha="right", color="0.5")
            continue
        color = "#C9500E" if dz > 0 else "#1F5C8B"
        ax.plot([lo, hi], [i, i], color=color, lw=0.8)
        ax.scatter([dz], [i], c=color, s=14, edgecolors="black", linewidths=0.4, zorder=4)
        stars = sig_stars(row["q_myelination_BH13"])
        if stars not in ("ns", "n/a"):
            ax.annotate(stars, (hi, i), xytext=(2, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows], fontsize=FONT_PT - 0.7)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.margins(x=0.13)
    ax.set_xlabel(r"Paired $d_z$ (High $-$ Low), 95% CI")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _save(fig, os.path.join(OUT_SUPP, "I12_effect_sizes"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.environ.get("S5_INPUT_ROOT"))
    ap.add_argument("--csv", default=os.environ.get("S5_NONLINEAR_CSV"))
    ap.add_argument("--only", default="main,singles,forest")
    args = ap.parse_args()
    want = {part.strip() for part in args.only.split(",")}
    if not args.csv or not want <= {"main", "singles", "forest"}:
        ap.error("Supply --csv or S5_NONLINEAR_CSV; valid panels: main,singles,forest")
    index = RunIndex(args.root)
    out = output_dir(index.root, OUT_MAIN) / "nonlinear_dynamics"
    keys = [m[0] for m in (FOREST_METRICS if "forest" in want else
                            SUPP_METRICS if "singles" in want else MAIN_METRICS)]
    table = load_table(index, args.csv, keys)
    blocks = index.blocks
    results = {key: analyse(to_matrix(table, key, blocks), blocks) for key in keys}
    if "rqa_rr" in results:
        # The recurrence threshold is a fitted 5th percentile. Differences in
        # tie counts are not a biological effect. Retain the planned BH family.
        qc = results["rqa_rr"]
        for row in [*qc["effects"].values(), *qc["pairs"]]:
            row.update(status="descriptive_target_rr", t=np.nan, p=np.nan,
                       dz=np.nan, partial_eta2=np.nan, p_holm=np.nan)
        qc["p_adj"][:] = np.nan
    metadata = effect_metadata(results)
    out.mkdir(exist_ok=True, parents=True)
    write_results(out / "s5_nonlinear", results, metadata)
    if "main" in want:
        plot_main(table, blocks, results)
    if "singles" in want:
        plot_singles(table, blocks, results)
    if "forest" in want:
        plot_forest(metadata)


if __name__ == "__main__":
    main()
