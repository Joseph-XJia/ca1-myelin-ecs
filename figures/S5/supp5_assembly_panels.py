# -*- coding: utf-8 -*-
"""Supplementary Fig 5 a-g at the sizes of the assembled figure (6.15 in wide), every text 7 pt or larger, margins in inches.
Same data, statistics and colours as the single panels; no p boxes (the main effects and interactions are given in the caption).

    python supp5_assembly_panels.py --root <inputs_02> --nonlinear nonlinear.csv --ratios waveform_ratios.csv --out <dir>
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("S5_STA_DEMEAN", "1")
os.environ.setdefault("FIG_OUT_DIR", ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import manifold_group_panels as mp
import metric_group_panels as mg
import nonlinear_group_panels as ng
from firing_rate_group_comparison import AXIS_LW, COLORS, DPI, FONT_PT, XPOS, beeswarm_x, draw_box, draw_brackets, sig_stars
from lfp_curve_group_panels import CELL_TYPES, LFP_TO_UV, _finish, _mean_sem, load_compact, plot_isi_supp
from s5_inputs import BATCH, GROUPS, REPEATS, XTICK_SHORT, RunIndex, aligned_repeats
from s5_stats import CONTRASTS, analyse, to_matrix

KW = dict(fontsize=FONT_PT, fontweight="bold")


def save(fig, out, stem):
    fig.patch.set_facecolor("white")
    for ext in ("png", "svg"):
        fig.savefig(out / f"{stem}.{ext}", dpi=DPI, facecolor="white")
    plt.close(fig)


def box_panel(mat, res, title, ylabel, out, stem, w, h):
    """The supplementary box plots of metric_group_panels on a smaller canvas."""
    l, r, t, b = 0.46, 0.04, 0.18, 0.57
    fig = plt.figure(figsize=(w, h), dpi=DPI)
    ax = fig.add_axes([l / w, b / h, 1 - (l + r) / w, 1 - (t + b) / h])
    fin = mat[np.isfinite(mat)]
    hi, lo = float(fin.max()), min(0.0, float(fin.min()))
    span = hi - lo
    for g in GROUPS:
        v = mat[:, GROUPS.index(g)]; v = v[np.isfinite(v)]; x0 = XPOS[g]
        if not v.size:
            ax.text(x0, 0.45, "N/A", transform=ax.get_xaxis_transform(), ha="center", color="0.45", **KW); continue
        draw_box(ax, v, x0, 0.5, COLORS[g], "black", 0.5, zbase=2)
        ax.scatter(beeswarm_x(v, x0, span), v, c=COLORS[g], s=6, alpha=0.95, edgecolors="#333333", linewidths=0.3, zorder=12)
        ax.plot([x0, x0], [v.mean() - v.std(ddof=1), v.mean() + v.std(ddof=1)], color="black", lw=0.5, zorder=13)
        ax.scatter([x0], [v.mean()], s=12, facecolors="white", edgecolors="black", linewidths=0.6, zorder=14, marker="D")
    p = res["p_adj"]; n = sum(sig_stars(q) not in ("ns", "n/a") for q in p)
    draw_brackets(ax, CONTRASTS, p, hi + span * 0.07, span * 0.16)
    ax.set_ylim(lo - span * 0.04 if lo < 0 or fin.min() < span * 0.02 else 0.0, hi + span * (0.10 + 0.16 * n + (0.04 if n else 0)))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_xlim(-0.6, 4.2); ax.set_xticks([XPOS[g] for g in GROUPS])
    ax.set_xticklabels([XTICK_SHORT[g] for g in GROUPS], rotation=45, ha="right")
    ax.set_ylabel(ylabel, labelpad=2, **KW); ax.set_title(title, pad=3, **KW)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(width=AXIS_LW, length=2.5, labelsize=FONT_PT)
    save(fig, out, stem)


def sta_sfc(cm, blocks, out, w, h, lag_ms=60.0):
    l, r, gap, t, b = 0.42, 0.06, 0.50, 0.18, 0.57
    aw = (w - l - r - gap) / 2
    fig = plt.figure(figsize=(w, h), dpi=DPI)
    axes = [fig.add_axes([(l + k * (aw + gap)) / w, b / h, aw / w, 1 - (t + b) / h]) for k in (0, 1)]
    for g in GROUPS:
        for ct, _ in CELL_TYPES:
            for ax, stem, x_key in ((axes[0], "sta", "sta_lag_ms"), (axes[1], "sfc", "sfc_f")):
                runs = [cm[g][x] for x in blocks if f"{stem}_{ct}" in cm[g][x]]
                if not runs:
                    continue
                x = np.asarray(runs[0][x_key], float)
                m, _ = _mean_sem([np.asarray(q[f"{stem}_{ct}"], float) for q in runs])
                if stem == "sta":
                    keep = np.abs(x) <= lag_ms; x, m = x[keep], (m[keep] - np.nanmean(m[keep])) * LFP_TO_UV
                ax.plot(x, m, color=COLORS[g], lw=0.9, ls="-" if ct == "pyramidal" else "--", zorder=4)
    axes[0].axvline(0, color="0.5", lw=0.5, ls=":", zorder=2); axes[1].set_yscale("log")
    _finish(axes[0], "Lag (ms)", r"STA ($\mu$V)"); _finish(axes[1], "Frequency (Hz)", "SFC")
    hs = [Line2D([], [], color=COLORS[g], lw=1.0) for g in GROUPS] + [Line2D([], [], color="0.25", lw=0.9, ls=s) for s in ("-", "--")]
    order = [0, 1, 2, 3, 4, 5]
    fig.legend([hs[k] for k in order], [*(XTICK_SHORT[g] for g in GROUPS), "Pyr.", "Int."], loc="lower center", ncol=3, frameon=False,
               fontsize=FONT_PT, handlelength=1.2, handletextpad=0.4, columnspacing=1.0, labelspacing=0.15, borderaxespad=0.0,
               bbox_to_anchor=(0.54, 0.0))
    save(fig, out, "SuppFig5d_sta_sfc")


def detectability(path, out, w, h):
    q = pd.read_csv(path)
    assert set(q.source_batch) == {BATCH}
    l, r, gap, t, b = 0.42, 0.04, 0.42, 0.18, 0.55
    aw = (w - l - r - gap) / 2
    fig = plt.figure(figsize=(w, h), dpi=DPI)
    for k, (ct, title, col) in enumerate((("pyramidal", "Pyramidal", "#366B9B"), ("interneuron", "Interneuron", "#8D518D"))):
        y = q[q.cell_type == ct].pivot(index="repeat", columns="group", values="ratio").loc[list(REPEATS), list(GROUPS)].to_numpy()
        ax = fig.add_axes([(l + k * (aw + gap)) / w, b / h, aw / w, 1 - (t + b) / h]); x = np.arange(4)
        ax.axhline(1, lw=0.65, color="0.48", ls="--")
        ax.plot(x, y.T, color=col, alpha=0.24, lw=0.65)
        ax.errorbar(x, y.mean(0), yerr=y.std(0, ddof=1) / np.sqrt(8), color=col, lw=1, marker="o", markersize=3.2, capsize=2, zorder=5)
        ax.set_ylim(bottom=0); ax.set_xticks(x, [XTICK_SHORT[g] for g in GROUPS], rotation=45, ha="right")
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.set_title(title, pad=3, **KW); ax.set_ylabel("Centre / flank ratio" if k == 0 else "", labelpad=2, **KW)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(width=AXIS_LW, length=2.5, labelsize=FONT_PT)
    save(fig, out, "SuppFig5f_waveform_detectability")


def forest(index, path, out, w, h):
    keys = [m[0] for m in ng.FOREST_METRICS]
    table = ng.load_table(index, path, keys)
    results = {k: analyse(to_matrix(table, k, index.blocks), index.blocks) for k in keys}
    qc = results["rqa_rr"]                      # fixed at 5 % by construction: no test, as in nonlinear_group_panels.main
    for row in [*qc["effects"].values(), *qc["pairs"]]:
        row.update(status="descriptive_target_rr", t=np.nan, p=np.nan, dz=np.nan, partial_eta2=np.nan, p_holm=np.nan)
    qc["p_adj"][:] = np.nan
    rows = sorted(ng.effect_metadata(results).values(), key=lambda r: abs(r["dz_high_minus_low"]) if np.isfinite(r["dz_high_minus_low"]) else -1)
    l, r, t, b = 1.36, 0.05, 0.05, 0.36
    fig = plt.figure(figsize=(w, h), dpi=DPI); ax = fig.add_axes([l / w, b / h, 1 - (l + r) / w, 1 - (t + b) / h])
    ax.axvline(0, color="0.6", lw=0.5)
    for i, row in enumerate(rows):
        dz, lo, hi = row["dz_high_minus_low"], row["dz_ci_lo"], row["dz_ci_hi"]
        if not np.isfinite([dz, lo, hi]).all():
            ax.text(0.98, i, "Fixed at 5%", transform=ax.get_yaxis_transform(), ha="right", va="center", color="0.5", **KW); continue
        c = "#C9500E" if dz > 0 else "#1F5C8B"
        ax.plot([lo, hi], [i, i], color=c, lw=0.8); ax.scatter([dz], [i], c=c, s=14, edgecolors="black", linewidths=0.4, zorder=4)
        s = sig_stars(row["q_myelination_BH13"])
        if s not in ("ns", "n/a"): ax.annotate(s, (hi, i), xytext=(2, -1.5), textcoords="offset points", va="center", **KW)
    ax.set_yticks(range(len(rows)), [q["label"].replace("Lempel-Ziv", "Lempel\u2013Ziv") for q in rows], **KW)
    ax.set_ylim(-0.7, len(rows) - 0.3); ax.margins(x=0.13)
    ax.set_xlabel(r"Paired $d_z$ (High $-$ Low), 95% CI", labelpad=2, **KW)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(width=AXIS_LW, length=2.5, labelsize=FONT_PT)
    save(fig, out, "SuppFig5g_effect_sizes")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("--root", "--nonlinear", "--ratios", "--out"): ap.add_argument(k, required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    index = RunIndex(a.root)
    cm = load_compact(a.root, ("e", "j")); blocks = aligned_repeats(cm)
    plot_isi_supp(cm, blocks, str(out / "SuppFig5a_isi_distribution"), fig_w=3.00, fig_h=1.80)
    table, bl = mg.load_table(a.root)
    for key, title, lab, stem, w in (("isi_cv_pyr", "Pyramidal", "ISI CV", "SuppFig5b_isi_cv_pyr", 1.53), ("isi_cv_int", "Interneuron", "ISI CV", "SuppFig5c_isi_cv_int", 1.53),
                                     ("ppc_pyr_theta", "Pyramidal", r"PPC ($\theta$)", "SuppFig5e_pyr_ppc_theta", 1.72), ("ppc_int_theta", "Interneuron", r"PPC ($\theta$)", "SuppFig5e_int_ppc_theta", 1.72)):
        mat = to_matrix(table, key, bl); res = analyse(mat, bl)
        if "ppc" in key: mat = mat * 1000; lab = r"$\theta$ PPC ($\times$10$^{-3}$)"
        box_panel(mat, res, title, lab, out, stem, w, 1.80)
        print(key, {k: round(float(v["p"]), 4) for k, v in res["effects"].items()}, "Holm", np.round(res["p_adj"], 4))
    sta_sfc(cm, blocks, out, 2.62, 1.80)
    detectability(a.ratios, out, 2.95, 2.45)
    forest(index, a.nonlinear, out, 3.14, 2.45)
    # h, i: as manifold_group_panels.main, wider
    ts = mp.load_trajectories(a.root); bl = aligned_repeats(ts); shared, _ = mp.build_shared_space(ts, bl)
    mp.plot_l_state_single(mp.build_state_measures(shared, bl), str(out / "SuppFig5h_pca_distance"), fig_h=1.80, fig_w=2.95)
    feats = {g: {b: ts[g][b]["pop"] for b in bl} for g in GROUPS}
    res = [mp.decode_leave_one_repeat_out(feats, bl, fn, name, ch, kernel="rbf") for fn, name, ch in (
        (lambda g: "high" if g.endswith("high") else "low", "Myelin state", 0.5), (lambda g: "G2" if g.startswith("csds") else "G1", "Composition", 0.5),
        (lambda g: g, "Four groups", 0.25))]
    print([(r["name"], round(100 * r["acc"], 1)) for r in res])
    mp.plot_m_decoding(res, str(out / "SuppFig5i_decoding"), fig_h=1.80, fig_w=2.95)


if __name__ == "__main__":
    main()
