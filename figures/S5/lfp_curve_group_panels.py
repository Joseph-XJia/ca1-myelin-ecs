#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""python Section_5\\Visualisation\\lfp_curve_group_panels.py
    python Section_5\\Visualisation\\lfp_curve_group_panels.py --only e,g"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator, MultipleLocator

from firing_rate_group_comparison import (
    AXIS_LW, COLORS, DPI, FONT_PT,
)
from s5_inputs import GROUPS, XTICK_SHORT, RunIndex, output_dir, aligned_repeats
from s5_stats import analyse, write_results
from spike_train_qc import HARD_REFRACTORY_MS, load_unmerged_trains
from make_compact_metrics_from_full import compact_arrays

ROOT_DEFAULT = os.environ.get("S5_INPUT_ROOT")
OUT_DIR = os.environ.get("FIG_OUT_DIR")
CELL_TYPES = [("pyramidal", "Pyramidal"), ("interneuron", "Interneuron")]


def load_compact(root, want=("e", "g", "h", "j")):
    out = {g: {} for g in GROUPS}
    grids = {}
    for g, r, file in RunIndex(root).metrics_files():
        with np.load(file, allow_pickle=False) as d:
            run = compact_arrays(d) if file.name.startswith("spikelfp_") else dict(d)

        def grid(key):
            axis = run[key]
            if (axis.ndim != 1 or not axis.size or not np.isfinite(axis).all()
                    or not np.all(np.diff(axis) > 0)
                    or not np.array_equal(axis, grids.setdefault(key, axis))):
                raise ValueError(f"Invalid or mismatched {key} grid: {file}")
            return axis.size

        def measured(key, shape):
            if run[key].shape != shape or not np.isfinite(run[key]).all():
                raise ValueError(f"Invalid {key} array: {file}")

        if "g" in want:
            measured("psd_pxx", (grid("psd_f"),))
        if "h" in want:
            measured("spec_Sxx", (grid("spec_f"), grid("spec_t_s")))
        for ct, _ in CELL_TYPES:
            if "e" in want:
                key = f"isi_{ct}_ms"
                measured(key, (run[key].size,))
            if "j" in want:
                for kind, axis in (("sta", "sta_lag_ms"), ("sfc", "sfc_f")):
                    key = f"{kind}_{ct}"
                    if key not in run or not run[key].size:
                        print(f"  {g} r{r}: {key} undefined (no eligible spike windows)")
                        run.pop(key, None)
                    else:
                        measured(key, (grid(axis),))
        out[g][r] = run
    return out


def load_preqc_violation(root):
    out = {g: {} for g in GROUPS}
    for g, r, file in RunIndex(root).files("sim_spike_trains", "mat"):
        cells, _ = load_unmerged_trains(file)
        out[g][r] = {}
        for ct, _ in CELL_TYPES:
            isi = np.concatenate([np.diff(a) for a in cells[ct]])
            out[g][r][ct] = np.mean(isi < HARD_REFRACTORY_MS) if isi.size else np.nan
    return out


def _finish(ax, xlabel, ylabel, title=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=AXIS_LW, length=2.5, labelsize=FONT_PT)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FONT_PT, fontweight="bold", labelpad=2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONT_PT, fontweight="bold", labelpad=2)
    if title:
        ax.set_title(title, fontsize=FONT_PT, fontweight="bold", pad=3)
    ax.set_facecolor("white")


def _save(fig, out_noext):
    fig.savefig(f"{out_noext}.png", dpi=DPI, facecolor="white")
    fig.savefig(f"{out_noext}.svg", facecolor="white")
    plt.close(fig)
    print(f"    -> {os.path.basename(out_noext)}.png/.svg/.tiff")


def _group_legend(fig, ax, ncol=4, y=0.0, x=0.575):
    h, l = ax.get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False,
                   fontsize=FONT_PT, handlelength=1.1, handletextpad=0.4,
                   columnspacing=1.1, bbox_to_anchor=(x, y))


def _mean_sem(curves):
    M = np.vstack([np.asarray(c, dtype=float) for c in curves])
    m = M.mean(axis=0)
    s = (M.std(axis=0, ddof=1) / np.sqrt(M.shape[0])) if M.shape[0] > 1 else np.full_like(m, np.nan)
    return m, s


def _fit_lognorm_mixture(isi, n_comp=2, n_iter=250, seed=0):
    x = np.log(np.asarray(isi, dtype=float).ravel())
    x = x[np.isfinite(x)]
    if x.size < 20:
        return None
    rng = np.random.default_rng(seed)
    qs = np.percentile(x, np.linspace(100.0 / (n_comp + 1), 100.0 * n_comp / (n_comp + 1), n_comp))
    mu = qs.astype(float)
    sd = np.full(n_comp, max(x.std(), 1e-3))
    w = np.full(n_comp, 1.0 / n_comp)

    for _ in range(n_iter):
        logp = np.stack([np.log(np.maximum(w[k], 1e-12))
                         - 0.5 * np.log(2 * np.pi * sd[k] ** 2)
                         - 0.5 * ((x - mu[k]) / sd[k]) ** 2 for k in range(n_comp)])
        mx = logp.max(axis=0)
        r = np.exp(logp - mx)
        r /= r.sum(axis=0, keepdims=True)
        nk = r.sum(axis=1)
        if np.any(nk < 1e-6):
            break
        w = nk / x.size
        mu = (r * x).sum(axis=1) / nk
        sd = np.sqrt(np.maximum((r * (x - mu[:, None]) ** 2).sum(axis=1) / nk, 1e-8))

    order = np.argsort(mu)
    return list(zip(w[order], mu[order], sd[order]))


def _mixture_bin_pct(comps, edges):
    from scipy.stats import norm

    le = np.log(np.asarray(edges, dtype=float))
    p = np.zeros(le.size - 1, dtype=float)
    for wk, mk, sk in comps:
        c = norm.cdf(le, loc=mk, scale=sk)
        p += wk * np.diff(c)
    return 100.0 * p


def plot_isi_supp(cm, blocks, out_noext, fig_w=3.30, fig_h=1.80, nbins=30):
    """Supplementary Fig 5a: interval distributions, all four groups in the legend, no fits and no text over the curves."""
    from matplotlib.lines import Line2D
    left, right, gap, top, bottom = 0.42, 0.12, 0.36, 0.17, 0.56
    w = (fig_w - left - right - gap) / 2
    edges = np.logspace(np.log10(2.0), np.log10(1500.0), nbins + 1)
    ctr = np.sqrt(edges[1:] * edges[:-1])
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    for j, (ct, ct_lab) in enumerate(CELL_TYPES):
        ax = fig.add_axes([(left + j * (w + gap)) / fig_w, bottom / fig_h, w / fig_w, (fig_h - top - bottom) / fig_h])
        for g in GROUPS:
            isis = [np.asarray(cm[g][b].get(f"isi_{ct}_ms", []), dtype=float) for b in blocks]
            if not all(a.size for a in isis):
                assert not any(a.size for a in isis), (g, ct)  # silent in every network or in none
                continue
            m, s = _mean_sem([100.0 * np.histogram(a, bins=edges)[0] / a.size for a in isis])
            ax.plot(ctr, m, color=COLORS[g], lw=1.0, zorder=4)
            ax.fill_between(ctr, m - s, m + s, color=COLORS[g], alpha=0.22, lw=0, zorder=3)
        ax.axvspan(2.0, HARD_REFRACTORY_MS, color="0.75", alpha=0.6, lw=0, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(2.0, 1500.0)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        _finish(ax, "ISI (ms)", "Proportion of ISIs (%)" if j == 0 else None, ct_lab)
    fig.legend([Line2D([], [], color=COLORS[g], lw=1.0) for g in GROUPS], [XTICK_SHORT[g] for g in GROUPS], loc="lower center",
               ncol=4, frameon=False, fontsize=FONT_PT, handlelength=1.0, handletextpad=0.4, columnspacing=1.0,
               bbox_to_anchor=((left + w + gap / 2) / fig_w, 0.0), borderaxespad=0.1)
    fig.patch.set_facecolor("white")
    _save(fig, out_noext)


def plot_e_isi(cm, viol, blocks, out_noext, fig_h=2.5 * 2 / 3, fig_w=3.6 * 2 / 3,
               nbins=30, fit=False):
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    gs = GridSpec(1, 2, figure=fig, left=0.20, right=0.995, top=0.88,
                  bottom=0.30, wspace=0.34)

    edges = np.logspace(np.log10(2.0), np.log10(1500.0), nbins + 1)
    ctr = np.sqrt(edges[1:] * edges[:-1])
    fits = {}

    for j, (ct, ct_lab) in enumerate(CELL_TYPES):
        ax = fig.add_subplot(gs[j])
        for g in GROUPS:
            hs = []
            for b in blocks:
                a = cm[g][b].get(f"isi_{ct}_ms")
                if a is None or np.asarray(a).size == 0:
                    continue
                cnt, _ = np.histogram(np.asarray(a, dtype=float), bins=edges)
                tot = cnt.sum()
                if tot == 0:
                    continue
                hs.append(100.0 * cnt / tot)
            if len(hs) != len(blocks):
                print(f"  {g}: {ct} ISIs available for {len(hs)}/{len(blocks)} repeats")
            if not hs:
                continue
            m, s = _mean_sem(hs)
            ax.plot(ctr, m, color=COLORS[g], lw=1.0, zorder=4,
                    label=XTICK_SHORT[g] if j == 0 else None)
            ax.fill_between(ctr, m - s, m + s, color=COLORS[g], alpha=0.22,
                            lw=0, zorder=3)

            if fit:
                pooled = np.concatenate([
                    np.asarray(cm[g][b][f"isi_{ct}_ms"], dtype=float).ravel()
                    for b in blocks
                    if np.asarray(cm[g][b].get(f"isi_{ct}_ms", [])).size])
                comps = _fit_lognorm_mixture(pooled, n_comp=2)
                if comps is not None:
                    yy = _mixture_bin_pct(comps, edges)
                    ax.plot(ctr, yy, color=COLORS[g], lw=0.7, ls=":", zorder=5)
                    fits.setdefault(ct, {})[g] = comps
        ax.axvspan(2.0, HARD_REFRACTORY_MS, color="#E06666", alpha=0.28, lw=0,
                   zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(2.0, 1500.0)
        ax.set_ylim(bottom=0)

        fr = [viol[g][b].get(ct, np.nan) for g in GROUPS for b in blocks]
        fr = np.asarray(fr, dtype=float)
        if np.isfinite(fr).any():
            ax.text(0.97, 0.94,
                    f"pre-QC ISI<{HARD_REFRACTORY_MS:.0f} ms:\n"
                    f"{100 * np.nanmean(fr):.1f}%",
                    transform=ax.transAxes, fontsize=FONT_PT, fontweight="bold",
                    va="top", ha="right", color="#B03A2E", zorder=20)
        _finish(ax, "ISI (ms)", "Proportion of ISIs (%)" if j == 0 else None,
                ct_lab)

    _group_legend(fig, fig.axes[0], x=0.57)
    fig.patch.set_facecolor("white")
    _save(fig, out_noext)

    if fits:
        print("    双成分 lognormal 混合拟合（成分中位数 = exp(对数均值)）:")
        for ct, per_g in fits.items():
            print(f"      [{ct}]")
            for g, comps in per_g.items():
                txt = ";  ".join(
                    f"{100 * wk:4.1f}% @ {np.exp(mk):7.2f} ms (GSD {np.exp(sk):.2f})"
                    for wk, mk, sk in comps)
                print(f"        {XTICK_SHORT[g]:<8} {txt}")
    return fits


# revision: the submitted LFP files were in mV (factor 1e3 to uV); the revised runs write the LFP in uV (revcore/online_lfp.py,
# line source from the i_membrane_ of every segment) and are about 1e2-1e3 times larger, so the factor is 1 and the PSD is shown in uV^2/Hz
LFP_TO_UV = float(os.environ.get("S5_LFP_TO_UV", "1"))
Y_SCALE = float(os.environ.get("S5_PSD_YSCALE", "1"))
# revision: the revised LFP carries a condition-dependent DC offset of about 1.1 mV (steady currents from the resting-potential offsets), so
# the STA can be drawn with its mean over the plotted lags removed (S5_STA_DEMEAN=1); the spectrogram can be drawn in dB (S5_SPEC_DB=1)
# because the revised LFP has most of its power below 20 Hz and a linear colour scale shows only that band
STA_DEMEAN = os.environ.get("S5_STA_DEMEAN", "0") == "1"
SPEC_DB = os.environ.get("S5_SPEC_DB", "0") == "1"


def _smooth(y, n=9):
    if n <= 1:
        return y
    k = np.ones(n) / n
    pad = n // 2
    return np.convolve(np.pad(y, pad, mode="edge"), k, mode="valid")[:y.size]


# revision: 1.75 x 2.08 in (was 2.1 x 2.5), as high as (f) next to it, same proportions; margins are in inches, fonts unchanged
def plot_g_psd(cm, blocks, out_noext, fig_h=2.08, fig_w=1.75, fmin=2.0,
               fmax=float(os.environ.get("S5_PSD_FMAX", "50")), smooth_bins=int(os.environ.get("S5_PSD_SMOOTH", "3"))):
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    # S5_PSD_LEGEND_INSIDE=1 puts the legend inside the axes, upper right (one column); the top margin shrinks to
    # 0.08 in and the axes take the space.  Unset: the layout (2 x 2 legend above the axes), byte for byte.
    legend_inside = os.environ.get("S5_PSD_LEGEND_INSIDE") == "1"
    fig_h = float(os.environ.get("S5_PSD_H", fig_h))  # height in inches (unset: 2.08)
    fig.set_size_inches(fig_w, fig_h)
    gs = GridSpec(1, 1, figure=fig, left=0.50 / fig_w, right=1.0 - 0.11 / fig_w,
                  top=1.0 - (0.08 if legend_inside else 0.28) / fig_h, bottom=0.46 / fig_h)
    ax = fig.add_subplot(gs[0])

    f_ref = None
    for g in GROUPS:
        curves = []
        for b in blocks:
            f = np.asarray(cm[g][b]["psd_f"], dtype=float)
            p = np.asarray(cm[g][b]["psd_pxx"], dtype=float)
            if f_ref is None:
                f_ref = f
            if not np.array_equal(f, f_ref):
                raise ValueError(f"Inconsistent PSD grid: {g} r{b}")
            # A displayed three-bin mean has its own between-repeat SEM;
            # smoothing the SEM instead ignores covariance between bins.
            curves.append(_smooth(p, smooth_bins))
        m, s = _mean_sem(curves)
        sel = (f_ref >= fmin) & (f_ref <= fmax)
        sc = LFP_TO_UV ** 2 * Y_SCALE
        ax.plot(f_ref[sel], m[sel] * sc, color=COLORS[g], lw=1.0, zorder=4,
                label=XTICK_SHORT[g])
        ax.fill_between(f_ref[sel], np.maximum(m[sel] - s[sel], 1e-12) * sc,
                        (m[sel] + s[sel]) * sc, color=COLORS[g], alpha=0.22,
                        lw=0, zorder=3)
    ax.set_xlim(0, fmax)
    ax.set_xticks(np.arange(0, fmax + 1, 10 if fmax <= 50 else 20))
    ax.set_ylim(bottom=0)
    if Y_SCALE == 1e3:
        ax.yaxis.set_major_locator(MultipleLocator(2.0))
        _finish(ax, "Frequency (Hz)",
                r"PSD ($\times10^{-3}\,\mu$V$^2$/Hz)")
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        _finish(ax, "Frequency (Hz)", r"PSD ($\mu$V$^2$/Hz)")
    if legend_inside:
        ax.legend(frameon=False, fontsize=FONT_PT, handlelength=1.0, handletextpad=0.4, labelspacing=0.15,
                  loc="upper right", borderaxespad=0.15, ncol=1)
    else:
        ax.legend(frameon=False, fontsize=FONT_PT, handlelength=1.0,
                  handletextpad=0.4, labelspacing=0.15, loc="lower center",
                  bbox_to_anchor=(0.5, 1.0), borderaxespad=0.0, ncol=2,
                  columnspacing=0.8)
    fig.patch.set_facecolor("white")
    _save(fig, out_noext)


def plot_h_spectrogram(cm, blocks, out_noext, fig_h=2.9 * 0.58,
                       fig_w=3.5 * 2.0 / 3.0, fmax=float(os.environ.get("S5_SPEC_FMAX", "120"))):
    avg, f_ref, t_ref = {}, None, None
    for g in GROUPS:
        mats = []
        for b in blocks:
            S = np.asarray(cm[g][b]["spec_Sxx"], dtype=float)
            f = np.asarray(cm[g][b]["spec_f"], dtype=float)
            t = np.asarray(cm[g][b]["spec_t_s"], dtype=float)
            if f_ref is None:
                f_ref, t_ref = f, t
            if S.shape != (f_ref.size, t_ref.size):
                raise ValueError(f"Inconsistent spectrogram: {g} r{b}")
            mats.append(S)
        avg[g] = np.mean(np.stack(mats, axis=0), axis=0)

    sel = f_ref <= fmax
    dbs = {g: S[sel, :] * LFP_TO_UV ** 2 for g, S in avg.items()}
    if SPEC_DB:
        dbs = {g: 10.0 * np.log10(np.maximum(d, 1e-30)) for g, d in dbs.items()}
    allv = np.concatenate([d.ravel() for d in dbs.values()])
    vmin, vmax = np.percentile(allv, 2), np.percentile(allv, 98)

    # S5_FIG5H_W (inches) widens the panel; the gap between columns and the y title keep their size in inches
    wide = os.environ.get("S5_FIG5H_W")
    wspace, ylab_x = 0.16, 0.012
    if wide:
        fig_w0, fig_w = fig_w, float(wide)
        wspace, ylab_x = 0.12 / ((fig_w - 0.92 - 0.12) / 2), ylab_x * fig_w0 / fig_w
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    gs = GridSpec(2, 2, figure=fig,
                  left=0.40 / fig_w, right=1.0 - 0.52 / fig_w,
                  top=1.0 - 0.16 / fig_h, bottom=0.34 / fig_h,
                  hspace=0.42, wspace=wspace)
    im = None
    for idx, g in enumerate(GROUPS):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        im = ax.pcolormesh(t_ref, f_ref[sel], dbs[g], cmap="magma",
                           vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
        ax.set_ylim(f_ref[sel].min(), fmax)
        if wide:
            ax.set_xticks(range(5))
        _finish(ax, "Time (s)" if idx >= 2 else None, None, XTICK_SHORT[g])
        ax.title.set_color(COLORS[g])
        if idx < 2:
            ax.set_xticklabels([])
        if idx % 2 == 1:
            ax.set_yticklabels([])

    fig.supylabel("Frequency (Hz)", fontsize=FONT_PT, fontweight="bold", x=ylab_x)
    if im is not None:
        cax = fig.add_axes([1.0 - 0.44 / fig_w, 0.34 / fig_h, 0.10 / fig_w,
                            1.0 - 0.50 / fig_h])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(r"Power (dB re 1 $\mu$V$^2$)" if SPEC_DB else r"Power ($\mu$V$^2$)", fontsize=FONT_PT, fontweight="bold",
                     labelpad=2)
        if not SPEC_DB:
            cb.formatter.set_powerlimits((-2, 3))
        cb.ax.tick_params(width=AXIS_LW, length=2.2, labelsize=FONT_PT)
        cb.outline.set_linewidth(AXIS_LW)
    fig.patch.set_facecolor("white")
    _save(fig, out_noext)


def plot_j_sta_sfc(cm, blocks, out_noext, fig_h=2.5 * 2.0 / 3.0,
                   fig_w=3.6 * 0.75 * 2.0 / 3.0, lag_ms=60.0):
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    # revision: the SFC axis is back on the left of its panel (as in the submitted figure; on the right its spine stayed on the
    # left, away from its ticks), so the gap between the two panels holds the SFC tick labels and title (0.45 in) instead of the right margin;
    # top margin 0.10 in (was 0.05): the exponent of the top SFC tick label (10^-2) was cut off at the edge
    gap, right_m = 0.45, 0.06
    ax_w = (fig_w - 0.42 - right_m - gap) / 2.0
    gs = GridSpec(1, 2, figure=fig, left=0.42 / fig_w, right=1.0 - right_m / fig_w,
                  top=1.0 - 0.10 / fig_h, bottom=0.66 / fig_h, wspace=gap / ax_w)

    ax = fig.add_subplot(gs[0])
    lag_ref = None
    for g in GROUPS:
        for ct, _ in CELL_TYPES:
            curves = []
            for b in blocks:
                if f"sta_{ct}" not in cm[g][b]:
                    continue
                lag = np.asarray(cm[g][b]["sta_lag_ms"], dtype=float)
                y = np.asarray(cm[g][b][f"sta_{ct}"], dtype=float)
                if lag_ref is None:
                    lag_ref = lag
                curves.append(y)
            if not curves:
                continue
            m, _ = _mean_sem(curves)
            sel = np.abs(lag_ref) <= lag_ms
            if STA_DEMEAN:
                m = m - np.nanmean(m[sel])
            ax.plot(lag_ref[sel], m[sel] * LFP_TO_UV, color=COLORS[g], lw=0.9,
                    ls="-" if ct == "pyramidal" else "--", zorder=4,
                    label=XTICK_SHORT[g] if ct == "pyramidal" else None)
    ax.axvline(0.0, color="0.5", lw=0.5, ls=":", zorder=2)
    _finish(ax, "Lag (ms)", r"STA ($\mu$V)")

    ax2 = fig.add_subplot(gs[1])
    f_ref = None
    for g in GROUPS:
        for ct, _ in CELL_TYPES:
            curves = []
            for b in blocks:
                if f"sfc_{ct}" not in cm[g][b]:
                    continue
                f = np.asarray(cm[g][b]["sfc_f"], dtype=float)
                y = np.asarray(cm[g][b][f"sfc_{ct}"], dtype=float)
                if f_ref is None:
                    f_ref = f
                curves.append(y)
            if not curves:
                continue
            m, _ = _mean_sem(curves)
            ax2.plot(f_ref, m, color=COLORS[g], lw=0.9,
                     ls="-" if ct == "pyramidal" else "--", zorder=4)
    if ax2.lines and all(np.all(line.get_ydata() > 0) for line in ax2.lines):
        ax2.set_yscale("log")
    _finish(ax2, "Freq. (Hz)", "SFC")

    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color="0.25", lw=0.9, ls="-", label="Pyr"),
                       Line2D([], [], color="0.25", lw=0.9, ls="--", label="Int")],
              frameon=False, fontsize=FONT_PT, handlelength=1.4,
              handletextpad=0.4, labelspacing=0.22, loc="upper left",
              borderaxespad=0.15)
    _group_legend(fig, fig.axes[0], ncol=2, x=0.56, y=0.0)
    fig.patch.set_facecolor("white")
    _save(fig, out_noext)


def plot_r_threshold_robustness(root, out_noext, fig_h=2.5, fig_w=3.7,
                                thresholds=(2, 3, 5, 8, 10, 15, 20)):
    """Count-window sensitivity: one rate per cell type, condition and repeat."""
    store = {g: {} for g in GROUPS}
    index = RunIndex(root)
    for g, r, file in index.files("sim_spike_trains", "mat"):
        store[g][r] = load_unmerged_trains(file)
    blocks = index.blocks
    from spike_train_qc import collapse_hard_refractory

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    gs = GridSpec(1, 2, figure=fig, left=0.145, right=0.995, top=0.90,
                  bottom=0.275, wspace=0.34)
    results = {}
    for j, (ct, ct_lab) in enumerate(CELL_TYPES):
        ax = fig.add_subplot(gs[j])
        def rate(run, threshold):
            cells, duration = run
            return np.mean([collapse_hard_refractory(s, threshold).size
                            for s in cells[ct]]) * 1000.0 / duration

        for threshold in thresholds:
            mat = [[rate(store[g][b], threshold) for g in GROUPS] for b in blocks]
            results[f"FR_{ct_lab}_collapse{threshold:g}ms"] = analyse(mat, blocks)
        for col, g in enumerate(GROUPS):
            values = [results[f"FR_{ct_lab}_collapse{t:g}ms"]["matrix"][:, col]
                      for t in thresholds]
            ms, ss = _mean_sem(np.asarray(values).T)
            ax.plot(thresholds, ms, color=COLORS[g], lw=1.0, marker="o", ms=2.2,
                    zorder=4, label=XTICK_SHORT[g] if j == 0 else None)
            ax.fill_between(thresholds, ms - ss, ms + ss, color=COLORS[g],
                            alpha=0.22, lw=0, zorder=3)

        ax.axvline(HARD_REFRACTORY_MS, color="0.4", lw=0.6, ls="--", zorder=2)
        ax.text(HARD_REFRACTORY_MS, ax.get_ylim()[1], " used", fontsize=FONT_PT,
                fontweight="bold", color="0.35", va="top", ha="left")
        ax.set_xlim(min(thresholds) - 0.5, max(thresholds) + 0.5)
        ax.set_ylim(bottom=0)
        _finish(ax, "Collapse window (ms)",
                "Firing rate (Hz)" if j == 0 else None, ct_lab)

    _group_legend(fig, fig.axes[0], x=0.57)
    fig.patch.set_facecolor("white")
    _save(fig, out_noext)
    return results


def main():
    ap = argparse.ArgumentParser(description="Figure 5 曲线类面板 (e)(g)(h)(j)")
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--only", default="", help="逗号分隔: e,g,h,j,r")
    ap.add_argument("--no-fit", action="store_true",
                    help="(e) 面板不叠加 lognormal 混合拟合曲线")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    out = output_dir(args.root, OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    (out / "connectivity").mkdir(exist_ok=True)
    want = ({s.strip() for s in args.only.split(",") if s.strip()}
            or {"e", "g", "h", "j", "r"})
    if want - {"e", "g", "h", "j", "r"}:
        ap.error("Expected e,g,h,j,r")
    if want - {"r"}:
        cm = load_compact(args.root, want)
        blocks = aligned_repeats(cm)
        print(f"  四组齐全 repeat = {blocks}")

    results = {}
    if "e" in want:
        print("(e) ISI 分布 + 质控前不应期违反率 ...")
        viol = load_preqc_violation(args.root)
        plot_e_isi(cm, viol, blocks, os.path.join(OUT_DIR, "E_isi_distribution"),
                   fit=not args.no_fit)
        plot_isi_supp(cm, blocks, os.path.join(OUT_DIR, "E_isi_supp"))
        for ct, lab in CELL_TYPES:
            mat = np.asarray([[viol[g][b].get(ct, np.nan) * 100.0 for g in GROUPS]
                              for b in blocks], dtype=float)
            results[f"preQC_refrac_violation_pct_{lab}"] = analyse(mat, blocks)
            def median_isi(run):
                isi = run[f"isi_{ct}_ms"]
                return np.median(isi) if isi.size else np.nan

            med = [[median_isi(cm[g][b]) for g in GROUPS] for b in blocks]
            results[f"median_ISI_ms_{lab}"] = analyse(med, blocks)

    if "g" in want:
        print("(g 左) LFP PSD 曲线 ...")
        plot_g_psd(cm, blocks, os.path.join(OUT_DIR, "G_psd_curve"))

    if "h" in want:
        print("(h) LFP 时频图 ...")
        plot_h_spectrogram(cm, blocks, os.path.join(OUT_DIR, "H_spectrogram"))

    if "j" in want:
        print("(j) STA / SFC ...")
        plot_j_sta_sfc(cm, blocks, out / "connectivity" / "J_sta_sfc")
        for ct, lab in CELL_TYPES:
            # No spike-triggered measurement for a silent cell type.
            for stem, name, fn in (("sta", f"STA_modulation_uV_{lab}", lambda x: np.ptp(x) * LFP_TO_UV),
                                   ("sfc", f"SFC_mean_{lab}", np.mean)):
                def scalar(run):
                    values = run.get(f"{stem}_{ct}")
                    return fn(values) if values is not None and values.size else np.nan

                mat = [[scalar(cm[g][b]) for g in GROUPS] for b in blocks]
                results[name] = analyse(mat, blocks)

    if "r" in want:
        results.update(plot_r_threshold_robustness(args.root, out / "R_collapse_threshold_robustness"))
    if results:
        write_results(out / "s5_lfp_curve", results)


if __name__ == "__main__":
    main()
