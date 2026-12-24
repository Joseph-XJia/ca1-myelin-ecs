# -*- coding: utf-8 -*-
"""Fig 5(e) top: descriptive cell templates aligned to somatic spikes.

Require a fresh S5_WAVEFORM_NPZ with a scalar source_batch and a run_keys
string array ("<group>_r<N>"). The spread is over cells, not a repeat-level SEM.
"""
import os
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from firing_rate_group_comparison import COLORS as GROUP_COLORS
from s5_inputs import GROUPS, XTICK_SHORT as GROUP_LABELS, RunIndex, output_dir

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7, "font.weight": "bold",
                     "axes.linewidth": 0.8, "axes.labelweight": "bold", "axes.titleweight": "bold", "svg.fonttype": "none"})

OUT_DIR = os.environ.get("FIG_OUT_DIR")
DPI = 1000
HALFWIDTH_MS = 0.75
H2_WF_ASPECT = 0.85
SCALE_UV, SCALE_MS = 50.0, 0.25


def plot_h2(wf_time, mean_wf, std_wf, group, n_cell, y_range):
    """09_spike_waveform_s5.plot_h2_scalebar, with one common y range for the four groups so that their amplitudes compare on the page."""
    color = GROUP_COLORS[group]
    y_lo, y_hi = y_range
    # Very small or constant templates must not create enormous canvases.
    span = max(y_hi - y_lo, SCALE_UV / 4)
    x_lo, x_hi = -HALFWIDTH_MS * 1.02, HALFWIDTH_MS * 1.15
    x_span = x_hi - x_lo
    wf_width_ms = 2.0 * HALFWIDTH_MS
    extra = (0.12 * span + SCALE_UV) / 0.76
    y_span = span + extra
    y_bot = y_lo - extra * 0.88
    box_aspect = H2_WF_ASPECT * y_span * wf_width_ms / (span * x_span)
    fig_w = 1.76
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * box_aspect * 1.05), dpi=DPI)
    ax.fill_between(wf_time, mean_wf - std_wf, mean_wf + std_wf, color=color, alpha=0.28, linewidth=0, zorder=3)
    ax.plot(wf_time, mean_wf, color=color, linewidth=1.5, zorder=5)
    ax.set_axis_off()
    ax.set_box_aspect(box_aspect)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_bot, y_bot + y_span)
    bx, by = HALFWIDTH_MS * 0.32, y_bot + 0.06 * y_span
    ax.plot([bx, bx], [by, by + SCALE_UV], color="black", linewidth=1.3, solid_capstyle="butt", zorder=6)
    ax.plot([bx, bx + SCALE_MS], [by, by], color="black", linewidth=1.3, solid_capstyle="butt", zorder=6)
    ax.text(bx - 0.05 * wf_width_ms, by + SCALE_UV / 2.0, f"{SCALE_UV:.0f} " + r"$\mu$V", ha="right", va="center", fontsize=6.0,
            fontweight="bold")
    ax.text(bx + SCALE_MS / 2.0, by - 0.02 * y_span, f"{SCALE_MS:g} ms", ha="center", va="top", fontsize=6.0, fontweight="bold")
    ax.text(0.0, 1.02, f"Pyramidal, {GROUP_LABELS[group]} (mean$\\pm$SD)\nn={n_cell:,} cells", transform=ax.transAxes, ha="left",
            va="bottom", fontsize=6.0, fontweight="bold", color=color)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.88)
    out = os.path.join(OUT_DIR, f"H2_spike_waveform_pyramidal_{group}")
    for ext in ("png", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=DPI if ext == "png" else None, bbox_inches="tight", transparent=(ext != "png"))
    plt.close(fig)


def plot_main_grid(t, stats, y_range, fig_w, fig_h):
    """Main Fig 5e: the four templates in the order of the rasters next to it (rows Low, High; columns G1, G2), one
    voltage scale and one scale bar.  Cell numbers are in the caption.  Margins in inches."""
    side, gap, title, bar = 0.02, 0.05, 0.15, 0.27
    w, hh = (fig_w - 2 * side - gap) / 2, (fig_h - 2 * title - bar) / 2
    y_lo, y_hi = y_range
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    for k, g in enumerate(("normal_low", "csds_low", "normal_high", "csds_high")):
        m, s, _ = stats[g]
        x0, y0 = side + (k % 2) * (w + gap), fig_h - (k // 2 + 1) * (title + hh)
        ax = fig.add_axes([x0 / fig_w, y0 / fig_h, w / fig_w, hh / fig_h])
        ax.fill_between(t, m - s, m + s, color=GROUP_COLORS[g], alpha=0.28, linewidth=0, zorder=3)
        ax.plot(t, m, color=GROUP_COLORS[g], linewidth=1.0, zorder=5)
        ax.set_xlim(-HALFWIDTH_MS, HALFWIDTH_MS)
        ax.set_ylim(y_lo, y_hi)
        ax.set_axis_off()
        fig.text((x0 + w / 2) / fig_w, (y0 + hh + 0.02) / fig_h, GROUP_LABELS[g], ha="center", va="bottom", fontsize=7,
                 fontweight="bold", color=GROUP_COLORS[g])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.set_axis_off()
    lx, ly = SCALE_MS / (2 * HALFWIDTH_MS) * w, SCALE_UV / (y_hi - y_lo) * hh
    bx, by = fig_w - side - lx - 0.12, 0.12
    ax.plot([bx, bx, bx + lx], [by + ly, by, by], color="black", linewidth=1.0, solid_capstyle="butt", solid_joinstyle="miter")
    ax.text(bx - 0.04, by + ly / 2, f"{SCALE_UV:.0f} " + r"$\mu$V", ha="right", va="center", fontsize=6, fontweight="bold")
    ax.text(bx + lx / 2, by - 0.02, f"{SCALE_MS:g} ms", ha="center", va="top", fontsize=6, fontweight="bold")
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT_DIR, f"E_waveforms.{ext}"), dpi=DPI if ext == "png" else None, facecolor="white")
    plt.close(fig)


def load_templates(index, path):
    stats = {}
    with np.load(path, allow_pickle=False) as d:
        index.check_auxiliary(path, d["source_batch"].item() if "source_batch" in d else None)
        expected = sorted(f"{g}_r{r}" for g in GROUPS for r in index.blocks)
        if not index.test and ("run_keys" not in d or sorted(d["run_keys"].tolist()) != expected):
            raise ValueError(f"Waveforms missing required group/repeat provenance: {path}")
        t = np.asarray(d["t_ms"], float)
        if t.ndim != 1 or t.size < 2 or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
            raise ValueError(f"Invalid waveform time grid: {path}")
        for g in GROUPS:
            T = np.asarray(d[f"{g}__soma__pyramidal"], float)
            if T.ndim != 2 or T.shape[0] < 2 or T.shape[1] != t.size or not np.isfinite(T).all():
                raise ValueError(f"Invalid {g} waveform data: {path}")
            stats[g] = (T.mean(axis=0), T.std(axis=0, ddof=1), T.shape[0])
    return t, stats


def main():
    index = RunIndex()
    dest = output_dir(index.root, OUT_DIR)
    t, stats = load_templates(index, os.environ["S5_WAVEFORM_NPZ"])
    lo = min(float((m - s).min()) for m, s, _ in stats.values())
    hi = max(float((m + s).max()) for m, s, _ in stats.values())
    dest.mkdir(parents=True, exist_ok=True)
    for g in GROUPS:
        m, s, n = stats[g]
        plot_h2(t, m, s, g, n, (lo, hi))
        trough = float(m.min())
        print(f"  {GROUP_LABELS[g]:8s} {n} cells, trough {trough:.1f} uV at {t[np.argmin(m)]:.3f} ms, peak {float(m.max()):.1f} uV")


    # S5_FIG5E_W, S5_FIG5E_H (inches): the compact main-figure panel; unset draws the four single templates only
    if os.environ.get("S5_FIG5E_W"):
        import _tiff_export_patch  # noqa: F401
        plot_main_grid(t, stats, (lo, hi), float(os.environ["S5_FIG5E_W"]), float(os.environ["S5_FIG5E_H"]))


if __name__ == "__main__":
    main()
