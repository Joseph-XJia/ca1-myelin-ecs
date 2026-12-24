# -*- coding: utf-8 -*-
"""Alternative layout for the Fig 4 'metric vs phase' panels, for comparison with the submitted bar + raincloud style.
Each repeat is expressed as % of its own Initial value, so the four connection types share one axis without a broken axis, and the
collapse and the recovery read directly; mean +- SEM per connection type, every repeat as a faint line underneath.  Colours, markers and
phase bands as in figure4_build.py.  Stars: Initial vs Degradation on the raw values, paired t test when the paired differences pass
Shapiro-Wilk, otherwise Wilcoxon, as in _compute_figure4_stats.py (the numbers in the text) and the radar panels.

    S4_BASE_DIR=<merged revised runs> FIG_OUT_DIR=<folder> python fig4_alternative_percent_of_initial.py [metric] [title]
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tiff_export_patch  # noqa: F401,E402
from figure4_build import (CONN_TYPES, OUT_DIR, PHASES, PHASE_LABELS, PHASE_X, LW_MINOR, LW_SPINE,  # noqa: E402
                           add_phase_bg_bands, load_all, style_axes)

METRIC = sys.argv[1] if len(sys.argv) > 1 else "total_energy"
TITLE = sys.argv[2] if len(sys.argv) > 2 else "Paired PSP Total Energy vs Phase"
OFFSETS = (-0.18, -0.06, 0.06, 0.18)


def paired_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if a.size < 3:
        return np.nan
    d = a - b
    if np.allclose(d, 0):
        return 1.0
    normal = stats.shapiro(d)[1] > 0.05
    return float(stats.ttest_rel(a, b)[1] if normal else stats.wilcoxon(a, b)[1])


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def main():
    data = load_all()
    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    top = 100.0
    star_marks = []
    for k, (folder, short, psp, color, marker) in enumerate(CONN_TYPES):
        df = data.get(short)
        if df is None or not len(df) or METRIC not in df.columns:
            continue
        wide = df.pivot_table(index="repeat", columns="phase", values=METRIC).reindex(columns=PHASES)
        pct = 100.0 * wide.div(wide["initial"], axis=0)
        x = PHASE_X + OFFSETS[k]
        for _, row in pct.iterrows():
            ax.plot(x, row.values, color=color, lw=0.4, alpha=0.25, zorder=2)
        mean = pct.mean(axis=0).values
        sem = pct.sem(axis=0).values
        ax.errorbar(x, mean, yerr=sem, color=color, lw=LW_SPINE, marker=marker, markersize=3.2, markeredgecolor="black",
                    markeredgewidth=LW_MINOR * 0.6, capsize=1.6, elinewidth=LW_MINOR, zorder=4, label=f"{short} ({psp})")
        top = max(top, float(np.nanmax(mean + np.nan_to_num(sem))))
        p = paired_p(wide["initial"].values, wide["degradation"].values)
        s = stars(p)
        if s:
            i = PHASES.index("degradation")
            star_marks.append((mean[i] + (sem[i] if np.isfinite(sem[i]) else 0.0), x[i], s, color))
    # FIG4_MIN7=1, nothing below 7 pt
    MIN7 = os.environ.get("FIG4_MIN7") == "1"
    # stars stacked upwards where the Degradation points of several connection types lie close together
    last = -np.inf
    for y, xi, s, color in sorted(star_marks):
        ys = max(y + 4.0, last + (12.0 if MIN7 else 9.0))
        ax.text(xi + 0.28, ys, s, color=color, ha="center", va="bottom", fontsize=5.5, fontweight="bold", zorder=6)
        last = ys
    ax.axhline(100.0, color="0.45", lw=0.6, ls=":", zorder=1)
    ax.set_xticks(PHASE_X)
    ax.set_xticklabels(PHASE_LABELS, rotation=30, ha="right")
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(-5.0, max(150.0, top + 45.0))
    add_phase_bg_bands(ax)
    ax.set_ylabel("% of Initial", fontsize=7, fontweight="bold")
    ax.set_title(TITLE, fontsize=7, fontweight="bold", pad=4)
    leg = ax.legend(fontsize=7 if MIN7 else 5.5, frameon=True, edgecolor="black", framealpha=0.9, loc="upper center", ncol=2,
                    handlelength=0.9 if MIN7 else 1.2, borderpad=0.22 if MIN7 else 0.3, labelspacing=0.12 if MIN7 else 0.25,
                    columnspacing=0.5 if MIN7 else 0.8, **(dict(handletextpad=0.3, borderaxespad=0.3) if MIN7 else {}))
    for t in leg.get_texts():
        t.set_fontweight("bold")
    # not locked square: the panel height is prescribed (FIG_TARGET_HEIGHTS) and a square box would make the panel narrower as well
    style_axes(ax, box_aspect=False)
    stem = os.path.join(OUT_DIR, f"Figure4_percent_of_initial_{METRIC}")
    fig.savefig(stem + ".png", dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(stem + ".svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", stem)


if __name__ == "__main__":
    main()
