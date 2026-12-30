"""Fig. 6i and Supplementary Fig. 9f-h.

    python figures/S6/fig6i_supp9h_panels.py main DATA_DIR OUT_DIR     pyramidal output against Schaffer input, initial and final phases
    python figures/S6/fig6i_supp9h_panels.py supp DATA_DIR OUT_DIR     spectral lines, trajectory and confusion matrix at the widths of the assembled figure

DATA_DIR is the output of s6c_compute.py with stats/ from s6c_stats.py and, for Fig. 6i, schaffer_input_by_phase.csv from
analysis/schaffer_input_by_phase.py. Style and helper functions come from s6c_panels.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s6c_panels as s  # noqa: E402


def input_output(d, out):
    x = pd.read_csv(d.root / "schaffer_input_by_phase.csv").pivot(index="repeat", columns="phase")
    inp, res = x["input_pyramidal_hz"], x["output_pyramidal_hz"]
    ratio = res / inp
    p = stats.ttest_1samp(ratio["final"] - ratio["initial"], 0).pvalue
    fig = s.plt.figure(figsize=(1.9, 2.0), dpi=s.DPI)
    ax = s.inch_axes(fig, 0.50, 0.442, 0.22, 0.336)
    lo, hi = 4.75, 5.25
    ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.6, ls="--", zorder=1)
    for k in inp.index:
        ax.plot([inp.loc[k, "initial"], inp.loc[k, "final"]], [res.loc[k, "initial"], res.loc[k, "final"]], color="0.70", lw=0.5, zorder=2)
    for phase, marker in (("initial", "o"), ("final", "s")):
        ax.scatter(inp[phase], res[phase], s=12, marker=marker, color=s.PCOL[phase], edgecolors="#333333", linewidths=0.35, zorder=5, label=s.SHORT[phase])
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xticks=[4.8, 5.0, 5.2], yticks=[4.8, 5.0, 5.2])
    ax.legend(frameon=False, loc="lower right", handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)
    s.finish(ax, "Schaffer input (Hz)", "Pyramidal output (Hz)", f"Output/input, p = {p:.2f}")
    s.save(fig, out, "Fig6i_input_output")


def lines_trajectory_matrix(d, out):
    fig = s.plt.figure(figsize=(2.26, 1.9), dpi=s.DPI)
    gs = s.row_grid(fig, 2, 0.39, 0.05, 0.42, top=0.88, bottom=0.25)
    for i, hz in enumerate((10, 20)):
        s.phase_boxes(fig.add_subplot(gs[i]), d.matrix(f"ratio_{hz}hz"), f"ratio_{hz}hz", d, "Peak / neighbours" if i == 0 else None, f"{hz} Hz")
    s.save(fig, out, "SuppFig9f_update_lines")
    s.supp_g_trajectory(d, out, size=(2.32, 1.60), fs=7.0, fit_in=(0.16, 0.16, 1.50, 1.48), cbar_rect=(0.735, 0.10, 0.045, 0.80), name="SuppFig9g_state_trajectory")
    dec = d.dec["rbf"]
    c = 100.0 * np.array(dec["confusion_rows"])
    fig = s.plt.figure(figsize=(1.50, 1.9), dpi=s.DPI)
    ax = s.inch_axes(fig, 0.44, 0.475, 0.06, 0.425)
    ax.imshow(c, cmap="Greys", vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{c[i, j]:.0f}", ha="center", va="center", fontsize=s.FONT_PT - 1, color="white" if c[i, j] > 55 else "black")
    names = [s.SHORT[p] for p in s.PHASES]
    ax.set_xticks(range(5), names, rotation=45, ha="right")
    ax.set_yticks(range(5), names)
    ax.tick_params(width=s.AXIS_LW, length=2.0, pad=1.5)
    for z in ax.spines.values():
        z.set_linewidth(s.AXIS_LW)
    ax.set_xlabel("Predicted", labelpad=1.5)
    ax.set_ylabel("True", labelpad=1.5)
    ax.set_title(f"{100 * dec['accuracy']:.0f} \u00b1 {100 * dec['sd']:.0f}%\n(chance 20%)", pad=3)
    s.save(fig, out, "SuppFig9h_decoding_confusion")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("main", "supp"):
        sys.exit(__doc__)
    {"main": input_output, "supp": lines_trajectory_matrix}[sys.argv[1]](s.Data(sys.argv[2]), Path(sys.argv[3]))
