# -*- coding: utf-8 -*-
"""Fig 3(f) as one panel: the four waveform examples side by side (P-P, P-I, I-I, I-P), presynaptic membrane
potential above and postsynaptic below (8:2), mean +- s.d. over the repeats at the MY- wrap number (lowest with 100 % transmission) and the
MY+ wrap number (highest), y-axis titles on the first column only.  Data, colours, line widths and fonts as in figure3_waveform_example.py;
the final height is set by _fixed_height_patch (FIG_TARGET_HEIGHTS) to that of the combo panels in the same row.
"""
import os
import sys

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure3_waveform_example as W  # noqa: E402  (style, data paths from the environment, trace loader)
import _fixed_height_patch  # noqa: F401,E402
from s3_paired_stats import myminus_layer

ORDER = [("pyramidal", "pyramidal", "EPSP", "P-P", "#4472C4"), ("pyramidal", "interneuron", "EPSP", "P-I", "#F39C12"),
         ("interneuron", "interneuron", "IPSP", "I-I", "#E74C3C"), ("interneuron", "pyramidal", "IPSP", "I-P", "#9C27B0")]


def main():
    df = pd.read_csv(W.CSV_PATH)
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial:bold",
                         "mathtext.it": "Arial:bold:italic", "mathtext.bf": "Arial:bold"})
    # 4.05 in wide; about 4.15 in after the tight crop, so
    # that (e) + (f) is as wide as (g) + (h) + (i)
    fig = plt.figure(figsize=(4.05, 2.3))
    gs = gridspec.GridSpec(2, 4, figure=fig, height_ratios=[8, 2], hspace=0.08, wspace=0.70,
                           left=0.15, right=0.99, top=0.90, bottom=0.17)
    for col, (pre, post, psp, label, color) in enumerate(ORDER):
        sub = df[(df.pre_type == pre) & (df.post_type == post)].copy()
        sub["myelin_layers"] = pd.to_numeric(sub["myelin_layers"], errors="coerce")
        lo = myminus_layer(sub)
        hi = int(sub["myelin_layers"].max())
        t_lo, t_hi = W.WINDOW_MS[psp]
        grid, pre_minus, post_minus = W.load_repeat_traces(pre, post, lo, t_lo, t_hi)
        _, pre_plus, post_plus = W.load_repeat_traces(pre, post, hi, t_lo, t_hi)
        if any(len(traces) != W.N_REPEATS for traces in (pre_minus, post_minus, pre_plus, post_plus)):
            raise ValueError(f"Incomplete set of paired {label} traces")
        ax_pre = fig.add_subplot(gs[0, col])
        ax_post = fig.add_subplot(gs[1, col], sharex=ax_pre)
        style = {"minus": ("#7F8C8D", f"{lo}"), "plus": (color, f"{hi}")}
        for ax, a_minus, a_plus in ((ax_pre, pre_minus, pre_plus), (ax_post, post_minus, post_plus)):
            for arr, key in ((a_minus, "minus"), (a_plus, "plus")):
                c, lab = style[key]
                mean = arr.mean(axis=0)
                std = arr.std(axis=0, ddof=1)
                ax.plot(grid, mean, "-", color=c, linewidth=W.LW_SPINE, label=lab, zorder=3)
                ax.fill_between(grid, mean - std, mean + std, color=c, alpha=0.22, zorder=1, linewidth=0)
            for spine in ax.spines.values():
                spine.set_color("black")
                spine.set_linewidth(W.LW_SPINE)
            W.bold_ticks(ax)
        if col == 0:
            vm = r"$\mathit{V}_{\mathrm{m}}$ (mV)"
            ax_pre.set_ylabel("Presynaptic\n" + vm, fontsize=7, labelpad=2, fontweight="bold")
            ax_post.set_ylabel("Postsynaptic\n" + vm, fontsize=7, labelpad=2, fontweight="bold")
        ax_post.set_xlabel("Time (ms)", fontsize=7, labelpad=3, fontweight="bold")
        # integer ticks on the small postsynaptic axes: labels such as -72.5 reached the axes of the column to the left at 3.7 in width
        ax_post.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        plt.setp(ax_pre.get_xticklabels(), visible=False)
        leg = ax_pre.legend(loc="upper right", fontsize=7, frameon=True, edgecolor="black", framealpha=0.9, facecolor="white",
                            handlelength=0.9, borderpad=0.25, labelspacing=0.2, handletextpad=0.35,
                            title="Wraps", title_fontproperties={"size": 7, "weight": "bold"})
        for text in leg.get_texts():
            text.set_fontweight("bold")
        ax_pre.set_title(f"{label} ({psp})", fontsize=7, fontweight="bold")
    out = os.path.join(W.OUT_DIR, "Figure3f_waveform_examples_combined")
    fig.savefig(out + ".png", dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(out + ".svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    main()
