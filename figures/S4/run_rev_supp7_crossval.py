# -*- coding: utf-8 -*-
"""Supplementary Fig 7 (d, f): the dependence on myelin loss in the two single-synapse paradigms, side by side, redrawn from the
revised 15 C runs: Section 3 (static wrap count; s3_prod_hh15) on the left, Section 4 (dynamic myelin index; s4_prod_hh15isi8, paired
interval 8 ms) on the right.  All four connection types overlaid; mean +- SEM over the 8 repeats.

(d) synaptic transmission success (%), (f) recorded single-stimulus PSP amplitude (mV, including failed releases).
Section 4: for skip-window runs, use the last recorded presynaptic myelin update before each single stimulus (Fig 4g).
Initial and Final share index 1: average them within repeat, then compute mean and SEM across eight repeats.
Both abscissae increase with myelination (the submitted right-hand plots ran the other way).  In (d) the points of the four connection
types are offset horizontally so that overlapping 100 % values stay visible.

    python figures/S4/run_rev_supp7_crossval.py      ($env:S3_SRC, $env:S4_SRC to override the inputs)
"""
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _s4_phase_records import KEYS, REPEATS, check_grid, load_phase_records

mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["font.size"] = 7
mpl.rcParams["font.weight"] = "bold"
mpl.rcParams["axes.labelweight"] = "bold"
mpl.rcParams["svg.fonttype"] = "none"

REV = Path(__file__).resolve().parents[2]
PRODUCTION = REV / "results/ca1-only-soma-20-terminal0-v1/production"
S3_CSV = Path(os.environ.get("S3_SRC", PRODUCTION / "static/baseline")) / "merged" / "myelin_wraps_gradient" / \
    "neuron_specific_myelin_complete_summary.MERGED_final.csv"
S4_ROOT = Path(os.environ.get("S4_SRC", PRODUCTION / "changing/baseline")) / "merged"
OUT = Path(os.environ.get("FIG_OUT_DIR", REV / "figures_rev" / "SuppFig7"))
LW_SPINE = 1.0
FIGSIZE = tuple(float(v) for v in os.environ.get("S4XV_FIGSIZE", "3.9,2.05").split(","))
FS = 7.0                                      # every text 7 pt (labels were 6-6.5 pt, legend 4.8 pt)
# label: (pre, post, PSP type, colour, marker, x offset in wraps, x offset in index)
CONN = {"P-P": ("pyramidal", "pyramidal", "EPSP", "#1f77b4", "s", -0.24, -0.012),
        "P-I": ("pyramidal", "interneuron", "EPSP", "#ff7f0e", "D", -0.08, -0.004),
        "I-P": ("interneuron", "pyramidal", "IPSP", "#9467bd", "P", 0.08, 0.004),
        "I-I": ("interneuron", "interneuron", "IPSP", "#d62728", "v", 0.24, 0.012)}


def sem(v):
    v = np.asarray(v, float)
    if v.size != len(REPEATS) or not np.isfinite(v).all():
        raise ValueError("Expected eight finite repeat-level values")
    return float(v.std(ddof=1) / np.sqrt(v.size))


def s3_table():
    m = pd.read_csv(S3_CSV)
    if set(zip(m.pre_type, m.post_type)) != {v[:2] for v in CONN.values()} or not (m.repeat_index + 1 == m["repeat"]).all():
        raise ValueError("S3 cross-validation input: inconsistent connections or repeat numbering")
    rows = []
    for lab, (pre, post, *_rest) in CONN.items():
        g = m[(m.pre_type == pre) & (m.post_type == post)]
        for w, gg in g.groupby("myelin_layers"):
            if sorted(gg["repeat"]) != list(REPEATS):
                raise ValueError(f"S3 {lab}, wraps={w}: missing, duplicate or unexpected repeat")
            succ = gg.synaptic_transmission_success.astype(float) * 100
            amp = gg.single_psp_amplitude.astype(float)
            rows.append(dict(paradigm="S3", conn=lab, x=float(w), success=succ.mean(), success_sem=sem(succ), amp=amp.mean(),
                             amp_sem=sem(amp), n=len(gg)))
    return pd.DataFrame(rows)


def s4_table(records=None):
    df = load_phase_records(S4_ROOT) if records is None else records.copy()
    check_grid(df)
    # Optional correction for legacy runs only. Version C uses the untruncated amplitudes.
    corr_path = os.environ.get("S4_CORRECTED_CSV", "")
    if corr_path and os.environ.get("S4_NO_JUMP_CORRECTION") != "1":
        corr = pd.read_csv(corr_path)
        check_grid(corr)
        df["amp"] = corr.set_index(KEYS).loc[pd.MultiIndex.from_frame(df[KEYS]), "amplitude"].to_numpy()
    if not np.isfinite(df[["x", "success", "amp", "layers"]].to_numpy(float)).all():
        raise ValueError("S4 cross-validation input has missing or non-finite values")
    if not df.groupby(["conn", "phase"]).x.nunique().eq(1).all():
        raise ValueError("S4: a phase has different myelin indices across repeats")
    endpoints = df.phase.isin(["initial", "final"])
    if not (df.x.eq(1) == endpoints).all() or not df.groupby("conn").x.nunique().eq(4).all():
        raise ValueError("S4: only Initial and Final should share an index (1)")
    rows = []
    for (lab, x), g in df.groupby(["conn", "x"]):
        by_repeat = g.groupby("repeat")[["success", "amp"]].mean()
        rows.append(dict(paradigm="S4", conn=lab, x=x, success=by_repeat.success.mean(), success_sem=sem(by_repeat.success),
                         amp=by_repeat.amp.mean(), amp_sem=sem(by_repeat.amp), n=len(by_repeat),
                         phases="+".join(g.phase.unique()), layers=float(g.layers.mean()), index_source=g.index_source.iloc[0]))
    return pd.DataFrame(rows)


def style(ax):
    for s in ("top", "bottom", "left", "right"):
        ax.spines[s].set_color("black")
        ax.spines[s].set_linewidth(LW_SPINE)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")


def draw(t3, t4, metric, ylabel, title, letter, dodge):
    fig, (a3, a4) = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    for lab, (_pre, _post, psp, color, marker, dx3, dx4) in CONN.items():
        for ax, t, dx in ((a3, t3, dx3), (a4, t4, dx4)):
            g = t[t.conn == lab].sort_values("x")
            x = g.x.values + (dx if dodge else 0.0)
            ax.errorbar(x, g[metric].values, yerr=g[f"{metric}_sem"].values, color=color, marker=marker, markersize=3.8,
                        markerfacecolor=color, markeredgecolor="black", markeredgewidth=0.5, lw=1.1, capsize=2.0, elinewidth=0.8,
                        label=f"{lab} ({psp})", zorder=3)
    a3.set_xlabel("Myelin wraps (Section 3)", fontsize=FS, fontweight="bold")
    a3.set_xticks([2, 4, 6, 8, 10, 12, 14, 16])
    a3.set_xlim(0.8, 17.2)
    xlabel = "Held myelin index (Section 4)" if t4.index_source.eq("held").all() else "Myelin index at stimulus (Section 4)"
    a4.set_xlabel(xlabel, fontsize=FS, fontweight="bold")
    a4.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    a4.set_xlim(-0.04, 1.06)
    a3.set_ylabel(ylabel, fontsize=FS, fontweight="bold")
    a3.set_title("Static (wrap count)", fontsize=FS, fontweight="bold")
    a4.set_title("Dynamic (myelin index)", fontsize=FS, fontweight="bold")
    # Keep the 7 pt legend below the P-I curve at 10 wraps in the manuscript layout.
    leg = a3.legend(fontsize=FS, frameon=True, edgecolor="black", framealpha=0.9, handlelength=1.0,
                    borderpad=0.15, labelspacing=0.05, handletextpad=0.28, borderaxespad=0.18, loc="lower right")
    for tx in leg.get_texts():
        tx.set_fontweight("bold")
    for ax in (a3, a4):
        style(ax)
    fig.suptitle(title, fontsize=7, fontweight="bold", y=0.99)
    fig.tight_layout(w_pad=0.6)
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / f"SuppFig7{letter}_s3_s4_{metric}"
    for ext, kw in ((".png", dict(dpi=400)), (".svg", {}), (".tiff", dict(dpi=900, pil_kwargs={"compression": "tiff_lzw"}))):
        fig.savefig(str(base) + ext, bbox_inches="tight", pad_inches=0.05, facecolor="white", **kw)
    plt.close(fig)
    print("saved", base.name)


def main():
    t3, t4 = s3_table(), s4_table()
    draw(t3, t4, "success", "Transmission success (%)", "Synaptic transmission success", "d", dodge=True)
    draw(t3, t4, "amp", "Single PSP amplitude (mV)", "Single-stimulus PSP amplitude", "f", dodge=False)
    tab = pd.concat([t3, t4], ignore_index=True)
    tab.to_csv(OUT / "SuppFig7df_crossval_values.csv", index=False)
    with pd.option_context("display.width", 200):
        print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
