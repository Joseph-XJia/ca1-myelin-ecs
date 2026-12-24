# -*- coding: utf-8 -*-
"""Fig 4.1E (submitted Fig 1e): myelin volume fraction per sublayer, MY- and MY+, mean +- SD over the 8 geometries of each layer.

The submitted panel (first version, Section_1/plot_myelination_ratio.py) drew six repeats typed into the code.  Here the
8 repeats are read from myelin_statistics_summary_<layer>.json (statistics[i].myelin_volume_fraction.MY{plus,minus}_percent, myelin area
over the whole domain, calculate_myelin_statistics.py), which the fill of the dense geometries does not change.  No test: the difference
between the conditions is set by the numbers of myelin layers.  Chart as submitted (horizontal bars, SD error bars, Arial 8 pt bold),
except that both bars start at 0: the submitted chart stacked MY+ after MY-, so its MY+ bar ended at MY- + MY+.  The axis is
labelled myelin volume fraction, the term of the text.
S1_DENSE_DIR (optional): each geometry is checked against <dir>/dense20_<rep>_<layer>.ref.json (porosities before the fill).

    python figures/S1/run_rev_fig1e_myelin.py
"""
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REV = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("S1_MYELIN_JSON_DIR", REV / "figures_data" / "s1_fig1e"))
OUT = Path(os.environ.get("FIG_OUT_DIR", REV / "figures_rev" / "Fig1"))
LAYERS = [("SO", "stratum_oriens"), ("SP", "pyramidal_layer"), ("SR", "stratum_radiatum"), ("SLM", "stratum_lacunosum")]
LABELS = ["MY\u2212", "MY+"]
COLORS = [(1.0, 0.0, 0.0), (160 / 255, 160 / 255, 164 / 255)]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
                     "font.weight": "bold", "axes.labelweight": "bold", "axes.unicode_minus": False, "pdf.fonttype": 42,
                     "svg.fonttype": "none"})


def load():
    data = np.full((len(LAYERS), 2, 8), np.nan)
    dense = os.environ.get("S1_DENSE_DIR")
    for i, (short, layer) in enumerate(LAYERS):
        stats_ = json.load(open(DATA / f"myelin_statistics_summary_{short}.json", encoding="utf-8"))["statistics"]
        reps = sorted(stats_, key=lambda s: s["sim_index"])
        assert [s["sim_index"] for s in reps] == list(range(1, 9)), f"{short}: repeats {[s['sim_index'] for s in reps]}"
        for s in reps:
            mvf = s["myelin_volume_fraction"]
            data[i, 0, s["sim_index"] - 1] = mvf["MYminus_percent"]
            data[i, 1, s["sim_index"] - 1] = mvf["MYplus_percent"]
            if dense:
                ref = json.load(open(os.path.join(dense, f"dense20_{s['sim_index']}_{layer}.ref.json")))
                same = (abs(ref["porosity_myelin_before"] - s["porosity_myelin"]) < 1e-6
                        and abs(ref["porosity_bare_before"] - s["porosity_bare"]) < 1e-6)
                if not same:
                    print(f"MISMATCH {short} {s['sim_index']}: json {s['porosity_myelin']:.6f}/{s['porosity_bare']:.6f}, dense source "
                          f"{ref['porosity_myelin_before']:.6f}/{ref['porosity_bare_before']:.6f} ({ref['source']})")
    return data


def draw(mean, sd, base):
    fig, ax = plt.subplots(figsize=(3.0, 1.5))
    bar_height = 0.75
    y = np.arange(len(LAYERS))
    edges = mean.copy()
    handles = {}
    # both bars start at 0, MY- drawn over MY+ (the conditions are alternatives, not parts of one whole)
    for j in (1, 0):
        handles[j] = ax.barh(y, mean[:, j], height=bar_height, color=COLORS[j], edgecolor="white", linewidth=0.5, label=LABELS[j],
                             zorder=2 + 0.2 * (1 - j),
                             xerr=sd[:, j], error_kw=dict(ecolor="0.2", elinewidth=0.45, capsize=1.15, capthick=0.35, zorder=3))
    for row in range(len(LAYERS) - 1):
        for j in range(2):
            ax.plot([edges[row, j], edges[row + 1, j]], [y[row] + bar_height / 2, y[row + 1] - bar_height / 2], color="black",
                    linewidth=0.58, zorder=1.5, clip_on=False, solid_capstyle="butt")
    ax.set_yticks(y)
    ax.set_yticklabels([s for s, _ in LAYERS], fontsize=8, fontweight="bold")
    ax.set_xlabel("Myelin volume fraction (%)", fontsize=8, fontweight="bold")
    ax.set_xlim(0, float(np.max(mean + sd)) * 1.15)
    for lab in ax.get_xticklabels():
        lab.set_fontweight("bold")
    ax.set_yticks(np.arange(len(LAYERS) - 1) + 0.5, minor=True)
    ax.grid(which="minor", axis="y", linestyle="--", alpha=0.7, color="gray", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", which="major", left=True, right=False, length=5, width=1, direction="out")
    ax.tick_params(axis="x", direction="out")
    ax.legend([handles[0], handles[1]], [LABELS[0], LABELS[1]], loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8,
              prop={"weight": "bold"}, handlelength=1.0, handleheight=1.0)
    plt.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".png", {"dpi": 600}), (".svg", {}), (".pdf", {}),
                    (".tiff", {"dpi": 900, "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(str(OUT / base) + ext, bbox_inches="tight", **kw)
    plt.close(fig)
    print("saved", base)


def main():
    data = load()
    mean, sd = data.mean(axis=2), data.std(axis=2, ddof=1)
    for i, (short, _) in enumerate(LAYERS):
        ratio = data[i, 0] / data[i, 1]
        print(f"{short}: MY- {mean[i, 0]:.2f} +- {sd[i, 0]:.2f} %, MY+ {mean[i, 1]:.2f} +- {sd[i, 1]:.2f} % (n = 8); MY-/MY+ per geometry "
              f"{ratio.min():.3f}-{ratio.max():.3f}")
    print(f"pooled: MY- {data[:, 0].mean():.2f} %, MY+ {data[:, 1].mean():.2f} %, MY-/MY+ {data[:, 0].mean() / data[:, 1].mean():.3f}")
    draw(mean, sd, "Fig1e_myelin_volume_fraction")


if __name__ == "__main__":
    main()
