# -*- coding: utf-8 -*-
"""Supplementary Fig 7 (c, e, g, h, i, j): the Section 4 one-at-a-time sweeps, redrawn from the revised 15 C runs (s4sweep_hh15).

The submitted panels came from build_supp_fig7_sweep_panels.py, which reads _supp_fig7_sensitivity_runner.SWEEP_AXES and
supp_fig7_sweep_results/*.csv; neither is in the revision tree.  The axes, levels and plotted metrics below are taken from the job
generator of the revised sweep (server/jobs/gen_s4sweep.py) and from the submitted figure (Figures_in_Article/Supplementary_Figure_7);
the data from the summary of run/summarize_s4.py --json.  Average the four non-minimum phases WITHIN each
repeat before computing mean and SEM across repeats, P-P and I-P, baseline level dashed.  noise_sigma is not shown.
Ra is co-varied with the NetCon delay (17.7, 26.5, 35.4, 53.1, 70.8 ohm cm; the velocity follows Ra) - in the caption, not on the axis,
where the bold label did not fit.

    python run/summarize_s4.py figures_data/s4sweep_hh15 --json <summary.json>
    $env:S4SWEEP_JSON = <summary.json>; python figures/S4/run_rev_supp7_sweep.py

 (paired ISI 8 ms chosen): S4SWEEP_ISI_LEVELS="4,6,8,12,20" gives the levels of the paired-ISI axis when its baseline is 8 ms
(runs/s4sweep_hh15isi8_isiaxis); the other six axes are the same as before.
"""
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["font.size"] = 7
mpl.rcParams["font.weight"] = "bold"
mpl.rcParams["axes.labelweight"] = "bold"
mpl.rcParams["svg.fonttype"] = "none"
# Arial for math; upright by default, symbols of quantities with \mathit (bold italic)
mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial:bold", "mathtext.it": "Arial:bold:italic",
                     "mathtext.bf": "Arial:bold", "mathtext.default": "rm"})

REV = Path(__file__).resolve().parents[3]
SUMMARY = Path(os.environ.get("S4SWEEP_JSON", REV / "figures_data/s4_audit_20261217/s4sweep_c06skip_summary.json"))
OUT = Path(os.environ.get("FIG_OUT_DIR", REV / "figures_rev" / "SuppFig7"))
PANEL_FIGSIZE = tuple(float(v) for v in os.environ.get("S4SWEEP_FIGSIZE", "1.95,2.0").split(","))
FS = 7.0                                      # every text 7 pt (labels were 6-6.5, legend 5, 'baseline' 5.5)
GBAR = r"$\bar{\mathit{g}}_{\mathrm{Na}}$ & $\bar{\mathit{g}}_{\mathrm{K}}$"
BASELINE_LEVEL_IDX = 2
LW_SPINE = 1.0

# letter: (axis, x values, x label, metric, y label, scale)
PANELS = {
    "c": ("axon_geom", [0.7, 0.85, 1.0, 1.15, 1.3], "Axon diameter scale (\u00d7 baseline)", "velocity_m_s",
          "AP conduction velocity (\u03bcm/ms)", 1000.0),
    "e": ("phase_duration", [0.10, 0.15, 0.20, 0.25, 0.30], "Recovery phase duration fraction", "psp_amplitude_mV",
          "Single PSP amplitude (mV)", 1.0),
    "g": ("stim_isi", [4, 6, 8, 12, 20], "Paired-stim ISI (ms)", "paired_max_amplitude_mV",
          "Paired PSP summation (mV)", 1.0),
    "h": ("netcon_delay_ra", [0.1, 0.3, 0.5, 0.8, 1.2], "NetCon delay (ms)", "velocity_m_s",
          "AP conduction velocity (\u03bcm/ms)", 1000.0),
    "i": ("syn_weight", [0.5, 0.75, 1.0, 1.25, 1.5], "Synaptic weight scale (\u00d7 baseline)", "psp_amplitude_mV",
          "Single PSP amplitude (mV)", 1.0),
    "j": ("excitability", [0.7, 0.85, 1.0, 1.15, 1.3], GBAR + " scale (\u00d7 baseline)", "last_node_peak_mV",
          "Terminal AP peak (mV)", 1.0),
}
if os.environ.get("S4SWEEP_ISI_LEVELS"):
    _g = PANELS["g"]
    PANELS["g"] = (_g[0], [float(x) for x in os.environ["S4SWEEP_ISI_LEVELS"].split(",")], *_g[2:])
TITLES = {"c": "Axon diameter scale", "e": "Recovery phase duration fraction", "g": "Paired-stim ISI", "h": "NetCon delay",
          "i": "Synaptic weight scale", "j": GBAR + " scale"}
if os.environ.get("S4SWEEP_SHORT") == "1":   # assembled figure; the long x labels ran past the narrow panels
    _x = {"c": "Scale (\u00d7 baseline)", "e": "Duration fraction", "g": "Interval (ms)", "h": "Delay (ms)", "i": "Scale (\u00d7 baseline)",
          "j": "Scale (\u00d7 baseline)"}
    PANELS = {k: (v[0], v[1], _x[k], *v[3:]) for k, v in PANELS.items()}
    TITLES = {"c": "Axon diameter", "e": "Recovery phase duration", "g": "Paired-pulse interval", "h": "NetCon delay",
              "i": "Synaptic weight", "j": GBAR}
CONN_STYLE = {"P-P": ("EPSP", "#1f77b4", "s"), "I-P": ("IPSP", "#9467bd", "P")}


def mean_sem(vals):
    v = np.asarray([x for x in vals if isinstance(x, (int, float)) and np.isfinite(x)], float)
    if v.size == 0:
        return np.nan, np.nan, 0
    if v.size == 1:
        return float(v[0]), np.nan, 1
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)), int(v.size)


def values(groups, axis, level, conn, metric, scale):
    key = f"{axis}_L{level + 1}", conn
    g = groups[key]
    ids = g["repeats"]
    if len(set(ids)) != len(ids) or len(ids) != g["n"]:
        raise ValueError(f"Invalid repeat IDs at {key}")
    if SUMMARY.name == "s4sweep_c06skip_summary.json" and sorted(ids) != list(range(8)):
        raise ValueError(f"Missing production repeats at {key}: {ids}")
    phases = {row["phase"]: row for row in g["phases"]}
    names = ("initial", "degradation", "recovery", "final")
    if set(phases) != {*names, "minimum"} or len(g["phases"]) != 5:
        raise ValueError(f"Incorrect phase grid at {key}")
    # summarize_s4 exports every phase in the order of g['repeats'], using
    # null for an absent velocity. Dropping missing observations before the
    # transpose would align different repeats and give an invalid SEM.
    data = np.asarray([phases[ph][metric] for ph in names], dtype=float)
    if data.shape != (4, len(ids)) or np.isinf(data).any():
        raise ValueError(f"Invalid sweep data at {key}")
    if key == ("netcon_delay_ra_L1", "I-P") and np.isnan(data).all():
        return []
    if not np.isfinite(data).all():
        raise ValueError(f"Incomplete phase quartet at {key}")
    return (data.mean(axis=0) * scale).tolist()


def style(ax):
    for s in ("top", "bottom", "left", "right"):
        ax.spines[s].set_color("black")
        ax.spines[s].set_linewidth(LW_SPINE)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")


def main():
    data = json.load(open(SUMMARY, encoding="utf-8"))
    groups = {(d["batch"], d["conn"]): d for d in data}
    if len(groups) != len(data):
        raise ValueError("Duplicate batch/connection in sweep input")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for letter, (axis, xs, xlabel, metric, ylabel, scale) in PANELS.items():
        fig, ax = plt.subplots(figsize=PANEL_FIGSIZE)
        for conn, (psp, color, marker) in CONN_STYLE.items():
            means, sems = [], []
            for li, x in enumerate(xs):
                m, s, n = mean_sem(values(groups, axis, li, conn, metric, scale))
                means.append(m)
                sems.append(s)
                rows.append((letter, axis, conn, x, metric, m, s, n))
            ax.errorbar(xs, means, yerr=sems, color=color, marker=marker, markersize=4.0, markerfacecolor=color,
                        markeredgecolor="black", markeredgewidth=0.5, lw=1.2, capsize=2.5, elinewidth=0.9,
                        label=f"{conn} ({psp})", zorder=3)
        bx = xs[BASELINE_LEVEL_IDX]
        ax.axvline(bx, color="gray", ls="--", lw=0.9, alpha=0.7, zorder=1)
        ax.text(bx, ax.get_ylim()[1], "baseline", fontsize=FS, fontweight="bold", ha="center", va="bottom", color="gray",
                clip_on=False)
        ax.set_xlabel(xlabel, fontsize=FS, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=FS, fontweight="bold")
        ax.set_title(TITLES[letter], fontsize=7, fontweight="bold", pad=12)
        leg = ax.legend(fontsize=FS, frameon=True, edgecolor="black", framealpha=0.9, handlelength=1.1, borderpad=0.3,
                        labelspacing=0.25, loc="best")
        for t in leg.get_texts():
            t.set_fontweight("bold")
        if letter not in os.environ.get("S4SWEEP_LEGEND", "c,e,g,h,i,j"):
            leg.remove()             # one legend per row of the assembled figure
        style(ax)
        fig.tight_layout()
        base = OUT / f"SuppFig7{letter}_s4sweep_{axis}"
        for ext, kw in ((".png", dict(dpi=400)), (".svg", {}), (".tiff", dict(dpi=900, pil_kwargs={"compression": "tiff_lzw"}))):
            fig.savefig(str(base) + ext, bbox_inches="tight", pad_inches=0.05, facecolor="white", **kw)
        plt.close(fig)
        print("saved", base.name)
    with open(OUT / "SuppFig7_sweep_values.csv", "w", encoding="utf-8") as fh:
        fh.write("panel,axis,conn,level_value,metric,mean,sem,n\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")


if __name__ == "__main__":
    main()
