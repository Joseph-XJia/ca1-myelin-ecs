# -*- coding: utf-8 -*-
"""Supplementary Fig 9 as four single panels in the style of the Part 2 curve panels (Fig 2d, e: Arial bold 7 pt, boxed axes with a light

Data: the archived run of explicit_glutamate/explicit_glutamate_cleft.py (release_model_results: traces of the packed 20 nm geometries
and of the same geometries with MY+ lambda set to 1.6, summary, sensitivity table), checked as in its --replot; receptor occupancies
recomputed from the archived concentrations with its receptor.  No panel letters; a, b, c at the canvas of Fig 2d, e (2.82 x 2.42 in),
d wider for its row labels and with its legend below the axes (same axes height).

    FIG_OUT_DIR=<dir> python supp_fig9_explicit_panels.py"""
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REV = Path(__file__).resolve().parents[3]
SRC = REV / "explicit_glutamate" / "release_model_results"
OUT = Path(os.environ.get("FIG_OUT_DIR", REV / "figures_rev" / "_suppfig9_1222"))
spec = importlib.util.spec_from_file_location("eg", REV / "explicit_glutamate" / "explicit_glutamate_cleft_dense.py")
eg = importlib.util.module_from_spec(spec)
sys.modules["eg"] = eg                       # dataclasses look the module up while the class is built
spec.loader.exec_module(eg)

FONT_PT, AXIS_LW, LINE_LW = 7, 0.8, 1.2
MY_COLOR = {"MY+": "0.45", "MY-": "#d62728"}
LAMBDA_COLOR = "#2e79b5"
CANVAS = tuple(float(v) for v in os.environ.get("S9_CANVAS", "2.82,2.42").split(","))   # 3.04,2.42 for the assembled figure
MARGINS = {"left": 0.495, "right": 0.055, "bottom": 0.40, "top": 0.33}       # inches, as Fig 2d, e (bottom +0.015: "(ms)" descenders)
AX_W, AX_H = CANVAS[0] - MARGINS["left"] - MARGINS["right"], CANVAS[1] - MARGINS["bottom"] - MARGINS["top"]
GEOMETRY = {"packed_20nm": ("-", "Packed, 20 nm gap"), "packed_20nm_invivo_lambda": ((0, (4, 2.5)), "MY+ \u03bb set to 1.6")}
RATIO_LABELS = ["Glutamate at PSD, peak (rim)", "Glutamate at PSD, integral", "AMPA occupancy, peak", "AMPA occupancy, integral",
                "NMDA occupancy, peak", "NMDA occupancy, integral", "GABA$_\\mathrm{A}$ kinetics, integral", "Extrasynaptic NMDA, integral"]

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": FONT_PT, "font.weight": "bold",
                     "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.titlesize": FONT_PT, "axes.labelsize": FONT_PT,
                     "axes.linewidth": AXIS_LW, "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial:bold", "mathtext.it": "Arial:bold:italic",
                     "mathtext.bf": "Arial:bold", "mathtext.default": "bf", "svg.fonttype": "none", "pdf.fonttype": 42,
                     "axes.unicode_minus": True})


def load():
    summary = json.loads((SRC / "explicit_glutamate_summary.json").read_text(encoding="utf-8"))
    traces = {}
    for name in GEOMETRY:
        with np.load(SRC / f"traces_{name}.npz", allow_pickle=False) as z:
            for suffix, cond in (("pos", "MY+"), ("neg", "MY-")):
                res = {k: z[f"{k}_{suffix}"] for k in ("t", "c_psd", "c_shell", "c_rim")}
                np.testing.assert_allclose(res["c_rim"].max(), summary["results"][name][cond]["psd_peak_mM"])
                np.testing.assert_allclose(eg.trapz(res["c_psd"], res["t"]), summary["results"][name][cond]["psd_integral_mM_ms"])
                traces[(name, cond)] = res
    with (SRC / "explicit_glutamate_sensitivity.csv").open(encoding="utf-8-sig") as fh:
        sens = [{k: float(row[k]) for k, _ in eg.KEYS} for row in csv.DictReader(fh)]
    assert len(sens) == 17, "baseline and the 16 perturbations"
    return summary, traces, sens


def new_panel():
    w, h = CANVAS
    fig = plt.figure(figsize=CANVAS, facecolor="white")
    return fig, fig.add_axes([MARGINS["left"] / w, MARGINS["bottom"] / h, AX_W / w, AX_H / h])


def style(ax, title):
    ax.set_title(title, pad=4)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(AXIS_LW)
        sp.set_color("black")
    ax.tick_params(axis="both", which="major", width=AXIS_LW, length=3, colors="black")
    ax.tick_params(axis="both", which="minor", width=0.6, length=1.8, colors="black")


def legend(ax, handles, **kw):
    leg = ax.legend(handles=handles, frameon=False, handlelength=1.8, handletextpad=0.4, labelspacing=0.3, borderaxespad=0.4, **kw)
    for t in leg.get_texts():
        t.set_fontweight("bold")
    return leg


def key_handles(style_items):
    return ([Line2D([0], [0], color=MY_COLOR["MY+"], lw=LINE_LW, label="MY+"),
             Line2D([0], [0], color=MY_COLOR["MY-"], lw=LINE_LW, label="MY\u2212")]
            + [Line2D([0], [0], color="black", lw=LINE_LW, linestyle=ls, label=lab) for ls, lab in style_items])


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=600, facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", facecolor="white")
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    inside = bb.x0 >= -1e-3 and bb.y0 >= -1e-3 and bb.x1 <= w + 1e-3 and bb.y1 <= h + 1e-3
    print(f"{stem}: {w:.2f} x {h:.2f} in, ink {bb.x0:.3f}-{bb.x1:.3f} x {bb.y0:.3f}-{bb.y1:.3f}" + ("" if inside else "  CLIPPED"))
    plt.close(fig)


def concentration_panel(traces, key, ylabel, title, stem, xlim, ylim, scale, loc):
    fig, ax = new_panel()
    for name, (ls, _) in GEOMETRY.items():
        for cond in ("MY+", "MY-"):
            res = traces[(name, cond)]
            ax.loglog(res["t"][1:], np.maximum(res[key][1:] * scale, ylim[0] * 1e-3), color=MY_COLOR[cond], lw=LINE_LW, linestyle=ls,
                      zorder=3 if cond == "MY-" else 2)
    ax.set(xlim=xlim, ylim=ylim, xlabel="Time after release (ms)", ylabel=ylabel)
    style(ax, title)
    legend(ax, key_handles([(ls, lab) for ls, lab in GEOMETRY.values()]), loc=loc)
    save(fig, stem)


def receptor_panel(traces):
    fig, ax = new_panel()
    for cond in ("MY+", "MY-"):
        res = traces[("packed_20nm", cond)]
        for rec, ls in (("AMPA", "-"), ("NMDA", ":")):
            r = eg.receptor(res["t"], res["c_psd"], *eg.RECEPTORS[rec])
            ax.semilogx(res["t"][1:], r[1:], color=MY_COLOR[cond], lw=LINE_LW, linestyle=ls, zorder=3 if cond == "MY-" else 2)
    ax.set(xlim=(1e-3, 50), ylim=(-0.005, 0.25), xlabel="Time after release (ms)", ylabel="Receptor occupancy (fraction)")
    style(ax, "Postsynaptic receptors (20 nm gap)")
    legend(ax, key_handles([("-", "AMPA"), (":", "NMDA")]), loc="upper left")
    save(fig, "SuppFig9b_receptor_occupancy")


def ratio_panel(summary, sens):
    left, legend_band = 1.43, 0.47
    bars = 1.85 if CANVAS[0] < 3 else CANVAS[0] - left - MARGINS["right"] - 0.03
    width, height = left + bars + MARGINS["right"], CANVAS[1] + legend_band
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([left / width, (MARGINS["bottom"] + legend_band) / height, bars / width, AX_H / height])
    y = np.arange(len(eg.KEYS))
    for off, name, color in ((-0.18, "packed_20nm", MY_COLOR["MY+"]), (0.18, "packed_20nm_invivo_lambda", LAMBDA_COLOR)):
        ax.barh(y + off, [summary["results"][name]["ratio"][k] for k, _ in eg.KEYS], height=0.34, color=color, zorder=2)
    lo = [min(r[k] for r in sens) for k, _ in eg.KEYS]
    hi = [max(r[k] for r in sens) for k, _ in eg.KEYS]
    ax.hlines(y - 0.18, lo, hi, color="black", lw=1.0, zorder=3)
    ax.axvline(eg.MAPPING_WEIGHT_FLOOR_EXC, color=MY_COLOR["MY-"], ls=(0, (4, 2.5)), lw=1.0, zorder=4)
    ax.axvline(eg.MAPPING_WEIGHT_FLOOR_INH, color=MY_COLOR["MY-"], ls=":", lw=1.2, zorder=4)
    ax.axvline(1.0, color="0.6", lw=0.8, zorder=1)
    ax.set_yticks(y, RATIO_LABELS)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.1), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], xlabel="MY\u2212 / MY+ ratio")
    style(ax, "Explicit model vs weight rule")
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", which="both", length=0)
    handles = [Patch(color=MY_COLOR["MY+"], label="Packed, 20 nm gap"), Patch(color=LAMBDA_COLOR, label="MY+ \u03bb set to 1.6"),
               Line2D([0], [0], color="black", lw=1.0, label="Sensitivity range"),
               Line2D([0], [0], color=MY_COLOR["MY-"], lw=1.0, ls=(0, (4, 2.5)),
                      label=f"Weight at 2 wraps, exc. ({eg.MAPPING_WEIGHT_FLOOR_EXC:.3f})"),
               Line2D([0], [0], color=MY_COLOR["MY-"], lw=1.2, ls=":", label=f"Weight at 2 wraps, inh. ({eg.MAPPING_WEIGHT_FLOOR_INH:.3f})")]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, handlelength=1.8,
                     handletextpad=0.4, columnspacing=0.8, labelspacing=0.3, borderaxespad=0.15)
    for t in leg.get_texts():
        t.set_fontweight("bold")
    save(fig, "SuppFig9d_ratio_vs_weight_rule")


def main():
    summary, traces, sens = load()
    concentration_panel(traces, "c_psd", "Glutamate at PSD (mM)", "Cleft concentration over the PSD", "SuppFig9a_cleft_concentration",
                        (1e-4, 50), (1e-6, 10), 1.0, "lower left")
    receptor_panel(traces)
    concentration_panel(traces, "c_shell", "Glutamate 0.4\u20130.6 \u03bcm away (\u03bcM)", "Extrasynaptic concentration",
                        "SuppFig9c_extrasynaptic_concentration", (1e-3, 50), (1e-3, 1e3), 1e3, "upper left")
    ratio_panel(summary, sens)
    for name in GEOMETRY:
        print(name, {k: round(v, 3) for k, v in summary["results"][name]["ratio"].items()})


if __name__ == "__main__":
    main()
