# -*- coding: utf-8 -*-
"""Supplementary Fig 7 (a, b): dependence of the converged Section 1 flow on the geometry, redrawn from the revised runs
(TRT, body force, 0.005 um lattice; interior statistics, 0.5 um next to the top and bottom walls excluded).

(a) Mean pore speed against ECS volume fraction, both myelination states (64 points, 32 geometry pairs). Descriptive log-log fits only.
(b) Mean pore speed against the number of profiles in the domain.  SP is drawn but left out of
    the fits: its solid includes a large block of somata, so its number of profiles cannot be compared with the other layers.

Inputs: figures_data/s1_fig1/flow_statistics.csv (server/flow_statistics.py) and s1_cell_counts.csv (server/s1_cell_counts.py; filled
geometries: Section_1/profile_counts_and_spectrum.py, columns n_recon = connected solid profiles before filling, n_fill = discs of the fill,
n_total = connected solid pieces of the filled geometry). n_recon includes separately placed somata and other processes, unlike
the typed-only total_cells in the myelin JSONs. S1_PROFILE_COL overrides the default pre-fill count for sensitivity plots.

    python figures/S1/run_rev_supp7_geometry.py
"""
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial"]
mpl.rcParams["font.size"] = 7
mpl.rcParams["font.weight"] = "bold"
mpl.rcParams["axes.labelweight"] = "bold"
mpl.rcParams["svg.fonttype"] = "none"
# Arial for math too; upright by default, symbols of quantities set with \mathit (bold italic)
mpl.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial:bold", "mathtext.it": "Arial:bold:italic",
                     "mathtext.bf": "Arial:bold", "mathtext.default": "rm"})

REV = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("S1_METRICS_DIR", REV / "figures_data" / "s1_fig1"))
OUT = Path(os.environ.get("FIG_OUT_DIR", REV / "figures_rev" / "SuppFig7"))
# Leave room for the 7 pt fit boxes and legends without covering a cluster.
PANEL_FIGSIZE = tuple(float(v) for v in os.environ.get("S1_SUPP7_FIGSIZE", "3.4,3.1").split(","))
PANEL_B_W = float(os.environ.get("S1_SUPP7B_W", "3.4"))
# S1_SUPP7_YPAD = bottom divisor, top factor of the shared speed axis; S1_SUPP7B_LEGEND_NCOL = columns of (b)'s legend (0: none, the
# symbols being those of (a)); S1_SUPP7B_BOX = x, y, vertical alignment of (b)'s fit box.  The defaults give the 3.4 x 3.1 in panels.
YPAD = tuple(float(v) for v in os.environ.get("S1_SUPP7_YPAD", "3,1.6").split(","))
B_LEGEND_NCOL = int(os.environ.get("S1_SUPP7B_LEGEND_NCOL", "1"))
_box = os.environ.get("S1_SUPP7B_BOX", "0.40,0.97,top").split(",")
B_BOX = (float(_box[0]), float(_box[1]), _box[2])
FS = 7.0
LW_SPINE = 1.0
PROFILE_LABEL = {"n_profiles_bare": "Number of pre-fill solid profiles", "n_recon": "Number of pre-fill solid profiles",
                 "n_total": "Number of profiles\n(coarse + fine processes)", "n_fill": "Number of fine processes"}
PROFILE_TITLE = {"n_profiles_bare": "Coarse profiles and somata", "n_recon": "Coarse profiles and somata", "n_total": "Profile count",
                 "n_fill": "Fine-process count"}
ALPHA_TICKS = (10, 15, 20, 25, 30, 35, 40, 50, 60, 70)
LAYER_STYLE = {"SP": ("Pyramidal", "#1f77b4"), "SO": ("S. oriens", "#2ca02c"), "SR": ("S. radiatum", "#d62728"),
               "SLM": ("S. lac.-mol.", "#9467bd")}
COND_STYLE = {"myelin": ("MY+", "o", True), "bare": ("MY\u2212", "^", False)}


def style(ax):
    for s in ("top", "bottom", "left", "right"):
        ax.spines[s].set_color("black")
        ax.spines[s].set_linewidth(LW_SPINE)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")


def scatter(ax, df, xcol, speed_scale):
    for cond, (clab, marker, filled) in COND_STYLE.items():
        for layer, (llab, color) in LAYER_STYLE.items():
            g = df[df.layer_short == layer]
            x = 100 * g[f"alpha_{cond}"] if xcol == "alpha" else g[xcol]
            ax.scatter(x, g[f"vel_{cond}"] * speed_scale, s=14, marker=marker,
                       facecolor=color if filled else "white", edgecolor=color if not filled else "black", linewidth=0.6, zorder=3)


def legend(ax, loc, anchor=None, ncol=1):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="s", markersize=4, markerfacecolor=c, markeredgecolor="black", markeredgewidth=0.4, label=l)
         for l, c in LAYER_STYLE.values()]
    h += [Line2D([], [], ls="", marker="o", markersize=4, markerfacecolor="0.6", markeredgecolor="black", markeredgewidth=0.4, label="MY+"),
          Line2D([], [], ls="", marker="^", markersize=4, markerfacecolor="white", markeredgecolor="0.3", markeredgewidth=0.8,
                 label="MY\u2212")]
    leg = ax.legend(handles=h, fontsize=FS, frameon=True, edgecolor="black", framealpha=0.9, handlelength=1.0, borderpad=0.3,
                    labelspacing=0.2, loc=loc, ncol=ncol, **({"bbox_to_anchor": anchor} if anchor else {}))
    for t in leg.get_texts():
        t.set_fontweight("bold")


def powerfit(alpha, v):
    b, a = np.polyfit(np.log(alpha), np.log(v), 1)
    r2 = np.corrcoef(np.log(alpha), np.log(v))[0, 1] ** 2
    return a, b, r2


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / name
    for ext, kw in ((".png", dict(dpi=400)), (".svg", {}), (".tiff", dict(dpi=900, pil_kwargs={"compression": "tiff_lzw"}))):
        fig.savefig(str(base) + ext, bbox_inches="tight", pad_inches=0.05, facecolor="white", **kw)
    plt.close(fig)
    print("saved", base.name)


def main():
    m = pd.read_csv(DATA / "s1_fig1_metrics.csv")
    c = pd.read_csv(DATA / "s1_cell_counts.csv")
    col = os.environ.get("S1_PROFILE_COL") or ("n_recon" if "n_recon" in c else "n_profiles_bare")
    keys = ["sim_index", "layer_short", "geometry"]
    df = m.merge(c[keys + [col]], on=keys, validate="one_to_one")
    expected = {(i, layer) for layer in LAYER_STYLE for i in range(1, 9)}
    if len(m) != len(c) or len(df) != len(m) or set(zip(df.sim_index, df.layer_short)) != expected or len(df) != len(expected):
        raise ValueError("Expected the same eight geometry pairs per layer in metrics and counts")
    if not (df.check_ok & df.converged).all():
        raise ValueError("Incomplete or unconverged S1 metrics")
    # flow_statistics stores pore area / whole lattice, including the solid walls.
    # Use the wall-free denominator of Fig 1d and Fig 2a. The common scale factor
    # does not affect any slope, R² or ratio. Read it from the representative mask.
    with np.load(DATA / "rep_fields_1_stratum_oriens.npz") as rep:
        solid = rep["obst_myelin"].astype(bool)
    wall_factor = solid.shape[1] / (~solid.all(axis=0)).sum()
    for cond in COND_STYLE:
        df[f"alpha_{cond}"] = df[f"porosity_{cond}"] * wall_factor
    rows = []
    v_all = np.concatenate([df.vel_myelin, df.vel_bare])
    expo = int(np.floor(np.log10(v_all.min())))
    speed_scale = 10.0 ** -expo
    speed_label = f"Mean pore speed (\u00d710$^{{{expo}}}$ $\\mathit{{u}}_{{\\mathrm{{ref}}}}$)"
    # room below the slowest points for the fit box of (a) and the legend of (b)
    ylim = (v_all.min() * speed_scale / YPAD[0], v_all.max() * speed_scale * YPAD[1])
    print(f"profile count: {col}; speeds x10^{expo} u_ref, {v_all.min() * speed_scale:.3g}-{v_all.max() * speed_scale:.3g}")

    # (a) speed against volume fraction
    fig, ax = plt.subplots(figsize=PANEL_FIGSIZE)
    scatter(ax, df, "alpha", speed_scale)
    alpha_all = np.concatenate([df.alpha_myelin, df.alpha_bare])
    fits = {"pooled": powerfit(alpha_all, v_all), "myelin": powerfit(df.alpha_myelin.values, df.vel_myelin.values),
            "bare": powerfit(df.alpha_bare.values, df.vel_bare.values)}
    for key, (alpha, ls, color, lw) in {"pooled": (alpha_all, "--", "black", 1.0), "myelin": (df.alpha_myelin.values, "-", "0.45", 0.8),
                                        "bare": (df.alpha_bare.values, "-", "0.15", 0.8)}.items():
        a, b, r2 = fits[key]
        xx = np.linspace(alpha.min(), alpha.max(), 50)
        ax.plot(xx * 100, np.exp(a) * xx ** b * speed_scale, ls=ls, color=color, lw=lw, zorder=2)
        rows.append(("a", key, "exponent", b, "R2_log", r2, "n_points", len(alpha)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ticks = [t for t in ALPHA_TICKS if alpha_all.min() * 100 / 1.05 <= t <= alpha_all.max() * 100 * 1.05]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(r"ECS volume fraction $\mathit{\alpha}$ (%)", fontsize=FS, fontweight="bold")
    ax.set_ylabel(speed_label, fontsize=FS, fontweight="bold")
    ax.set_title(f"ECS volume fraction\n({len(v_all)} points, {len(df)} geometry pairs)", fontsize=FS, fontweight="bold")
    p, mp, mm = fits["pooled"], fits["myelin"], fits["bare"]
    symbol, r2 = r"\mathit{\alpha}", r"$\mathit{R}^{2}$"
    txt = (f"Pooled: $\\mathit{{v}} \\propto {symbol}^{{{p[1]:.2f}}}$, {r2} (log) = {p[2]:.2f}\n"
           f"MY+: ${symbol}^{{{mp[1]:.2f}}}$, {r2} = {mp[2]:.2f}\nMY\u2212: ${symbol}^{{{mm[1]:.2f}}}$, {r2} = {mm[2]:.2f}")
    ax.text(0.97, 0.03, txt, transform=ax.transAxes, fontsize=FS, fontweight="bold", ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.5))
    legend(ax, "upper left")
    style(ax)
    fig.tight_layout()
    save(fig, "SuppFig7a_s1_speed_vs_volume_fraction")

    # (b) speed against number of profiles; fits without SP (wider than (a): the legend and the fit box sit between the two clusters)
    fig, ax = plt.subplots(figsize=(PANEL_B_W, PANEL_FIGSIZE[1]))
    scatter(ax, df, col, speed_scale)
    nsp = df.layer_short != "SP"
    notes = []
    for cond, color in (("myelin", "0.45"), ("bare", "0.15")):
        n, v = df[col][nsp].values, df[f"vel_{cond}"][nsp].values
        b, a = np.polyfit(n, np.log(v), 1)
        rho, pv = stats.spearmanr(n, v)
        xx = np.linspace(n.min(), n.max(), 50)
        ax.plot(xx, np.exp(a + b * xx) * speed_scale, ls="--", color=color, lw=0.9, zorder=4)
        rows.append(("b", cond + "_without_SP", "factor_per_100_profiles", float(np.exp(100 * b)), "spearman_rho", rho, "p", pv))
        ptxt = "$\\mathit{p}$ < 0.0001" if pv < 1e-4 else f"$\\mathit{{p}}$ = {pv:.3f}"
        notes.append(f"{COND_STYLE[cond][0]}: $\\mathit{{\\rho}}$ = {rho:.2f}, {ptxt}".replace("= -", "= \u2212"))
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.minorticks_off()
    ax.set_xlabel(PROFILE_LABEL.get(col, col), fontsize=FS, fontweight="bold")
    ax.set_ylabel(speed_label, fontsize=FS, fontweight="bold")
    ax.set_title(PROFILE_TITLE.get(col, col) + "\n(MY+ and MY\u2212)", fontsize=7, fontweight="bold")
    ax.text(B_BOX[0], B_BOX[1], f"SO, SR, SLM ($\\mathit{{n}}$ = {nsp.sum()}):\n" + "\n".join(notes), transform=ax.transAxes,
            fontsize=FS, fontweight="bold", ha="center", va=B_BOX[2],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="black", linewidth=0.5))
    if B_LEGEND_NCOL:
        legend(ax, "lower center", anchor=(0.43, 0.02), ncol=B_LEGEND_NCOL)
    style(ax)
    fig.tight_layout()
    save(fig, "SuppFig7b_s1_speed_vs_cell_profiles")

    with open(OUT / "SuppFig7ab_geometry_values.csv", "w", encoding="utf-8") as fh:
        fh.write(f"sim_index,layer,alpha_MYplus,alpha_MYminus,{col},speed_MYplus_uref,speed_MYminus_uref\n")
        for _, r in df.sort_values(["layer_short", "sim_index"]).iterrows():
            fh.write(f"{r.sim_index},{r.layer_short},{r.alpha_myelin},{r.alpha_bare},{r[col]},"
                     f"{r.vel_myelin},{r.vel_bare}\n")
        fh.write("\npanel,fit,stat1,value1,stat2,value2,stat3,value3\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
