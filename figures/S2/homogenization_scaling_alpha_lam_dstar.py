#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import _tiff_export_patch  # noqa: F401
import _fixed_height_patch  # noqa: F401
mpl.rcParams["mathtext.fontset"] = "custom"  # module level
mpl.rcParams["mathtext.rm"] = "Arial:bold"
mpl.rcParams["mathtext.it"] = "Arial:bold:italic"
mpl.rcParams["mathtext.bf"] = "Arial:bold"
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

_SCRIPT_DIR = Path(__file__).resolve().parent
SECTION_2 = _SCRIPT_DIR.parent
OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", str(_SCRIPT_DIR)))
DEFAULT_CSV = SECTION_2 / "Homogenization_Results" / "homogenization_results.csv"

LAYER_SHORT = {
    "stratum_oriens": "SO",
    "pyramidal_layer": "SP",
    "stratum_radiatum": "SR",
    "stratum_lacunosum": "SLM",
}
LAYER_ORDER = ["SO", "SP", "SR", "SLM"]
LAYER_COLOR = {
    "SO": "#AC507E",
    "SP": "#FF8080",
    "SR": "#9BA9C6",
    "SLM": "#F0D8BF",
}
EDGE_COLOR = "#333333"
# revision: scaled by FIG_SCALE; the margins hold text at a fixed point size, so
# they are given in inches (the values of the 2.75 in canvas) and the axes take up the difference
FIG_SCALE = float(os.environ.get("FIG_SCALE", "1"))
# revision: FIG_WIDTH_IN widens the canvas only; height unchanged
FIG_SIZE_IN = (float(os.environ.get("FIG_WIDTH_IN", 2.75 * FIG_SCALE)), 2.75 * FIG_SCALE)
MARGINS_IN = {"left": 0.495, "right": 0.055, "bottom": 0.385, "top": 0.33}
POINT_SIZE = 22
AXIS_LW = 0.8
FONT_PT = 7
N_FIT = 100


def load_long_table(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    rows = []
    for _, row in df.iterrows():
        ls = LAYER_SHORT[row["sublayer"]]
        rep = int(row["repeat"])
        for cond, tag in (("MY+", "myelin"), ("MY-", "bare")):
            rows.append(
                {
                    "layer_short": ls,
                    "sublayer": row["sublayer"],
                    "repeat": rep,
                    "condition": cond,
                    "alpha": float(row[f"alpha_{tag}"]),
                    "lam": float(row[f"lam_{tag}"]),
                    "DstarRatio": float(row[f"DstarRatio_{tag}"]),
                }
            )
    out = pd.DataFrame(rows)
    out["layer_short"] = pd.Categorical(out["layer_short"], categories=LAYER_ORDER, ordered=True)
    return out.sort_values(["layer_short", "repeat", "condition"])


def powerlaw_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[mask], y[mask]
    b, ln_a = np.polyfit(np.log(x), np.log(y), 1)
    return float(b), float(np.exp(ln_a))


def plot_panel(
    data: pd.DataFrame,
    y_col: str,
    y_label: str,
    title: str,
    fit_label_fmt: Callable[[float], str],
    out_stem: str,
    *,
    legend_loc: str,
    legend_bbox: tuple[float, float],
    fit_xy: tuple[float, float],
    fit_ha: str,
    fit_va: str,
) -> None:
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["Arial"]
    mpl.rcParams["font.size"] = FONT_PT
    mpl.rcParams["axes.linewidth"] = AXIS_LW
    mpl.rcParams["svg.fonttype"] = "none"

    fig, ax = plt.subplots(figsize=FIG_SIZE_IN)

    for ls in LAYER_ORDER:
        c = LAYER_COLOR[ls]
        for cond, marker in (("MY+", "o"), ("MY-", "^")):
            sub = data[(data["layer_short"] == ls) & (data["condition"] == cond)]
            if sub.empty:
                continue
            ax.scatter(
                sub["alpha"],
                sub[y_col],
                s=POINT_SIZE,
                c=c,
                marker=marker,
                edgecolors=EDGE_COLOR,
                linewidths=0.35,
                alpha=0.92,
                zorder=3,
            )

    a_all = data["alpha"].to_numpy(dtype=float)
    y_all = data[y_col].to_numpy(dtype=float)
    if os.environ.get("FIG_FIT_BY_STATE") == "1":
        # revision (dense geometry): one power law per myelination state; the MY- geometries lie on a higher curve, so a
        # single pooled fit misrepresents both (the pooled fit is given in the caption)
        labels = []
        for cond, color in (("MY+", "0.45"), ("MY-", "#d62728")):
            sub = data[data["condition"] == cond]
            xa, ya = sub["alpha"].to_numpy(dtype=float), sub[y_col].to_numpy(dtype=float)
            b, a_coef = powerlaw_fit(xa, ya)
            xs = np.linspace(float(np.min(xa)), float(np.max(xa)), N_FIT)
            ax.plot(xs, a_coef * xs**b, "--", color=color, lw=1.4, dashes=(4, 3), zorder=2)
            labels.append(f"{cond.replace('-', '−')}: " + fit_label_fmt(b))
        fit_text = "\n".join(labels)
    else:
        b, a_coef = powerlaw_fit(a_all, y_all)
        xs = np.linspace(float(np.min(a_all)), float(np.max(a_all)), N_FIT)
        ax.plot(
            xs,
            a_coef * xs**b,
            "k--",
            lw=1.2,
            dashes=(4, 3),
            zorder=2,
        )
        fit_text = fit_label_fmt(b)
    ax.text(
        fit_xy[0],
        fit_xy[1],
        fit_text,
        transform=ax.transAxes,
        ha=fit_ha,
        va=fit_va,
        fontsize=FONT_PT,
        fontfamily="Arial",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85),
        zorder=5,
    )

    ax.set_xlabel(r"ECS volume fraction $\alpha$", fontsize=FONT_PT, fontweight="bold", fontfamily="Arial")
    ax.set_ylabel(y_label, fontsize=FONT_PT, fontweight="bold", fontfamily="Arial")
    ax.set_title(title, fontsize=FONT_PT, fontweight="bold", fontfamily="Arial", pad=4)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(AXIS_LW)
        sp.set_color("black")
    ax.tick_params(
        axis="both",
        labelsize=FONT_PT,
        width=AXIS_LW,
        length=3,
        colors="black",
    )
    for lb in ax.get_xticklabels() + ax.get_yticklabels():
        lb.set_fontfamily("Arial")
        lb.set_fontweight("bold")

    fig.patch.set_facecolor("white")
    # revision: left margin 0.495 in (was 0.16 x 2.75 in): the y title of (e) in math (italic D, superscript *, subscript free)
    # reached the canvas edge
    w_in, h_in = FIG_SIZE_IN
    fig.subplots_adjust(left=MARGINS_IN["left"] / w_in, right=1.0 - MARGINS_IN["right"] / w_in,
                        bottom=MARGINS_IN["bottom"] / h_in, top=1.0 - MARGINS_IN["top"] / h_in)

    legend_handles = []
    for ls in LAYER_ORDER:
        c = LAYER_COLOR[ls]
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor=c,
                markeredgecolor=EDGE_COLOR,
                markeredgewidth=0.35,
                markersize=4,
                label=f"MY+ {ls}",
            )
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="^",
                linestyle="None",
                markerfacecolor=c,
                markeredgecolor=EDGE_COLOR,
                markeredgewidth=0.35,
                markersize=4,
                label=f"MY− {ls}",
            )
        )
    leg = ax.legend(
        handles=legend_handles,
        loc=legend_loc,
        bbox_to_anchor=legend_bbox,
        bbox_transform=ax.transAxes,
        borderaxespad=0.35,
        frameon=False,
        fontsize=FONT_PT,
        ncol=2,
        handletextpad=0.25,
        columnspacing=0.6,
        prop={"family": "Arial", "size": FONT_PT, "weight": "bold"},
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")
        t.set_fontfamily("Arial")
        t.set_fontsize(FONT_PT)
    leg.set_zorder(10)
    leg.set_in_layout(False)

    png = OUT_DIR / f"{out_stem}.png"
    svg = OUT_DIR / f"{out_stem}.svg"
    fig.savefig(png, dpi=600, facecolor="white", edgecolor="none")
    fig.savefig(svg, facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  b={b:.4f}, A={a_coef:.4g}")
    print(f"  saved {png.name}, {svg.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()
    csv_path = args.csv.expanduser().resolve() if args.csv else DEFAULT_CSV.resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    data = load_long_table(csv_path)
    print(f"数据来源: {csv_path}  (n={len(data)} points)")

    plot_panel(
        data,
        y_col="lam",
        y_label=r"Tortuosity $\lambda$",
        title=r"$\lambda$ vs $\alpha$",
        fit_label_fmt=lambda b: rf"$\lambda \propto \alpha^{{{b:.2f}}}$",
        out_stem="Homogenization_Lam_vs_Alpha_Scaling",
        legend_loc="lower left",
        legend_bbox=(0.0, 0.0),
        fit_xy=(0.97, 0.97),
        fit_ha="right",
        fit_va="top",
    )
    plot_panel(
        data,
        y_col="DstarRatio",
        y_label=r"$D$*/$D_{\mathrm{free}}$",
        title=r"$D$*/$D_{\mathrm{free}}$ vs $\alpha$",
        fit_label_fmt=lambda b: rf"$D$*/$D_{{\mathrm{{free}}}} \propto \alpha^{{{b:.2f}}}$",
        out_stem="Homogenization_DstarRatio_vs_Alpha_Scaling",
        legend_loc="upper left",
        legend_bbox=(0.0, 1.0),
        fit_xy=(0.97, 0.03),
        fit_ha="right",
        fit_va="bottom",
    )


if __name__ == "__main__":
    main()
