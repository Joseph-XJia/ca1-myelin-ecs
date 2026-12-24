#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import _tiff_export_patch  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib import patches
from matplotlib.lines import Line2D
from scipy import stats

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
SECTION_1 = _SCRIPT_DIR.parent
OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", _SCRIPT_DIR))

PANELS = ("SO", "SP", "SR", "SLM")
DEFAULT_NUM_SIMS = 8
DEFAULT_EXCEL_CANDIDATES = (
    SECTION_1 / "Section1_New_Results_fixed.xlsx",
    SECTION_1 / "Section1_New_Results_latest.xlsx",
)

Y_LABEL = "Mean Velocity (a.u.)"
FIG_SIZE_IN = (1.2, 2.5)

OUTPUT_PNG = "Velocity_Comparison_All_Layers_SinglePanel_thin.png"
OUTPUT_SVG = "Velocity_Comparison_All_Layers_SinglePanel_thin.svg"


def resolve_excel_path(explicit: Path | None) -> Path:
    if explicit is not None:
        p = explicit.expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Excel 不存在: {p}")
        return p
    for cand in DEFAULT_EXCEL_CANDIDATES:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "未找到 Section1_New 结果表，请先运行 export_section1_new_to_excel.py "
        f"或指定 --excel（尝试过: {', '.join(str(c) for c in DEFAULT_EXCEL_CANDIDATES)}）"
    )


def load_layer_data_from_excel(
    excel_path: Path,
    num_sims: int = DEFAULT_NUM_SIMS,
    sheet: str = "All_New",
) -> dict[str, pd.DataFrame]:
    df = pd.read_excel(excel_path, sheet_name=sheet)
    required = {"sim_index", "layer_short", "mean_vel_myelin_um_s", "mean_vel_bare_um_s"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{excel_path.name} 缺少列: {sorted(missing)}")

    out: dict[str, pd.DataFrame] = {}
    for layer in PANELS:
        sub = df[df["layer_short"] == layer].copy()
        sub = sub.sort_values("sim_index")
        sub = sub[sub["sim_index"].between(1, num_sims)]
        if len(sub) != num_sims:
            have = sorted(int(x) for x in sub["sim_index"].tolist())
            raise ValueError(
                f"{layer}: 需要 sim 1..{num_sims} 共 {num_sims} 行，实际 {len(sub)} 行 (sim_index={have})"
            )
        before = sub["mean_vel_myelin_um_s"].to_numpy(dtype=float)
        after = sub["mean_vel_bare_um_s"].to_numpy(dtype=float)
        if not np.all(np.isfinite(before)) or not np.all(np.isfinite(after)):
            bad = sub.loc[
                ~np.isfinite(before) | ~np.isfinite(after),
                ["sim_index", "mean_vel_myelin_um_s", "mean_vel_bare_um_s"],
            ]
            raise ValueError(f"{layer} 存在非有限速度值:\n{bad}")
        out[layer] = pd.DataFrame(
            {
                "Sample": sub["sim_index"].to_numpy(dtype=int),
                "Before": before,
                "After": after,
            }
        )
    return out

LABEL_MY_PLUS = "Myelination (MY+)"
LABEL_MY_MINUS = "Demyelination (MY\u2212)"
LEGEND_LBL_PLUS = "MY+"
LEGEND_LBL_MINUS = "MY\u2212"


def r_pretty(x: np.ndarray, n: int = 5) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = float(np.min(x)), float(np.max(x))
    if not np.isfinite(lo) or not np.isfinite(hi):
        return np.array([0.0])
    if hi <= lo:
        return np.array([lo])
    n = max(int(n), 1)
    cell = (hi - lo) / n
    if cell <= 0:
        return np.array([lo, hi])
    base = 10 ** np.floor(np.log10(cell))
    nd = cell / base
    if nd < 1.5:
        u = 1 * base
    elif nd < 3:
        u = 2 * base
    elif nd < 7:
        u = 5 * base
    else:
        u = 10 * base
    i = int(np.floor(lo / u))
    j = int(np.ceil(hi / u))
    return np.arange(i, j + 1, dtype=float) * u


def run_paired_tests(before: np.ndarray, after: np.ndarray) -> dict:
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    diff = after - before
    sw = stats.shapiro(diff)
    shapiro_p = float(sw.pvalue)

    if shapiro_p >= 0.05:
        test = stats.ttest_rel(after, before)
        method = "paired t-test"
        stat_name = "t"
        stat = float(test.statistic)
        p = float(test.pvalue)
    else:
        # R: wilcox.test(after, before, paired = TRUE, exact = FALSE)
        test = stats.wilcoxon(
            after,
            before,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
            correction=False,
        )
        method = "Wilcoxon signed-rank"
        stat_name = "V"
        stat = float(test.statistic)
        p = float(test.pvalue)

    return {
        "method": method,
        "shapiro_p": shapiro_p,
        "stat_name": stat_name,
        "stat": stat,
        "p": p,
        "mean_before": float(np.mean(before)),
        "sd_before": float(np.std(before, ddof=1)),
        "mean_after": float(np.mean(after)),
        "sd_after": float(np.std(after, ddof=1)),
    }


def format_pval(p: float, digits: int = 4) -> str:
    if p < 10 ** (-digits):
        return f"< {10 ** (-digits):.{digits}g}"
    return f"{p:.{digits}g}"


def draw_half_boxplot(
    ax,
    values: np.ndarray,
    x_center: float,
    side: str,
    width: float,
    facecolor: str,
    edgecolor: str,
    linewidth: float = 0.3,
    zbase: int = 2,
) -> None:
    v = np.asarray(values, dtype=float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    st = mpl.cbook.boxplot_stats(v, whis=1.5)[0]
    whisker_low = float(st["whislo"])
    whisker_high = float(st["whishi"])

    half_w = width / 2.0
    if side == "l":
        x_box_lo, x_box_hi = x_center - half_w, x_center
    else:
        x_box_lo, x_box_hi = x_center, x_center + half_w

    ax.plot(
        [x_center, x_center],
        [whisker_low, q1],
        color=edgecolor,
        linewidth=linewidth,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zbase,
    )
    ax.plot(
        [x_center, x_center],
        [q3, whisker_high],
        color=edgecolor,
        linewidth=linewidth,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zbase,
    )
    rect = patches.Rectangle(
        (x_box_lo, q1),
        x_box_hi - x_box_lo,
        q3 - q1,
        linewidth=linewidth,
        edgecolor=edgecolor,
        facecolor=facecolor,
        alpha=1.0,
        zorder=zbase,
    )
    ax.add_patch(rect)
    ax.plot(
        [x_box_lo, x_box_hi],
        [med, med],
        color=edgecolor,
        linewidth=linewidth,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zbase,
    )


def beeswarm_x(
    y: np.ndarray,
    x_center: float,
    y_span: float,
    spread: float = 0.028,
) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0:
        return np.array([])
    order = np.argsort(y)
    x_out = np.zeros(n)
    scale = spread / max(float(y_span), 1e-12)
    min_r = spread * 0.88

    def too_close(xa: float, ya: float, placed: list[tuple[float, float]]) -> bool:
        for xb, yb in placed:
            if (xa - xb) ** 2 + ((ya - yb) * scale) ** 2 < min_r**2:
                return True
        return False

    placed: list[tuple[float, float]] = []
    deltas = [0.0]
    for k in range(1, 22):
        d = k * spread * 0.18
        deltas.extend((-d, d))

    for idx in order:
        yi = float(y[idx])
        xb = x_center
        for delta in deltas:
            cand = x_center + delta
            if not too_close(cand, yi, placed):
                xb = cand
                break
        x_out[idx] = xb
        placed.append((xb, yi))
    return x_out


def plot_raw_beeswarm_points(
    ax,
    y: np.ndarray,
    x: np.ndarray,
    color: str,
    *,
    s: float = 10.0,
    alpha: float = 0.8,
    zorder: int = 12,
    marker: str = "o",
) -> None:
    ax.scatter(
        x,
        y,
        c=color,
        s=s,
        alpha=alpha,
        edgecolors="#333333",
        linewidths=0.35,
        zorder=zorder,
        marker=marker,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="四层速度配对图（默认 Excel sim 1–8）")
    parser.add_argument(
        "--excel",
        type=Path,
        default=None,
        help="Section1_New 导出 xlsx（默认 Section1_New_Results_fixed/latest）",
    )
    parser.add_argument(
        "--num-sims",
        type=int,
        default=DEFAULT_NUM_SIMS,
        help=f"每层使用的重复次数 sim 1..N（默认 {DEFAULT_NUM_SIMS}）",
    )
    parser.add_argument("--sheet", type=str, default="All_New", help="工作表名")
    args = parser.parse_args()

    excel_path = resolve_excel_path(args.excel)
    layer_data = load_layer_data_from_excel(excel_path, num_sims=args.num_sims, sheet=args.sheet)

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print(f"数据来源: {excel_path}")
    print(
        f"每层 n={args.num_sims} "
        "(MY+ = mean_vel_myelin_um_s, MY- = mean_vel_bare_um_s)\n"
    )

    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    mpl.rcParams["font.size"] = 8
    AXIS_LW = 0.8
    mpl.rcParams["axes.linewidth"] = AXIS_LW
    mpl.rcParams["svg.fonttype"] = "none"

    draw_half_violin = False
    global_max = max(
        float(df[["Before", "After"]].values.max()) for df in layer_data.values()
    )
    y_axis_max = global_max * 1.15
    y_breaks = np.unique(np.concatenate([[0.0], r_pretty(np.array([0.0, y_axis_max]), n=5)]))

    half_box_color = "white" if draw_half_violin else "black"
    col_before = "#A0A0A4"
    col_after = "#FF0000"

    SWARM_SPREAD = 0.028
    HALF_BOX_WIDTH = 0.20

    width_ratios = [1.0, 1.0, 1.0, 1.0]
    fig = plt.figure(figsize=FIG_SIZE_IN)
    gs = fig.add_gridspec(1, 4, width_ratios=width_ratios, wspace=0.25)

    panels = list(PANELS)
    show_flags = [
        (True, False),
        (False, False),
        (False, False),
        (False, True),
    ]
    results: dict[str, dict] = {}

    for i, name in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        show_y, show_leg = show_flags[i]
        df = layer_data[name]

        before = df["Before"].to_numpy(dtype=float)
        after = df["After"].to_numpy(dtype=float)
        data_long = pd.DataFrame(
            {
                "Treatment": [LABEL_MY_PLUS] * len(before) + [LABEL_MY_MINUS] * len(after),
                "Value": np.concatenate([before, after]),
            }
        )
        data_long["Treatment"] = pd.Categorical(
            data_long["Treatment"],
            categories=[LABEL_MY_PLUS, LABEL_MY_MINUS],
            ordered=True,
        )
        res = run_paired_tests(before, after)
        results[name] = res

        summary_rows = []
        for trt in [LABEL_MY_PLUS, LABEL_MY_MINUS]:
            sub = data_long[data_long["Treatment"] == trt]["Value"]
            xv = 0.8 if trt == LABEL_MY_PLUS else 1.2
            summary_rows.append(
                {"Treatment": trt, "Mean": float(sub.mean()), "SD": float(sub.std(ddof=1)), "x": xv}
            )
        summary_stats = pd.DataFrame(summary_rows)

        y_max_data = float(max(before.max(), after.max()))
        if res["p"] < 0.001:
            sig_label = "***"
        elif res["p"] < 0.01:
            sig_label = "**"
        elif res["p"] < 0.05:
            sig_label = "*"
        else:
            sig_label = "ns"

        x_before_pts = beeswarm_x(before, 0.8, y_axis_max, spread=SWARM_SPREAD)
        x_after_pts = beeswarm_x(after, 1.2, y_axis_max, spread=SWARM_SPREAD)
        for bi, ai, xbi, xai in zip(before, after, x_before_pts, x_after_pts):
            ax.plot(
                [xbi, xai],
                [bi, ai],
                color="#808080",
                alpha=0.5,
                linewidth=0.5,
                solid_capstyle="round",
                zorder=1,
            )

        my_plus_vals = data_long[data_long["Treatment"] == LABEL_MY_PLUS]["Value"].to_numpy()
        my_minus_vals = data_long[data_long["Treatment"] == LABEL_MY_MINUS]["Value"].to_numpy()
        draw_half_boxplot(
            ax,
            my_plus_vals,
            0.7,
            "l",
            HALF_BOX_WIDTH,
            col_before,
            half_box_color,
            0.3,
            zbase=2,
        )
        draw_half_boxplot(
            ax,
            my_minus_vals,
            1.3,
            "r",
            HALF_BOX_WIDTH,
            col_after,
            half_box_color,
            0.3,
            zbase=2,
        )

        plot_raw_beeswarm_points(
            ax, before, x_before_pts, col_before, s=10, alpha=0.8, zorder=12
        )
        plot_raw_beeswarm_points(
            ax, after, x_after_pts, col_after, s=10, alpha=0.8, zorder=12, marker="^"
        )

        for _, srow in summary_stats.iterrows():
            c = col_before if srow["Treatment"] == LABEL_MY_PLUS else col_after
            mk = "o" if srow["Treatment"] == LABEL_MY_PLUS else "^"
            ax.scatter(
                srow["x"],
                srow["Mean"],
                s=25,
                facecolors="white",
                edgecolors=c,
                linewidths=1.0,
                alpha=0.5,
                zorder=14,
                marker=mk,
            )
            ax.plot(
                [srow["x"], srow["x"]],
                [srow["Mean"] - srow["SD"], srow["Mean"] + srow["SD"]],
                color=c,
                linewidth=0.5,
                solid_capstyle="round",
                zorder=13,
            )

        ax.set_xlim(0.52, 1.5)
        ax.set_xticks([1.0])
        ax.set_xticklabels([name], rotation=45, ha="right")
        ax.set_ylim(0, y_axis_max)
        ax.set_yticks(y_breaks)
        ax.set_yticklabels([f"{t:g}" for t in y_breaks])

        ax.plot(
            [0.8, 1.2],
            [y_max_data * 1.08, y_max_data * 1.08],
            color="black",
            linewidth=0.5,
            solid_capstyle="round",
            zorder=6,
        )
        ax.text(
            1.0,
            y_max_data * 1.10,
            sig_label,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="black",
            zorder=7,
        )

        ax.set_xlabel("")
        if show_y:
            ax.set_ylabel(
                Y_LABEL,
                fontsize=8,
                fontweight="bold",
                fontfamily="Arial",
            )
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(AXIS_LW)
                sp.set_color("black")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(
                axis="y",
                which="major",
                labelsize=8,
                width=AXIS_LW,
                length=3.5,
                colors="black",
            )
            for lb in ax.get_yticklabels():
                lb.set_fontfamily("Arial")
                lb.set_fontweight("bold")
                lb.set_color("black")
            ax.tick_params(axis="x", width=AXIS_LW, length=3.5, colors="black")
        else:
            ax.set_ylabel("")
            ax.spines["left"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["top"].set_visible(False)
            ax.spines["bottom"].set_linewidth(AXIS_LW)
            ax.spines["bottom"].set_color("black")
            ax.tick_params(axis="y", left=False, labelleft=False, length=0)
            ax.tick_params(axis="x", width=AXIS_LW, length=3.5, colors="black")

        for lb in ax.get_xticklabels():
            lb.set_fontfamily("Arial")
            lb.set_fontweight("bold")
            lb.set_fontsize(8)
            lb.set_color("black")

        ax.grid(False)
        ax.set_facecolor("white")

        if show_leg:
            handles = [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    markerfacecolor=col_before,
                    markeredgecolor=col_before,
                    markersize=3,
                    alpha=0.8,
                    label=LEGEND_LBL_PLUS,
                ),
                Line2D(
                    [0],
                    [0],
                    marker="^",
                    linestyle="None",
                    markerfacecolor=col_after,
                    markeredgecolor=col_after,
                    markersize=3,
                    alpha=0.8,
                    label=LEGEND_LBL_MINUS,
                ),
            ]
            leg = ax.legend(
                handles=handles,
                loc="upper right",
                bbox_to_anchor=(1.0, 1.025),
                frameon=False,
                ncol=2,
                fontsize=8,
                handletextpad=0.25,
                handlelength=1.0,
                columnspacing=0.6,
            )
            for t in leg.get_texts():
                t.set_fontfamily("Arial")

    fig.patch.set_facecolor("white")
    plt.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.26)

    png_file = OUT_DIR / OUTPUT_PNG
    svg_file = OUT_DIR / OUTPUT_SVG
    fig.savefig(png_file, dpi=600, facecolor="white", edgecolor="none", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(svg_file, facecolor="white", edgecolor="none", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    print("\n========== Paired tests (MY- vs MY+) ==========\n")
    for nm in panels:
        r = results[nm]
        print(f"--- {nm} ---")
        print(f"  Method      : {r['method']}")
        print(f"  Shapiro p   : {format_pval(r['shapiro_p'], digits=4)}")
        print(f"  {r['stat_name']} statistic: {r['stat']:.3f}")
        print(f"  p-value     : {format_pval(r['p'], digits=4)}")
        print(f"  MY+  Mean\u00b1SD: {r['mean_before']:.4f} \u00b1 {r['sd_before']:.4f}")
        print(f"  MY-  Mean\u00b1SD: {r['mean_after']:.4f} \u00b1 {r['sd_after']:.4f}")
        print()

    print("\n\u2713 \u5df2\u4fdd\u5b58:")
    print(f"   {png_file}")
    print(f"   {svg_file}")


if __name__ == "__main__":
    main()
