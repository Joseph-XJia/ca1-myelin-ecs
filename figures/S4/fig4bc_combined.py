# -*- coding: utf-8 -*-
"""Fig 4(b) and (c) laid out together: the X, Y and Z spatial LFP heat maps stacked on the left with the phase
strip under Z, the four waveform examples as a compact 2 x 2 on the right (left column P-P over I-I, right column P-I over I-P).  The top of
the X heat map lines up with the top of the upper waveform axes, the bottom of the phase strip with the bottom of the lower waveform axes.
All positions are in inches.  Saved as the whole block and as its two halves cut from the same canvas: the halves have the same height, so
placed top-aligned side by side they line up exactly.  Data, colours and styles as in figure4_panel_b_lfp_heatmap.py (heat maps from the
recorded segment currents) and figure4_build.plot_panel_f (mean +- s.d. over the 8 repeats; IPSP display smoothing after the update step).
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tiff_export_patch  # noqa: F401,E402
import _fixed_height_patch  # noqa: F401
import figure4_build as F  # noqa: E402
import figure4_panel_b_lfp_heatmap as HB  # noqa: E402

# Arial for math; upright by default, coordinates set with \mathit (bold italic)
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial:bold", "mathtext.it": "Arial:bold:italic",
                     "mathtext.bf": "Arial:bold", "mathtext.default": "rm"})

# layout (inches).  The spaces holding text are fixed because the fonts stay at 7 pt; the axes and the white gaps scale, so that the
# block keeps the aspect ratio of the first version (heat maps 3.00 in wide, 7.14 x 2.801 in) at the heat-map width of the original
# single panel (2.52 in, figure4_panel_b_lfp_heatmap.py; also its width in the submitted figure).  same proportions, smaller.
TOP_M, BOT_M, STRIP_H = 0.22, 0.37, 0.16       # title above X; time axis under the strip; strip holding the 7 pt phase names
# CB_TEXT 0.425 -> 0.50: with 7 pt colour-bar ticks the colour-bar title crossed the cut into the waveform half
HM_X0, CB_TEXT, WV_TEXT = 0.55, 0.50, 0.44     # Y labels left of the heat maps; colour-bar ticks and title; 'Voltage (mV)' and its ticks
WV_COLGAP, WV_ROWGAP = 0.34, 0.33              # tick labels of the right column; x ticks of the upper row and titles of the lower row
RIGHT_M = 0.20                                 # last tick label ('100') and the x label of the right column
CUT_M = 0.06                                   # white margin right of the colour-bar title, where the block is cut into its halves
HM_W0, HM_H0, HM_GAP0, STRIP_GAP0 = 3.00, 0.567, 0.15, 0.05
CB_GAP0, CB_W0, MID_GAP0, WV_W0 = 0.06, 0.055, 0.27, 0.90
TEXT_W, TEXT_H = HM_X0 + CB_TEXT + WV_TEXT + WV_COLGAP + RIGHT_M, TOP_M + STRIP_H + BOT_M
SCALED_W0 = HM_W0 + CB_GAP0 + CB_W0 + MID_GAP0 + 2 * WV_W0
SCALED_H0 = 3 * HM_H0 + 2 * HM_GAP0 + STRIP_GAP0
HM_W = 2.52
FX = HM_W / HM_W0
W = TEXT_W + FX * SCALED_W0
H = W * (TEXT_H + SCALED_H0) / (TEXT_W + SCALED_W0)
FY = (H - TEXT_H) / SCALED_H0
HM_H, HM_GAP, STRIP_GAP = FY * HM_H0, FY * HM_GAP0, FY * STRIP_GAP0
CB_GAP, CB_W, WV_W = FX * CB_GAP0, FX * CB_W0, FX * WV_W0
CUT_X = HM_X0 + HM_W + CB_GAP + CB_W + CB_TEXT + CUT_M
WV_X0 = CUT_X - CUT_M + FX * MID_GAP0 + WV_TEXT
WAVE_GRID = [["P-P", "P-I"], ["I-I", "I-P"]]


def axes_in(fig, x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def draw_heatmaps(fig):
    y_top = H - TOP_M
    # coordinates italic, the unit prefix upright (was "X ($\mu$m)": upright X, italic mu)
    rows = [("x", "$\\mathit{x}$ (\u03bcm)"), ("y", "$\\mathit{y}$ (\u03bcm)"), ("z", "$\\mathit{z}$ (\u03bcm)")]
    axes = []
    for i, (direction, ylabel) in enumerate(rows):
        y0 = y_top - (i + 1) * HM_H - i * HM_GAP
        ax = axes_in(fig, HM_X0, y0, HM_W, HM_H)
        cax = axes_in(fig, HM_X0 + HM_W + CB_GAP, y0, CB_W, HM_H)
        d = np.load(os.path.join(HB.FIXED_PLOTDATA_DIR, f"{HB.FIXED_PLOTDATA_STEM}_{direction}_thin_plotdata.npz"), allow_pickle=True)
        T, P = np.meshgrid(d["t"], d["positions"])
        im = ax.pcolormesh(T, P, d["lfp_data"], shading="auto", cmap="plasma", vmin=float(d["vmin"]), vmax=float(d["vmax"]), rasterized=True)
        for xb in HB.PHASE_BOUNDARIES_MS:
            ax.axvline(xb, color="white", linestyle="--", linewidth=0.9, alpha=0.95, zorder=5)
        ax.set_xlim(0, 2500)
        ax.set_ylabel(ylabel, fontsize=7, fontweight="bold")
        ax.tick_params(labelbottom=False, bottom=False, labelsize=7, width=1.0)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("LFP (\u03bcV)", fontsize=7, fontweight="bold")
        cb.ax.tick_params(labelsize=7, width=1.0)
        for t in cb.ax.get_yticklabels():
            t.set_fontweight("bold")
        axes.append(ax)
    axes[0].set_title("Continuous PSP-evoked Extracellular LFP (P-P, repeat 1)", fontsize=7, fontweight="bold", pad=4)
    z_bottom = y_top - 3 * HM_H - 2 * HM_GAP
    strip = axes_in(fig, HM_X0, z_bottom - STRIP_GAP - STRIP_H, HM_W, STRIP_H)
    edges = [0] + list(HB.PHASE_BOUNDARIES_MS) + [2500]
    strip.set_ylim(0, 1)
    for i, ph in enumerate(F.PHASES):
        strip.axvspan(edges[i], edges[i + 1], color=F.PHASE_COLORS[ph], alpha=0.85, linewidth=0)
        strip.text((edges[i] + edges[i + 1]) / 2, 0.5, F.PHASE_LABELS[i], ha="center", va="center", fontsize=7, fontweight="bold")
    for xb in HB.PHASE_BOUNDARIES_MS:
        strip.axvline(xb, color="white", linestyle="--", linewidth=0.9, zorder=5)
    strip.set_xlim(0, 2500)
    strip.set_yticks([])
    strip.set_xlabel("Time (ms)", fontsize=7, fontweight="bold")
    strip.tick_params(labelsize=7, width=1.0)
    for spine in strip.spines.values():
        spine.set_linewidth(1.0)
    return y_top, z_bottom - STRIP_GAP - STRIP_H


def draw_waveforms(fig, y_top, y_bottom):
    t_common = np.linspace(-20.0, 105.0, 2501)
    conn = {short: (folder, psp) for folder, short, psp, color, marker in F.CONN_TYPES}
    a_h = (y_top - y_bottom - WV_ROWGAP) / 2.0
    for r, row in enumerate(WAVE_GRID):
        for c, short in enumerate(row):
            folder, psp = conn[short]
            x0 = WV_X0 + c * (WV_W + WV_COLGAP)
            y0 = y_top - a_h if r == 0 else y_bottom
            ax = axes_in(fig, x0, y0, WV_W, a_h)
            per_repeat = [p for p in (F._load_repeat_waveform(folder, k) for k in range(1, F.N_REPEATS + 1)) if p is not None]
            for label in ("Initial", "Degradation", "Minimum", "Recovery", "Final"):
                stack = [np.interp(t_common, *pr[label]) for pr in per_repeat if label in pr]
                if not stack:
                    continue
                stack = np.vstack(stack)
                mean_v = stack.mean(axis=0)
                std_v = stack.std(axis=0, ddof=1) if stack.shape[0] > 1 else np.zeros_like(mean_v)
                if psp == "IPSP":
                    mean_v = F._smooth_ipsp_from_jump(t_common, mean_v, window_ms=24.0, polyorder=2, passes=4)
                    std_v = F._smooth_ipsp_from_jump(t_common, std_v, window_ms=24.0, polyorder=2, passes=4)
                col = F.PHASE_WAVE_COLORS.get(label, "gray")
                initial = label == "Initial"
                ax.plot(t_common, mean_v, color=col, lw=F.LW_SPINE, ls="--" if initial else "-", zorder=3.5 if initial else 3)
                ax.fill_between(t_common, mean_v - std_v, mean_v + std_v, color=col, alpha=0.20, linewidth=0, zorder=2)
            ax.axvline(0, color="gray", lw=0.6, ls="--", zorder=1)
            ax.set_xlim(-5, 60) if psp == "EPSP" else ax.set_xlim(-5, 100)
            ax.set_title(f"{short} ({psp})", fontsize=7, fontweight="bold", pad=3)
            if c == 0:
                ax.set_ylabel("Voltage (mV)", fontsize=7, fontweight="bold")
            if r == 1:
                ax.set_xlabel("Time from Stim (ms)", fontsize=7, fontweight="bold")
            F.style_axes(ax, box_aspect=False)


def main():
    fig = plt.figure(figsize=(W, H))
    y_top, y_bottom = draw_heatmaps(fig)
    draw_waveforms(fig, y_top, y_bottom)
    out = F.OUT_DIR
    parts = {"Figure4bc_combined": (0.0, W), "Figure4b_heatmaps_stack": (0.0, CUT_X), "Figure4c_waveforms_2x2": (CUT_X, W)}
    for stem, (x0, x1) in parts.items():
        box = Bbox.from_extents(x0, 0.0, x1, H)
        fig.savefig(os.path.join(out, stem + ".png"), dpi=400, bbox_inches=box, facecolor="white")
        fig.savefig(os.path.join(out, stem + ".svg"), bbox_inches=box, facecolor="white")
    plt.close(fig)
    wv_h = (3 * HM_H + 2 * HM_GAP + STRIP_GAP + STRIP_H - WV_ROWGAP) / 2
    print(f"saved {list(parts)} ({W:.3f} x {H:.3f} in, aspect {W / H:.4f}; halves cut at {CUT_X:.3f} in; heat maps {HM_W:.2f} x "
          f"{HM_H:.3f} in, waveform axes {WV_W:.3f} x {wv_h:.3f} in)")


if __name__ == "__main__":
    main()
