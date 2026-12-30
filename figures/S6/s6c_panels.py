"""Figure 6 and Supplementary Figure 6 panels from the continuous-wrap S6 runs.

python s6c_panels.py DATA_DIR OUT_DIR [--supp | --supp-v2]

--supp: Supplementary Figure 6 only, layout of; --supp-v2: Supplementary Figure 6 only, layout of (installed).

DATA_DIR is the output of s6c_compute.py with stats/ from s6c_stats.py. Style follows the revised
Figure 5 (Arial bold 7 pt, 0.8 pt axes, boxes with repeat points and a white mean diamond, Holm stars).
Each panel is saved as PNG (1000 dpi), SVG and a 900 dpi TIFF; OUT_DIR/Fig6_preview.png is a mock-up.
"""
from __future__ import annotations

import os
import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patches  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _tiff_export_patch  # noqa: E402

_tiff_export_patch._TIFF_DPI = 900
DPI = 1000
FONT_PT = 7
AXIS_LW = 0.8
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT_PT, "font.weight": "bold", "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT,
    "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
    "axes.linewidth": AXIS_LW, "axes.labelweight": "bold", "axes.titleweight": "bold", "svg.fonttype": "none",
})

PHASES = ("initial", "degradation", "minimum", "recovery", "final")
SHORT = {"initial": "Init", "degradation": "Degr", "minimum": "Min", "recovery": "Rec", "final": "Fin"}
# Five-phase palette of Fig 4 (figure4_build.PHASE_COLORS) and of the submitted Fig 6. : was a different set
# (Init #C9500E, Degr #5B7FA6, Min #F4B183, Rec #3C9A8A, Fin #7A2A08), which did not match Fig 4 or Supp Fig 6g.
PCOL = {"initial": "#8FA8C7", "degradation": "#D8B384", "minimum": "#C97B63", "recovery": "#5E9C9C",
        "final": "#8778A3"}
CCOL = {"pyramidal": "#4D4D4D", "interneuron": "#C9500E"}
CLASSES = ("pyramidal", "interneuron")
CNAME = {"pyramidal": "Pyramidal", "interneuron": "Interneuron"}
STARTS = (0.0, 5.0, 10.0, 15.0, 20.0)
XPOS = np.arange(5, dtype=float)
NONLIN = [("sampen", "SampEn"), ("apen", "ApEn"), ("permen", "PermEn"), ("shannon", "Shannon"),
          ("wavelet_ent", "Wavelet ent."), ("hht_ent", "HHT ent."), ("lzc", "LZC"), ("plzc", "PLZC"),
          ("hfd", "Higuchi FD"), ("hurst", "Hurst"), ("rqa_det", "RQA DET"), ("rqa_lam", "RQA LAM")]


# ------------------------------------------------------------------ data
def read_csv(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    return np.nan if v in (None, "", "None", "nan") else float(v)


class Data:
    def __init__(self, root):
        self.root = Path(root)
        self.phase = read_csv(self.root / "phase_metrics.csv")
        self.reps = sorted({int(r["repeat"]) for r in self.phase})
        self.con = {(r["metric"], r["contrast"]): r for r in read_csv(self.root / "stats/phase_contrasts.csv")}
        self.tc500 = read_csv(self.root / "timecourse_500ms.csv")
        self.same = {(r["bins"], r["cell_class"]): r for r in read_csv(self.root / "stats/same_wraps.csv")}
        self.curves = dict(np.load(self.root / "stats/same_wraps_curves.npz"))
        self.man = read_csv(self.root / "stats/manifold_distances.csv")
        self.dec = json.loads((self.root / "stats/decoding.json").read_text())
        self._npz = None

    @property
    def npz(self):
        """Per-repeat arrays, read when first needed (the Supplementary Fig 6 panels use only the tables)."""
        if self._npz is None:
            self._npz = {r: dict(np.load(self.root / f"repeat{r}.npz")) for r in self.reps}
        return self._npz

    def matrix(self, key):
        val = {(int(r["repeat"]), r["phase"]): num(r.get(key)) for r in self.phase}
        return np.array([[val[(r, p)] for p in PHASES] for r in self.reps])

    def holm(self, key, phase):
        r = self.con.get((key, f"{phase}-initial"))
        return num(r.get("p_holm")) if r else np.nan


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


# ------------------------------------------------------------------ drawing helpers
def finish(ax, xlabel=None, ylabel=None, title=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(width=AXIS_LW, length=2.5, pad=1.5)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=1.5)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=1.5)
    if title:
        ax.set_title(title, pad=3)


def trim_sides(fig, pad=0.03):
    """Narrow the figure to its drawn content plus `pad` inches left and right; axes keep their size in inches."""
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    cut_l = bb.x0 - pad
    new_w = np.ceil((bb.x1 - bb.x0 + 2 * pad) * 100) / 100
    for ax in fig.axes:
        p = ax.get_position()
        ax.set_position([(p.x0 * w - cut_l) / new_w, p.y0, p.width * w / new_w, p.height])
    for t in fig.texts:
        t.set_x((t.get_position()[0] * w - cut_l) / new_w)
    fig.set_size_inches(new_w, h)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("white")
    fig.savefig(out / f"{name}.png", dpi=DPI, facecolor="white")
    fig.savefig(out / f"{name}.svg", facecolor="white")
    plt.close(fig)
    print("  ", name)


def phase_bands(ax, labels=True, y=1.0):
    for p, a in zip(PHASES, STARTS):
        ax.axvspan(a, a + 5.0, color=PCOL[p], alpha=0.10, lw=0, zorder=0)
        if labels:
            ax.text(a + 2.5, y, SHORT[p], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=FONT_PT, color=PCOL[p])
    for a in STARTS[1:]:
        ax.axvline(a, color="0.6", lw=0.4, ls=":", zorder=1)


def box(ax, values, x, color, width=0.55, lw=0.5):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not v.size:
        ax.text(x, 0.04, "N/A", transform=ax.get_xaxis_transform(), ha="center", fontsize=FONT_PT - 1, color="0.45")
        return
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    st = mpl.cbook.boxplot_stats(v, whis=1.5)[0]
    ax.plot([x, x], [st["whislo"], q1], color="black", lw=lw, zorder=2)
    ax.plot([x, x], [q3, st["whishi"]], color="black", lw=lw, zorder=2)
    ax.add_patch(patches.Rectangle((x - width / 2, q1), width, q3 - q1, lw=lw, edgecolor="black",
                                   facecolor=color, alpha=0.85, zorder=2))
    ax.plot([x - width / 2, x + width / 2], [med, med], color="black", lw=lw * 1.6, zorder=2.1)
    ax.scatter([x], [v.mean()], s=11, facecolors="white", edgecolors="black", linewidths=0.6, marker="D", zorder=14)


def phase_boxes(ax, mat, key, data, ylabel, title=None, log=False, head=0.20, star_gap=0.06):
    """Boxes per phase, thin lines joining each network, Holm stars against the initial phase."""
    for row in mat:
        ok = np.isfinite(row)
        ax.plot(XPOS[ok], row[ok], color="0.70", lw=0.35, zorder=1)
    for j, p in enumerate(PHASES):
        box(ax, mat[:, j], XPOS[j], PCOL[p])
        v = mat[:, j][np.isfinite(mat[:, j])]
        jitter = np.linspace(-0.12, 0.12, v.size) if v.size > 1 else np.zeros(v.size)
        ax.scatter(XPOS[j] + jitter, v, s=4, color=PCOL[p], edgecolors="#333333", linewidths=0.25, zorder=12)
    finite = mat[np.isfinite(mat)]
    lo, hi = (finite.min(), finite.max()) if finite.size else (0.0, 1.0)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(lo / 1.6, hi * 2.2)
        ytxt = hi * 1.35
    else:
        span = max(hi - min(lo, 0.0), 1e-12)
        ax.set_ylim(0.0 if lo >= 0 else lo - 0.06 * span, hi + head * span)
        ytxt = hi + star_gap * span
    for j, p in enumerate(PHASES[1:], start=1):
        s = stars(data.holm(key, p))
        if s:
            ax.text(XPOS[j], ytxt, s, ha="center", va="bottom", fontsize=FONT_PT - (1 if s == "ns" else 0),
                    color="0.35" if s == "ns" else "black")
    ax.set_xlim(-0.6, 4.6)
    ax.set_xticks(XPOS)
    ax.set_xticklabels([SHORT[p] for p in PHASES], rotation=45, ha="right")
    finish(ax, None, ylabel, title)


def inch_axes(fig, left, bottom, right, top):
    """add_axes with margins in inches (left, bottom, right, top)."""
    w, h = fig.get_figwidth(), fig.get_figheight()
    return fig.add_axes([left / w, bottom / h, (w - left - right) / w, (h - bottom - top) / h])


# ------------------------------------------------------------------ Figure 6 panels
def fig_a_wraps(d, out, size=(6.28, 1.25)):
    fig = plt.figure(figsize=size, dpi=DPI)
    # full text width; margins in inches as on the 3.3 in canvas of
    ax = inch_axes(fig, 0.13 * 3.3, 0.28 * 1.25, 0.02 * 3.3, 0.16 * 1.25) if size[0] > 4 else fig.add_axes([0.13, 0.28, 0.85, 0.56])
    phase_bands(ax)
    t = d.npz[d.reps[0]]["t_upd"] / 1000.0
    for ct in CLASSES:
        m = np.array([d.npz[r][f"wraps_{ct}"].mean(axis=1) for r in d.reps])
        mu, sd = m.mean(0), m.std(0, ddof=1)
        tt, mu, sd = np.append(t, 25.0), np.append(mu, mu[-1]), np.append(sd, sd[-1])
        ax.fill_between(tt, mu - sd, mu + sd, color=CCOL[ct], alpha=0.25, lw=0, step="post", zorder=3)
        ax.step(tt, mu, where="post", color=CCOL[ct], lw=0.9, label=CNAME[ct], zorder=4)
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 17.5)
    ax.set_yticks([2, 4, 8, 12, 16])
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(12.5, 10.5), bbox_transform=ax.transData,
              handlelength=1.0, labelspacing=0.2, borderaxespad=0.0)
    finish(ax, "Time (s)", "Wraps")
    save(fig, out, "Fig6a_wrap_trajectory")


def fig_b_raster(d, out, size=(6.28, 1.55)):
    z = np.load(d.root / "raster_r1.npz", allow_pickle=True)
    fig = plt.figure(figsize=size, dpi=DPI)
    ax = inch_axes(fig, 0.13 * 3.3, 0.24 * 1.55, 0.02 * 3.3, 0.14 * 1.55) if size[0] > 4 else fig.add_axes([0.13, 0.24, 0.85, 0.62])
    phase_bands(ax)
    pyr, inn = list(z["pyramidal"]), list(z["interneuron"])
    for i, st in enumerate(pyr):
        st = np.asarray(st, float) / 1000.0
        ax.scatter(st, np.full(st.size, i), s=0.25, marker="|", color="#5A5A5A", linewidths=0.18, rasterized=True)
    off = len(pyr) + 6
    for i, st in enumerate(inn):
        st = np.asarray(st, float) / 1000.0
        ax.scatter(st, np.full(st.size, off + 2 * i), s=0.35, marker="|", color=CCOL["interneuron"], linewidths=0.25,
                   rasterized=True)
    ax.axhline(len(pyr) + 2.5, color="0.6", lw=0.4)
    ax.set_xlim(0, 25)
    ax.set_ylim(-2, off + 2 * len(inn) + 1)
    ax.set_yticks([0, 100, 200, off + len(inn)])
    ax.set_yticklabels(["0", "100", "200", "Int"])
    finish(ax, "Time (s)", "Pyramidal cell")
    save(fig, out, "Fig6b_raster_repeat1")


def fig_c_timecourse(d, out, size=(6.28, 1.75)):
    fig = plt.figure(figsize=size, dpi=DPI)
    if size[0] > 4:
        w = size[0]
        gs = GridSpec(2, 1, figure=fig, left=0.13 * 3.3 / w, right=1.0 - 0.02 * 3.3 / w, top=0.86, bottom=0.21, hspace=0.18)
    else:
        gs = GridSpec(2, 1, figure=fig, left=0.13, right=0.98, top=0.86, bottom=0.21, hspace=0.18)
    for i, ct in enumerate(CLASSES):
        ax = fig.add_subplot(gs[i])
        phase_bands(ax, labels=(i == 0))
        rows = [x for x in d.tc500]
        t0 = sorted({float(x["t0_ms"]) for x in rows})
        m = np.array([[next(float(x[f"rate_{ct}"]) for x in rows if int(x["repeat"]) == r and float(x["t0_ms"]) == a)
                       for a in t0] for r in d.reps])
        tc = (np.array(t0) + 250.0) / 1000.0
        mu, se = m.mean(0), m.std(0, ddof=1) / np.sqrt(m.shape[0])
        ax.fill_between(tc, mu - se, mu + se, color=CCOL[ct], alpha=0.3, lw=0, zorder=3)
        ax.plot(tc, mu, color=CCOL[ct], lw=0.9, zorder=4)
        ax.set_xlim(0, 25)
        ax.set_ylim(0, None)
        finish(ax, "Time (s)" if i == 1 else None, f"{CNAME[ct][:3]}. (Hz)")
        if i == 0:
            ax.set_xticklabels([])
    save(fig, out, "Fig6c_rate_timecourse_500ms")


def row_grid(fig, n, left, right, gap, top, bottom, rows=1, hspace=None):
    """GridSpec of n equal columns with margins and gaps given in inches."""
    w = fig.get_figwidth()
    aw = (w - left - right - (n - 1) * gap) / n
    return GridSpec(rows, n, figure=fig, left=left / w, right=1.0 - right / w, top=top, bottom=bottom, wspace=gap / aw,
                    **({"hspace": hspace} if hspace is not None else {}))


def fig_d_same_wraps(d, out, width=500, tag="Fig6d_rate_vs_wraps_500ms",
                     pairs=(("pyramidal", "Pyramidal wraps"), ("interneuron", "Interneuron wraps")), size=None, margins=None):
    """size (w, h) and margins (left, right, gap in inches) for the Supplementary Fig 6 layout of; None: the original."""
    fig = plt.figure(figsize=size or (1.55 * len(pairs) + 0.25, 1.75), dpi=DPI)
    if margins:
        gs = row_grid(fig, len(pairs), *margins, top=0.80, bottom=0.23)
    else:
        gs = GridSpec(1, len(pairs), figure=fig, left=0.17 if len(pairs) == 2 else 0.12, right=0.98, top=0.80,
                      bottom=0.23, wspace=0.45)
    for i, (name, xlabel) in enumerate(pairs):
        ax = fig.add_subplot(gs[i])
        g = d.curves[f"{width}_{name}_grid"]
        for p in ("degradation", "recovery"):
            c = d.curves[f"{width}_{name}_{p}"]
            n = np.isfinite(c).sum(0)
            ok = n >= 6
            mu = np.nanmean(np.where(ok, c, np.nan), axis=0)
            se = np.nanstd(c, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
            ax.fill_between(g[ok], (mu - se)[ok], (mu + se)[ok], color=PCOL[p], alpha=0.25, lw=0)
            ax.plot(g[ok], mu[ok], color=PCOL[p], lw=0.9, label=SHORT[p])
        s = d.same[(f"{width} ms", name)]
        dv, pv = float(s["mean_difference_hz"]), float(s["p"])
        ptxt = "p < 0.001" if pv < 0.001 else f"p = {pv:.2f}" if pv >= 0.01 else f"p = {pv:.3f}"
        dtxt = f"{dv:+.2f}".replace("-", "\u2212")
        ax.set_title(f"Rec \u2212 Degr {dtxt} Hz\n{s['n_positive']}/{s['n_negative']}, {ptxt}", fontsize=FONT_PT - 0.5, pad=2)
        ct = "pyramidal" if name == "pyramidal" else "interneuron"
        finish(ax, xlabel, f"{CNAME[ct][:3]}. rate (Hz)")
        ax.set_ylim(0, None)
        if i == 0:
            ax.legend(frameon=False, loc="lower right", handlelength=1.0, labelspacing=0.2, borderaxespad=0.1)
    save(fig, out, tag)


def fig_d_threshold(d, out):
    """Left: single pyramidal axons by their own wrap count; right: population rate by mean wrap count."""
    ax_rate = dict(np.load(d.root / "stats/axon_rate_by_wraps.npz"))
    test = json.loads((d.root / "stats/axon_recovery_minus_degradation.json").read_text())
    fig = plt.figure(figsize=(3.4, 1.8), dpi=DPI)
    # the two plots closer (gap 0.30 in; was wspace 0.38, about 0.47 in)
    gs = row_grid(fig, 2, 0.12 * 3.4, 0.02 * 3.4, 0.30, top=0.78, bottom=0.22)
    ax = fig.add_subplot(gs[0])
    w = np.arange(17)
    ax.axvspan(1.5, 4.5, color="0.90", lw=0, zorder=0)          # 2-4 wraps: 0/8 in the two-cell model
    for k, p in enumerate(("degradation", "recovery")):
        m = ax_rate[p]
        n = np.isfinite(m).sum(0)
        ok = (n >= 6) & (w >= 2)
        mu = np.nanmean(np.where(ok, m, np.nan), axis=0)
        se = np.nanstd(np.where(ok, m, np.nan), axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
        x = w[ok] + (k - 0.5) * 0.18
        ax.errorbar(x, mu[ok], yerr=se[ok], color=PCOL[p], lw=0.8, marker="o", ms=2.2, capsize=1.2, capthick=0.5,
                    elinewidth=0.5, label=SHORT[p], zorder=3)
    ax.set_xlim(1, 16.5)
    ax.set_xticks([2, 4, 8, 12, 16])
    ax.set_ylim(0, None)
    dv = f"{test['mean_difference_hz']:+.2f}".replace("-", "\u2212")
    ax.set_title(f"Single axons\nRec \u2212 Degr {dv} Hz, p = {test['p']:.2f}", fontsize=FONT_PT - 0.5, pad=2)
    ax.legend(frameon=False, loc="lower right", handlelength=1.0, labelspacing=0.2, borderaxespad=0.1)
    finish(ax, "Own wraps", "Distal rate (Hz)")
    ax2 = fig.add_subplot(gs[1])
    g = d.curves["500_pyramidal_grid"]
    for p in ("degradation", "recovery"):
        c = d.curves[f"500_pyramidal_{p}"]
        n = np.isfinite(c).sum(0)
        ok = n >= 6
        mu = np.nanmean(np.where(ok, c, np.nan), axis=0)
        se = np.nanstd(c, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
        ax2.fill_between(g[ok], (mu - se)[ok], (mu + se)[ok], color=PCOL[p], alpha=0.25, lw=0)
        ax2.plot(g[ok], mu[ok], color=PCOL[p], lw=0.9)
    s = d.same[("500 ms", "pyramidal")]
    dv = f"{float(s['mean_difference_hz']):+.2f}".replace("-", "\u2212")
    ax2.set_title(f"Population (500 ms)\nRec \u2212 Degr {dv} Hz, p = {float(s['p']):.2f}", fontsize=FONT_PT - 0.5, pad=2)
    ax2.set_xlim(1, 16.5)
    ax2.set_xticks([2, 4, 8, 12, 16])
    ax2.set_ylim(0, None)
    finish(ax2, "Mean pyramidal wraps", "Pyr. rate (Hz)")
    save(fig, out, "Fig6d_threshold_single_axon_and_population")


def fig_e_rates(d, out):
    # the two plots closer (gap 0.24 in; was wspace 0.42, about 0.37 in)
    # later: wider (2.75 in, was 2.60; d + e then fill 6.28 in with a 0.13 in gap) and 1/5 lower (1.52 in, was 1.90);
    # the top margin (title) and bottom margin (rotated tick labels) keep their size in inches, so the axes take the cut
    # then +1/10 in both directions (3.025 x 1.672 in); margins in inches unchanged
    W, H, TOP_IN, BOT_IN = 2.75 * 1.1, 1.52 * 1.1, 0.228, 0.29
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    gs = row_grid(fig, 2, 0.39, 0.052, 0.24, top=1 - TOP_IN / H, bottom=BOT_IN / H)
    for i, ct in enumerate(CLASSES):
        ax = fig.add_subplot(gs[i])
        phase_boxes(ax, d.matrix(f"rate_{ct}"), f"rate_{ct}", d, "Firing rate (Hz)" if i == 0 else None, CNAME[ct])
    save(fig, out, "Fig6e_rate_by_phase")


FGH_H = 1.72


def fig_f_psd(d, out, fmax=50.0):
    # matched 2.15 in height and y=[0.36, 2.02] in spine alignment with g and h; PSD in 10^3 uV^2/Hz (matching g)
    # and 0.86 in axes width so f + g + h fits within the 6.28 in text width
    # later: f, g and h all 1/5 lower (FGH_H = 1.72 in, was 2.15); margins in inches unchanged, the axes take the cut
    fig = plt.figure(figsize=(1.55, FGH_H), dpi=DPI)
    ax = inch_axes(fig, 0.48, 0.36, 0.21, 0.13)
    f = d.npz[d.reps[0]]["f_psd"]
    sel = (f >= 2.0) & (f <= fmax)
    k = np.ones(3) / 3
    for p in PHASES:
        curves = np.array([np.convolve(np.pad(d.npz[r][f"psd_{p}"], 1, mode="edge"), k, mode="valid") for r in d.reps]) / 1000.0
        mu, se = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(d.reps))
        ax.fill_between(f[sel], (mu - se)[sel], (mu + se)[sel], color=PCOL[p], alpha=0.22, lw=0)
        ax.plot(f[sel], mu[sel], color=PCOL[p], lw=0.9, label=SHORT[p])
    ax.set_xlim(0, fmax)
    ax.set_xticks(np.arange(0, fmax + 1, 10))
    ax.set_ylim(0, 1.4)
    ax.set_yticks([0, 0.4, 0.8, 1.2])
    ax.set_yticklabels(["0", "0.4", "0.8", "1.2"])
    ax.legend(frameon=False, loc="upper right", handlelength=0.9, labelspacing=0.14, handletextpad=0.28, borderaxespad=0.20)
    finish(ax, "Frequency (Hz)", r"PSD ($10^3\,\mu$V$^2$/Hz)")
    trim_sides(fig, pad=0.025)
    save(fig, out, "Fig6f_psd_by_phase")


def fig_g_bands(d, out):
    bands = [("delta", r"$\delta$"), ("theta", r"$\theta$"), ("beta", r"$\beta$"), ("gamma", r"$\gamma$")]
    # 2.15 in high, bottom spine at 0.36 in matching f and h, top at 1.95 in so delta/theta titles align with f/h
    # tops (~2.04 in); 0.66 in column width, integer y-ticks, tight column gap and ylabel_near so f + g + h fits 6.28 in
    # later: 1/5 lower (FGH_H = 1.72 in); the title/star margin (0.20 in above) and the row gap (0.19 in) keep their size
    fig = plt.figure(figsize=(2.20, FGH_H), dpi=DPI)
    row_gap = 0.19
    ah = (FGH_H - 0.20 - 0.36 - row_gap) / 2
    gs = row_grid(fig, 2, 0.45, 0.08, 0.35, top=1 - 0.20 / FGH_H, bottom=0.36 / FGH_H, rows=2, hspace=row_gap / ah)
    axes = []
    for i, (b, lab) in enumerate(bands):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        m = d.matrix(f"power_{b}") / 1000.0
        # the axes are only 0.5 in high, so the headroom for the stars is larger (0.42 of the data span, was 0.20)
        phase_boxes(ax, m, f"power_{b}", d, None, lab, head=0.42, star_gap=0.07)
        ax.set_title(lab, pad=2.0)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=3, steps=[1, 2, 3, 5, 10], integer=True))
        if i < 2:
            ax.set_xticklabels([])
        axes.append(ax)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    w = fig.get_figwidth()
    left_edge = max(a.get_position().x1 * w for a in axes[0::2])
    need = max(a.get_position().x0 * w - a.yaxis.get_tightbbox(rend).x0 / fig.dpi for a in axes[1::2]) + 0.06
    shift = (min(a.get_position().x0 * w for a in axes[1::2]) - left_edge) - need
    for a in axes[1::2]:
        p = a.get_position()
        a.set_position([p.x0 - shift / w, p.y0, p.width, p.height])
    ylabel_near(fig, axes[0::2], r"Band power ($10^3\,\mu$V$^2$)", gap_in=0.04)
    trim_sides(fig, pad=0.025)
    save(fig, out, "Fig6g_band_power_by_phase")


def fig_h_spectrogram(d, out, fmax=30.0):
    z = np.load(d.root / "spectrogram_r1.npz")
    f, t, P = z["f"], z["t_s"], z["power"]
    sel = (f >= 1.0) & (f <= fmax)
    db = 10.0 * np.log10(np.maximum(P[sel], 1e-30))
    db[:, t < 0.2] = np.nan
    vmin, vmax = np.nanpercentile(db, 2), np.nanpercentile(db, 98)
    # one frequency row beyond each end is drawn and clipped by the axes, so the map reaches the top of the frame
    # (the last row inside [1, fmax] ended below fmax and left a white band); colour limits still from [1, fmax]
    idx = np.flatnonzero(sel)
    sel = np.zeros_like(sel)
    sel[max(idx[0] - 1, 0):min(idx[-1] + 2, len(f))] = True
    db = 10.0 * np.log10(np.maximum(P[sel], 1e-30))
    db[:, t < 0.2] = np.nan
    # 2.15 in high, strip bottom at 0.36 in and map top at 2.02 in matching f and g; 2.10 in map width, full frame
    # on map with no stray bottom ticks (as in Fig 4b), 6 pt bold strip labels, outer blank trimmed so f + g + h fits 6.28 in
    # later: 1/5 lower (FGH_H = 1.72 in); margins, strip height and strip gap unchanged, the map takes the cut
    fig = plt.figure(figsize=(3.10, FGH_H), dpi=DPI)
    left, map_w, bottom, top, strip_h, gap = 0.42, 2.10, 0.36, 0.13, 0.155, 0.045
    right = 3.10 - left - map_w
    ax = inch_axes(fig, left, bottom + strip_h + gap, right, top)
    ax_strip = inch_axes(fig, left, bottom, right, FGH_H - bottom - strip_h)
    im = ax.pcolormesh(t, f[sel], db, cmap="magma", vmin=vmin, vmax=vmax, shading="auto", rasterized=True)
    for a in STARTS[1:]:
        ax.axvline(a, color="white", lw=0.5, ls="--")
    ax.set_xlim(0, 25)
    ax.set_ylim(1, min(fmax, f[sel][-1]))
    finish(ax, None, "Freq. (Hz)")
    ax.tick_params(labelbottom=False, bottom=False)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    # S6_STRIP_SHORT=1, the short names of the other panels; the long ones do not fit at 7 pt
    names = ("Init", "Degr", "Min", "Rec", "Fin") if os.environ.get("S6_STRIP_SHORT") == "1" else ("Initial", "Degrad.", "Minimum", "Recovery", "Final")
    for p, a, lab in zip(PHASES, STARTS, names):
        ax_strip.axvspan(a, a + 5.0, color=PCOL[p], alpha=0.85, lw=0)
        ax_strip.text(a + 2.5, 0.5, lab, ha="center", va="center", color="black", fontsize=FONT_PT - 1.0)
    for a in STARTS[1:]:
        ax_strip.axvline(a, color="white", lw=0.5, ls="--")
    ax_strip.set_xlim(0, 25)
    ax_strip.set_ylim(0, 1)
    ax_strip.set_yticks([])
    finish(ax_strip, "Time (s)")
    ax_strip.spines["right"].set_visible(True)
    ax_strip.spines["top"].set_visible(True)
    ax_strip.spines["left"].set_visible(True)
    pos = ax.get_position()
    w = fig.get_figwidth()
    cax = fig.add_axes([pos.x1 + 0.055 / w, pos.y0, 0.060 / w, pos.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"dB re 1 $\mu$V$^2$", labelpad=2)
    cb.ax.tick_params(width=AXIS_LW, length=2.0)
    cb.outline.set_linewidth(AXIS_LW)
    trim_sides(fig, pad=0.025)
    save(fig, out, "Fig6h_spectrogram_repeat1")


def fig_i_nonlinear(d, out):
    later = PHASES[1:]
    dz = np.full((len(NONLIN), 4), np.nan)
    q = np.full((len(NONLIN), 4), np.nan)
    for i, (k, _) in enumerate(NONLIN):
        for j, p in enumerate(later):
            r = d.con[(k, f"{p}-initial")]
            dz[i, j] = num(r.get("dz"))
            q[i, j] = num(r.get("q_bh13"))
    lim = 6.0
    # axes square, the same 1.18 in as the confusion matrix; the cells fill that square and are not themselves square.
    # Panel height stays 2.00 in. Width follows the square, the row labels and the colour bar.
    side, left, bottom, gap, cbar_w, right, height = 1.18, 0.86, 0.42, 0.08, 0.075, 0.40, 2.00
    width = left + side + gap + cbar_w + right
    fig = plt.figure(figsize=(width, height), dpi=DPI)
    ax = fig.add_axes([left / width, bottom / height, side / width, side / height])
    im = ax.imshow(np.clip(dz, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(dz.shape[0]):
        for j in range(dz.shape[1]):
            s = stars(q[i, j])
            if s and s != "ns":
                ax.text(j, i + 0.08, s, ha="center", va="center", fontsize=FONT_PT - 1.5,
                        color="white" if abs(dz[i, j]) > 3.5 else "black")
    ax.set_xticks(range(4))
    ax.set_xticklabels([SHORT[p] for p in later], rotation=45, ha="right")
    ax.set_yticks(range(len(NONLIN)))
    ax.set_yticklabels([lab for _, lab in NONLIN])
    ax.tick_params(width=AXIS_LW, length=2.0, pad=1.5)
    for s in ax.spines.values():
        s.set_linewidth(AXIS_LW)
    ax.set_title("vs Init", pad=3)
    cax = fig.add_axes([(left + side + gap) / width, bottom / height, cbar_w / width, side / height])
    cb = fig.colorbar(im, cax=cax, ticks=[-6, -3, 0, 3, 6])
    cb.set_label(r"Effect size $d_z$", labelpad=2)
    cb.ax.tick_params(width=AXIS_LW, length=2.0)
    cb.outline.set_linewidth(AXIS_LW)
    save(fig, out, "Fig6i_nonlinear_effect_sizes")


def fig_j_manifold(d, out):
    later = PHASES[1:]
    mat = np.array([[num(m[f"ratio_{p}"]) for p in later] for m in d.man])
    contig = np.array([num(m["ratio_contiguous_halves"]) for m in d.man])
    # wider, 2.30 in (was 1.75); height and the margins in inches as before (left 0.58, right 0.07, bottom 0.51, top 0.27)
    # later: 2.00 x 2.00 in; margins in inches as before (left 0.58, right 0.07, bottom 0.51, top 0.27)
    W, H = 2.00, 2.00
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = inch_axes(fig, 0.33 * 1.75, 0.25 * 2.05, 0.04 * 1.75, 0.13 * 2.05)
    ax.axhspan(contig.min(), contig.max(), color="0.85", lw=0, zorder=0)
    ax.axhline(1.0, color="0.4", lw=0.6, ls="--", zorder=1)
    for row in mat:
        ax.plot(np.arange(4), row, color="0.70", lw=0.35, zorder=1)
    for j, p in enumerate(later):
        box(ax, mat[:, j], j, PCOL[p])
        ax.scatter(j + np.linspace(-0.12, 0.12, mat.shape[0]), mat[:, j], s=4, color=PCOL[p], edgecolors="#333333",
                   linewidths=0.25, zorder=12)
    ax.set_yscale("log")
    ax.set_ylim(0.3, 150)
    ax.set_xlim(-0.6, 3.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels([SHORT[p] for p in later], rotation=45, ha="right")
    ax.legend(handles=[Line2D([], [], color="0.4", lw=0.6, ls="--", label="Split-half"),
                       patches.Patch(color="0.85", label="Init halves")],
              frameon=False, loc="lower left", handlelength=1.2, labelspacing=0.2, borderaxespad=0.1)
    finish(ax, None, "Distance from Init\n(\u00d7 split-half)")
    save(fig, out, "Fig6j_state_distance")


def fig_k_confusion(d, out, kernel="rbf"):
    dec = d.dec[kernel]
    C = 100.0 * np.array(dec["confusion_rows"])
    fig = plt.figure(figsize=(1.9, 2.0), dpi=DPI)
    ax = fig.add_axes([0.27, 0.22, 0.62, 0.59])
    ax.imshow(C, cmap="Greys", vmin=0, vmax=100)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{C[i, j]:.0f}", ha="center", va="center", fontsize=FONT_PT - 1,
                    color="white" if C[i, j] > 55 else "black")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels([SHORT[p] for p in PHASES], rotation=45, ha="right")
    ax.set_yticklabels([SHORT[p] for p in PHASES])
    ax.tick_params(width=AXIS_LW, length=2.0, pad=1.5)
    for s in ax.spines.values():
        s.set_linewidth(AXIS_LW)
    ax.set_xlabel("Predicted", labelpad=1.5)
    ax.set_ylabel("True", labelpad=1.5)
    ax.set_title(f"{100 * dec['accuracy']:.0f} ± {100 * dec['sd']:.0f}% (chance 20%)", pad=3)
    save(fig, out, "Fig6k_decoding_confusion")


# ------------------------------------------------------------------ Supplementary Figure 6 panels
def supp(d, out):
    fig_d_same_wraps(d, out, 100, "SuppFig6a_rate_vs_wraps_100ms",
                     (("pyramidal", "Pyramidal wraps"), ("interneuron", "Interneuron wraps"),
                      ("interneuron_by_pyramidal_wraps", "Pyramidal wraps")))
    fig_d_same_wraps(d, out, 500, "SuppFig6b_interneuron_rate_500ms",
                     (("interneuron", "Interneuron wraps"), ("interneuron_by_pyramidal_wraps", "Pyramidal wraps")))
    fig = plt.figure(figsize=(2.6, 1.9), dpi=DPI)
    gs = GridSpec(1, 2, figure=fig, left=0.15, right=0.98, top=0.88, bottom=0.25, wspace=0.45)
    for i, ct in enumerate(CLASSES):
        phase_boxes(fig.add_subplot(gs[i]), d.matrix(f"isi_cv_{ct}"), f"isi_cv_{ct}", d,
                    "ISI CV" if i == 0 else None, CNAME[ct])
    save(fig, out, "SuppFig6c_isi_cv")
    for kind, lab, tag in (("ppc", "PPC", "SuppFig6d_ppc"), ("sfc_eq", "SFC (matched spike counts)", "SuppFig6e_sfc_matched")):
        fig = plt.figure(figsize=(2.9, 2.75), dpi=DPI)
        gs = GridSpec(2, 2, figure=fig, left=0.21, right=0.98, top=0.92, bottom=0.14, wspace=0.55, hspace=0.42)
        for i, ct in enumerate(CLASSES):
            for j, (b, bl) in enumerate((("theta", r"$\theta$"), ("gamma", r"$\gamma$"))):
                key = f"{kind}_{b}_{ct}"
                ax = fig.add_subplot(gs[i, j])
                phase_boxes(ax, d.matrix(key), key, d, None, f"{CNAME[ct][:3]}. {bl}")
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
                ax.yaxis.get_offset_text().set_fontsize(FONT_PT - 1)
                if i == 0:
                    ax.set_xticklabels([])
        fig.supylabel(lab, fontsize=FONT_PT, fontweight="bold", x=0.02)
        save(fig, out, tag)
    fig = plt.figure(figsize=(2.6, 1.9), dpi=DPI)
    gs = GridSpec(1, 2, figure=fig, left=0.15, right=0.98, top=0.88, bottom=0.25, wspace=0.45)
    for i, hz in enumerate((10, 20)):
        phase_boxes(fig.add_subplot(gs[i]), d.matrix(f"ratio_{hz}hz"), f"ratio_{hz}hz", d,
                    "Peak / neighbours" if i == 0 else None, f"{hz} Hz")
    save(fig, out, "SuppFig6f_update_lines")
    tr = dict(np.load(d.root / "stats/manifold_trajectory.npz"))
    fig = plt.figure(figsize=(2.2, 2.0), dpi=DPI)
    ax = fig.add_subplot(111, projection="3d")
    for p in PHASES:
        T = tr[p]
        ax.plot(T[:, 0], T[:, 1], T[:, 2], color=PCOL[p], lw=0.9, label=SHORT[p])
        ax.scatter(*T[0], color=PCOL[p], s=8, edgecolor="black", linewidth=0.3, depthshade=False)
    evr = tr["evr"]
    ax.set_xlabel(f"PC1 ({100 * evr[0]:.0f}%)", labelpad=-8)
    ax.set_ylabel(f"PC2 ({100 * evr[1]:.0f}%)", labelpad=-8)
    ax.set_zlabel(f"PC3 ({100 * evr[2]:.0f}%)", labelpad=-8)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_ticklabels([])
        a.pane.set_facecolor("white")
        a.pane.set_edgecolor("0.85")
    ax.tick_params(length=0)
    ax.view_init(elev=20, azim=-60)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.04), ncol=3, handlelength=0.8,
              columnspacing=0.5, handletextpad=0.3, labelspacing=0.15)
    fig.subplots_adjust(left=-0.05, right=0.95, top=1.0, bottom=0.05)
    save(fig, out, "SuppFig6g_state_trajectory")


# ------------------------------------------------------------------ Supplementary Figure 6, layout of
# The time colours of g: the five phase colours of the time-coded trajectory of the original Figure 6, spread evenly over 0-25 s
#.
TRAJ_COLOURS = ("#8FA8C7", "#D8B384", "#C97B63", "#5E9C9C", "#8778A3")
TRAJ_CMAP = mpl.colors.LinearSegmentedColormap.from_list("s6_time", TRAJ_COLOURS)


def ylabel_near(fig, axes, label, gap_in=0.04):
    """A y title shared by a column of axes, just left of their tick labels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    x0 = min(t.get_window_extent(r).x0 for ax in axes for t in ax.get_yticklabels() if t.get_text())
    y0, y1 = min(ax.get_position().y0 for ax in axes), max(ax.get_position().y1 for ax in axes)
    fig.text((x0 - gap_in * fig.dpi) / fig.bbox.width, 0.5 * (y0 + y1), label, rotation=90, ha="right", va="center",
             fontsize=FONT_PT, fontweight="bold")


def supp_g_trajectory(d, out, size=(2.5, 1.6), fs=6.0, elev=20, azim=-60, box=(2.4, 1.2, 1.2), zoom=1.0, edge=2, signs=(-1, 1, 1),
                      arrows=(8.0, 8.8, 15.35, 15.75), fit_in=(0.16, 0.16, 1.80, 1.48), cbar_rect=(0.765, 0.10, 0.04, 0.80),
                      name="SuppFig6g_state_trajectory"):
    """Mean population trajectory as one path coloured by time (colour bar of the five phases): circle at the start, square at
    the end, diamond at the silent state of the minimum phase, arrows for the direction (at the given times, on the right-hand
    side of the direction of travel) and a small PC1-PC3 triad instead of the 3-D box.  The `edge` windows at either end of each
    phase, where the smoothing of the rates is truncated, are left out; PC1 is drawn with the silent state at positive values
    (the sign of a component is arbitrary)."""
    from matplotlib.patches import FancyArrowPatch
    from mpl_toolkits.mplot3d import proj3d
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    tr = dict(np.load(d.root / "stats/manifold_trajectory.npz"))
    if not np.allclose(tr["minimum"], tr["minimum"][0], rtol=0.0, atol=1e-9):
        raise ValueError("The minimum phase is not a single state")
    flip = np.asarray(signs, float)
    pts, ts = [], []
    for a, p in zip(STARTS, PHASES):
        n = len(tr[p])                     # 50 ms windows; the initial phase starts after the 200 ms of start-up
        pts.append(tr[p][edge:n - edge] * flip)
        ts.append((a + 5.0 - 0.05 * n + 0.05 * (np.arange(n) + 0.5))[edge:n - edge])
    P, t = np.vstack(pts), np.concatenate(ts)
    silent = tr["minimum"][0] * flip
    norm = mpl.colors.Normalize(0.0, 25.0)
    fig = plt.figure(figsize=size, dpi=DPI)
    ax = fig.add_axes((0.0, 0.0, 0.74, 1.0), projection="3d")
    ax.computed_zorder = False
    ax.add_collection3d(Line3DCollection(np.stack([P[:-1], P[1:]], axis=1), colors=TRAJ_CMAP(norm(0.5 * (t[:-1] + t[1:]))),
                                         linewidths=1.3, capstyle="round", joinstyle="round", zorder=2, clip_on=False))
    lo, hi = P.min(0), P.max(0)
    pad = 0.04 * (hi - lo)
    ax.set(xlim=(lo[0] - pad[0], hi[0] + pad[0]), ylim=(lo[1] - pad[1], hi[1] + pad[1]), zlim=(lo[2] - pad[2], hi[2] + pad[2]))
    ax.set_box_aspect(box, zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    for q, marker, size_pt2, tq in ((P[0], "o", 30, t[0]), (P[-1], "s", 11, t[-1]), (silent, "D", 14, 12.5)):
        ax.scatter(*q, marker=marker, s=size_pt2, color=TRAJ_CMAP(norm(tq)), edgecolor="black", linewidth=0.5,
                   depthshade=False, zorder=10, clip_on=False)
    fig.canvas.draw()
    W, H = fig.bbox.width, fig.bbox.height
    to_disp = lambda Q: ax.transData.transform(np.column_stack(proj3d.proj_transform(Q[:, 0], Q[:, 1], Q[:, 2], ax.get_proj())[:2]))
    # zoom and shift the 3-D axes so that the drawn path fills fit_in (left, bottom, right, top; inches)
    xy = to_disp(P)
    (bx0, by0), (bx1, by1) = xy.min(0), xy.max(0)
    tx0, ty0, tx1, ty1 = np.asarray(fit_in) * fig.dpi
    s = min((tx1 - tx0) / (bx1 - bx0), (ty1 - ty0) / (by1 - by0))
    pos = ax.get_position()
    c = np.array([0.5 * (pos.x0 + pos.x1) * W, 0.5 * (pos.y0 + pos.y1) * H])
    shift = np.array([0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)]) - (c + s * (np.array([0.5 * (bx0 + bx1), 0.5 * (by0 + by1)]) - c))
    ax.set_box_aspect(box, zoom=zoom * s)
    ax.set_position([pos.x0 + shift[0] / W, pos.y0 + shift[1] / H, pos.width, pos.height])
    fig.canvas.draw()
    xy = to_disp(P)
    print(f"   g path drawn in x {xy[:, 0].min() / fig.dpi:.2f}-{xy[:, 0].max() / fig.dpi:.2f} in, "
          f"y {xy[:, 1].min() / fig.dpi:.2f}-{xy[:, 1].max() / fig.dpi:.2f} in")
    L, off = 0.11 * fig.dpi, 0.05 * fig.dpi
    for ta in arrows:
        i = int(np.argmin(np.abs(t - ta)))
        tng = xy[min(i + 2, len(xy) - 1)] - xy[max(i - 2, 0)]
        tng /= np.hypot(*tng) or 1.0
        a, b = (xy[i] + off * np.array([tng[1], -tng[0]]) + s * 0.5 * L * tng for s in (-1, 1))
        fig.add_artist(FancyArrowPatch((a[0] / W, a[1] / H), (b[0] / W, b[1] / H), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=5, lw=0.7, color="black", shrinkA=0, shrinkB=0))
    # PC triad at the lower left: projected directions of the three axes, equal drawn length, labels along the lines
    o = lo[None, :]
    ends = o + np.diag(0.3 * (hi - lo))
    base = np.array([0.09 * W, 0.08 * H])
    for k, (lab, side, at) in enumerate((("PC1", (0, -1), 0.5), ("PC2", (0, 1), 0.62), ("PC3", (-1, 0), 0.5))):
        v = to_disp(ends[k:k + 1])[0] - to_disp(o)[0]
        v = v / (np.hypot(*v) or 1.0)
        tip = base + v * 0.22 * fig.dpi
        fig.add_artist(Line2D([base[0] / W, tip[0] / W], [base[1] / H, tip[1] / H], transform=fig.transFigure, color="black",
                              lw=0.8, solid_capstyle="butt"))
        nrm = np.array([-v[1], v[0]])
        if np.dot(nrm, side) < 0:
            nrm = -nrm
        mid = base + at * (tip - base) + nrm * 0.04 * fig.dpi
        ang = np.degrees(np.arctan2(v[1], v[0]))
        ang = ang - 180 if ang > 100 else ang + 180 if ang <= -80 else ang
        fig.text(mid[0] / W, mid[1] / H, lab, fontsize=fs, fontweight="bold", rotation=ang, rotation_mode="anchor",
                 ha="center", va="center")
    cax = fig.add_axes(cbar_rect)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=TRAJ_CMAP, norm=norm, orientation="vertical")
    cb.set_ticks([2.5, 7.5, 12.5, 17.5, 22.5])
    cb.set_ticklabels(["Initial", "Degrad.", "Minimum", "Recovery", "Final"])
    cb.ax.tick_params(length=0, pad=2, labelsize=fs)
    for lab in cb.ax.get_yticklabels():
        lab.set_fontweight("bold")
    for b in STARTS[1:]:
        cax.axhline(b, color="white", lw=0.6)
    cb.outline.set_linewidth(AXIS_LW)
    save(fig, out, name)


def supp_v2(d, out):
    """Supplementary Fig 6 in the layout of.
    Same data and drawing functions as supp; sizes and margins in inches."""
    # S6_ASM=1, widths for the assembled figure, g with 7 pt text
    asm = os.environ.get("S6_ASM") == "1"
    wa, wb, wc, wd, wf = (6.12, 3.25, 2.80, 3.03, 3.35) if asm else (6.28, 3.45, 2.75, 3.12, 3.7)
    fig_d_same_wraps(d, out, 100, "SuppFig6a_rate_vs_wraps_100ms",
                     (("pyramidal", "Pyramidal wraps"), ("interneuron", "Interneuron wraps"),
                      ("interneuron_by_pyramidal_wraps", "Pyramidal wraps")), size=(wa, 1.75), margins=(0.42, 0.06, 0.55))
    fig_d_same_wraps(d, out, 500, "SuppFig6b_interneuron_rate_500ms",
                     (("interneuron", "Interneuron wraps"), ("interneuron_by_pyramidal_wraps", "Pyramidal wraps")),
                     size=(wb, 1.75), margins=(0.42, 0.06, 0.55))
    fig = plt.figure(figsize=(wc, 1.9), dpi=DPI)
    gs = row_grid(fig, 2, 0.39, 0.05, 0.45, top=0.88, bottom=0.25)
    for i, ct in enumerate(CLASSES):
        phase_boxes(fig.add_subplot(gs[i]), d.matrix(f"isi_cv_{ct}"), f"isi_cv_{ct}", d,
                    "ISI CV" if i == 0 else None, CNAME[ct])
    save(fig, out, "SuppFig6c_isi_cv")
    for kind, lab, tag in (("ppc", "PPC", "SuppFig6d_ppc"), ("sfc_eq", "SFC (matched spike counts)", "SuppFig6e_sfc_matched")):
        # wider, so that d and e fill the row (2 x 3.12 in); height unchanged
        fig = plt.figure(figsize=(wd, 2.75), dpi=DPI)
        gs = row_grid(fig, 2, 0.45, 0.06, 0.42, top=0.92, bottom=0.14, rows=2, hspace=0.42)
        left = []
        for i, ct in enumerate(CLASSES):
            for j, (b, bl) in enumerate((("theta", r"$\theta$"), ("gamma", r"$\gamma$"))):
                key = f"{kind}_{b}_{ct}"
                ax = fig.add_subplot(gs[i, j])
                phase_boxes(ax, d.matrix(key), key, d, None, f"{CNAME[ct][:3]}. {bl}")
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
                ax.yaxis.get_offset_text().set_fontsize(FONT_PT - 1)
                if i == 0:
                    ax.set_xticklabels([])
                if j == 0:
                    left.append(ax)
        ylabel_near(fig, left, lab)
        save(fig, out, tag)
    fig = plt.figure(figsize=(wf, 1.9), dpi=DPI)
    gs = row_grid(fig, 2, 0.39, 0.05, 0.50, top=0.88, bottom=0.25)
    for i, hz in enumerate((10, 20)):
        phase_boxes(fig.add_subplot(gs[i]), d.matrix(f"ratio_{hz}hz"), f"ratio_{hz}hz", d,
                    "Peak / neighbours" if i == 0 else None, f"{hz} Hz")
    save(fig, out, "SuppFig6f_update_lines")
    supp_g_trajectory(d, out, **(dict(size=(2.70, 1.60), fs=7.0, cbar_rect=(0.75, 0.10, 0.04, 0.80)) if asm else {}))


# ------------------------------------------------------------------ preview
def preview(out):
    from PIL import Image, ImageDraw, ImageFont
    rows = [["Fig6a_wrap_trajectory", "Fig6b_raster_repeat1"],
            ["Fig6c_rate_timecourse_500ms", "Fig6d_threshold_single_axon_and_population"],
            ["Fig6e_rate_by_phase", "Fig6f_psd_by_phase", "Fig6g_band_power_by_phase"],
            ["Fig6h_spectrogram_repeat1", "Fig6i_nonlinear_effect_sizes"],
            ["Fig6j_state_distance", "Fig6k_decoding_confusion"]]
    scale = 0.18
    imgs = [[Image.open(out / f"{n}.png").convert("RGB") for n in row] for row in rows]
    imgs = [[im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS) for im in row] for row in imgs]
    W = max(sum(im.width for im in row) + 30 * len(row) for row in imgs)
    H = sum(max(im.height for im in row) + 20 for row in imgs)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    from matplotlib import font_manager
    path = font_manager.findfont(font_manager.FontProperties(family="Arial", weight="bold"))
    font = ImageFont.truetype(path, 34)
    y = 0
    for row, names in zip(imgs, rows):
        x = 0
        for im, name in zip(row, names):
            canvas.paste(im, (x + 26, y + 10))
            draw.text((x + 2, y + 2), name[4], fill="black", font=font)
            x += im.width + 30
        y += max(im.height for im in row) + 20
    canvas.save(out / "Fig6_preview.png")
    print("   Fig6_preview")


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = Data(data)
    if sys.argv[3:] == ["--supp"]:          # Supplementary Fig 6 only, original layout
        supp(d, out)
        return
    if sys.argv[3:] == ["--supp-v2"]:       # Supplementary Fig 6 only, layout of
        supp_v2(d, out)
        return
    fig_a_wraps(d, out)
    fig_b_raster(d, out)
    fig_c_timecourse(d, out)
    fig_d_threshold(d, out)
    fig_e_rates(d, out)
    fig_f_psd(d, out)
    fig_g_bands(d, out)
    fig_h_spectrogram(d, out)
    fig_i_nonlinear(d, out)
    fig_j_manifold(d, out)
    fig_k_confusion(d, out)
    supp(d, out / "supp")
    preview(out)


if __name__ == "__main__":
    main()
