#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 5k–m. The descriptive PCA is separate from the decoder. All four
groups of a repeat share seeds; hold out all their bins together. Fold SD is
descriptive, not an independent-sample standard error. G1/G2 = glial composition.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from scipy.spatial import procrustes as scipy_procrustes
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from firing_rate_group_comparison import AXIS_LW, COLORS, DPI, FONT_PT, XPOS, draw_group
from s5_inputs import GROUPS, XTICK_SHORT, RunIndex, output_dir, aligned_repeats
from s5_stats import analyse, write_results
from spike_train_qc import load_sim_spike_trains

ROOT_DEFAULT = os.environ.get("S5_INPUT_ROOT")
OUT_DIR = os.environ.get("FIG_OUT_DIR")

BIN_MS = 50.0        # 4800 ms -> 96 bins
SIGMA_BINS = 2.0
REF_GROUP = "normal_high"

def rate_matrix(spike_trains, total_ms, bin_ms=BIN_MS, sigma_bins=SIGMA_BINS):
    edges = np.arange(0.0, total_ms + bin_ms, bin_ms)
    centers = 0.5 * (edges[:-1] + edges[1:])
    R = np.zeros((centers.size, len(spike_trains)), dtype=float)
    for j, st in enumerate(spike_trains):
        if st.size:
            cnt, _ = np.histogram(st, bins=edges)
            R[:, j] = cnt / (bin_ms / 1000.0)
    if sigma_bins and sigma_bins > 0:
        rad = int(np.ceil(3 * sigma_bins))
        k = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma_bins) ** 2)
        k /= k.sum()
        # The loader already dropped the first 200 ms. Normalise the kernel
        # over the observed bins instead of dropping another 500 ms or treating
        # padded zeros as silence. Never smooth across recordings.
        weight = np.convolve(np.ones(len(R)), k, mode="same")
        for j in range(R.shape[1]):
            R[:, j] = np.convolve(R[:, j], k, mode="same") / weight
    return R, centers


def pca_traj(R, n_comp=3):
    if not np.ptp(R, axis=0).any():
        return np.zeros((len(R), 3)), np.full(3, np.nan)
    n_comp = min(n_comp, R.shape[1], R.shape[0])
    p = PCA(n_components=n_comp, svd_solver="full")
    traj = p.fit_transform(R - R.mean(axis=0))
    if traj.shape[1] < 3:
        traj = np.hstack([traj, np.zeros((traj.shape[0], 3 - traj.shape[1]))])
    var = np.zeros(3)
    var[:p.explained_variance_ratio_.size] = p.explained_variance_ratio_[:3]
    return traj, var


def load_trajectories(root):
    out = {g: {} for g in GROUPS}
    for g, r, file in RunIndex(root).files("sim_spike_trains", "mat"):
        cells, total, _ = load_sim_spike_trains(file, verbose=False)
        trains = cells["pyramidal"]
        R, centers = rate_matrix(trains, total)
        traj, var = pca_traj(R)
        out[g][r] = {"traj": traj, "var": var, "n_cells": len(trains),
                     "t": centers, "pop": population_features(R)}
    return out


def path_deviation(traj):
    p0, p1 = traj[0], traj[-1]
    v = p1 - p0
    L = np.linalg.norm(v)
    if L < 1e-12:
        return float(np.sqrt(np.mean(np.sum((traj - p0) ** 2, axis=1))))
    u = v / L
    rel = traj - p0
    perp = rel - np.outer(rel @ u, u)
    return float(np.sqrt(np.mean(np.sum(perp ** 2, axis=1))))


def net_displacement_ratio(traj):
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    arc = seg.sum()
    if arc < 1e-12:
        return np.nan
    return float(np.linalg.norm(traj[-1] - traj[0]) / arc)


def mean_curvature(traj):
    p = traj
    if p.shape[0] < 5:
        return np.nan
    d1 = (p[2:] - p[:-2]) / 2.0
    d2 = p[2:] - 2 * p[1:-1] + p[:-2]
    cr = np.cross(d1, d2)
    num = np.linalg.norm(cr, axis=1)
    den = np.linalg.norm(d1, axis=1) ** 3
    k = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 1e-12)
    return float(np.nanmean(k))


def procrustes_disparity(ref, other):
    n = min(ref.shape[0], other.shape[0])
    _, _, disp = scipy_procrustes(ref[:n], other[:n])
    return float(disp)


def align_to(ref, other):
    n = min(ref.shape[0], other.shape[0])
    _, aligned, _ = scipy_procrustes(ref[:n], other[:n])
    return aligned


def _finish(ax, xlabel, ylabel, title=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=AXIS_LW, length=2.5, labelsize=FONT_PT)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FONT_PT, fontweight="bold", labelpad=2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONT_PT, fontweight="bold", labelpad=2)
    if title:
        ax.set_title(title, fontsize=FONT_PT, fontweight="bold", pad=3)
    ax.set_facecolor("white")


def _save(fig, out_noext):
    fig.savefig(f"{out_noext}.png", dpi=DPI, facecolor="white")
    fig.savefig(f"{out_noext}.svg", facecolor="white")
    plt.close(fig)
    print(f"    -> {os.path.basename(out_noext)}.png/.svg/.tiff")


def build_shared_space(ts, blocks, n_comp=3):
    X = np.vstack([ts[g][b]["pop"] for g in GROUPS for b in blocks])
    if not np.ptp(X, axis=0).any():
        return ({g: {b: np.zeros((len(ts[g][b]["pop"]), n_comp)) for b in blocks}
                 for g in GROUPS}, np.full(n_comp, np.nan))
    sc = StandardScaler().fit(X)
    p = PCA(n_components=n_comp, svd_solver="full").fit(sc.transform(X))
    shared = {g: {} for g in GROUPS}
    for g in GROUPS:
        for b in blocks:
            shared[g][b] = p.transform(sc.transform(ts[g][b]["pop"]))
    return shared, p.explained_variance_ratio_


def plot_k_trajectory(shared, blocks, out_noext, evr=None,
                      fig_h=2.7 * 0.5 * 4.0 / 3.0, fig_w=3.0 * 2.0 / 3.0 * 4.0 / 3.0):
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    ax = fig.add_subplot(111, projection="3d")

    for g in GROUPS:
        stack = np.stack([shared[g][b] for b in blocks], axis=0)
        T = stack.mean(axis=0)
        ax.plot(T[:, 0], T[:, 1], T[:, 2], color=COLORS[g], lw=1.0, alpha=0.95,
                label=XTICK_SHORT[g])
        ax.scatter(T[0, 0], T[0, 1], T[0, 2], color=COLORS[g], marker="o", s=11,
                   edgecolor="black", linewidth=0.35, depthshade=False, zorder=6)
        ax.scatter(T[-1, 0], T[-1, 1], T[-1, 2], color=COLORS[g], marker="s",
                   s=11, edgecolor="black", linewidth=0.35, depthshade=False,
                   zorder=6)

    def _lab(i, nm):
        return f"{nm} ({100 * evr[i]:.0f}%)" if evr is not None and np.isfinite(evr[i]) else nm

    ax.set_xlabel(_lab(0, "PC1"), fontsize=FONT_PT, fontweight="bold", labelpad=-6)
    ax.set_ylabel(_lab(1, "PC2"), fontsize=FONT_PT, fontweight="bold", labelpad=-6)
    ax.set_zlabel(_lab(2, "PC3"), fontsize=FONT_PT, fontweight="bold", labelpad=-6)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_ticklabels([])
        a.pane.set_facecolor("white")
        a.pane.set_edgecolor("0.85")
        a.pane.set_alpha(1.0)
    ax.tick_params(length=0)
    ax.grid(True, lw=0.3, color="0.9")
    ax.view_init(elev=20, azim=-60)
    fig.subplots_adjust(left=-0.06, right=0.94, top=1.06, bottom=0.14 / fig_h)
    fig.patch.set_facecolor("white")
    _save(fig, out_noext)


STATE_KEYS = [
    ("dist_healthy", "Distance from G1-High (a.u.)"),
    ("repro", "Cross-repeat variability"),
    ("speed", "State-space speed (a.u.)"),
    ("ndr", "Net displacement ratio"),
]


def build_state_measures(shared, blocks):
    """Use the same leave-one-repeat-out G1-High reference for all four conditions."""
    aligned_repeats(shared, blocks)
    ref_runs = {b: shared[REF_GROUP][b] for b in blocks}

    def centroid(T):
        return T.mean(axis=0)

    out = {}
    mat = np.empty((len(blocks), len(GROUPS)))
    for i, b in enumerate(blocks):
        c_ref = np.mean([centroid(ref_runs[bb]) for bb in blocks if bb != b], axis=0)
        for j, g in enumerate(GROUPS):
            mat[i, j] = float(np.linalg.norm(centroid(shared[g][b]) - c_ref))
    out["dist_healthy"] = (mat, analyse(mat, blocks))

    mat = np.zeros((len(blocks), len(GROUPS)))
    for i, b in enumerate(blocks):
        for j, g in enumerate(GROUPS):
            others = [centroid(shared[g][bb]) for bb in blocks if bb != b]
            mat[i, j] = float(np.linalg.norm(centroid(shared[g][b])
                                             - np.mean(others, axis=0)))
    out["repro"] = (mat, analyse(mat, blocks))

    # --- speed / ndr ---
    for key, fn in (("speed",
                     lambda T: float(np.mean(np.linalg.norm(np.diff(T, axis=0),
                                                            axis=1)))),
                    ("ndr", net_displacement_ratio)):
        mat = np.asarray([[fn(shared[g][b]) for g in GROUPS] for b in blocks],
                         dtype=float)
        out[key] = (mat, analyse(mat, blocks))
    # The pooled PCA and overlapping leave-one-out centroids are shared
    # references. Report the distances, not independent contrast tests.
    for _, res in out.values():
        for row in [*res["effects"].values(), *res["pairs"]]:
            row.update(status="descriptive_shared_space", t=np.nan, p=np.nan, p_holm=np.nan,
                       dz=np.nan, partial_eta2=np.nan)
        res["p_adj"][:] = np.nan
    return out


def _draw_metric_axes(ax, mat, ylab):
    """Descriptive box, repeat-level points and mean ± SD in a shared basis."""
    finite = mat[np.isfinite(mat)]
    y_hi = float(finite.max()) if finite.size else 1.0
    y_lo = min(0.0, float(finite.min())) if finite.size else 0.0
    if not finite.size:
        ax.set_yticks([])
    span = max(y_hi - y_lo, 1e-12)
    for g in GROUPS:
        draw_group(ax, mat, g, span, point_size=5, mean_size=10)

    bottom = y_lo - span * 0.05
    if finite.size and float(finite.min()) > 0.0:
        bottom = max(bottom, 0.0)
    ax.set_ylim(bottom, y_hi + span * 0.10)

    ax.set_xlim(-0.6, 4.2)
    ax.set_xticks([XPOS[g] for g in GROUPS])
    ax.set_xticklabels([XTICK_SHORT[g] for g in GROUPS], rotation=45,
                       ha="right")
    _finish(ax, None, ylab, "Shared PCA space")


def plot_l_geometry(mats, out_noext, fig_h=2.7, fig_w=4.6):
    keys = [(k, lab) for k, lab in STATE_KEYS if k in mats]
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    gs = GridSpec(1, 4, figure=fig, left=0.085, right=0.995, top=0.90,
                  bottom=0.30, wspace=0.52)
    for j, (k, ylab) in enumerate(keys):
        _draw_metric_axes(fig.add_subplot(gs[j]), mats[k][0], ylab)
    fig.patch.set_facecolor("white")
    _save(fig, out_noext)


def plot_l_state_single(mats, out_noext, key="dist_healthy",
                        fig_h=2.5 * 2 / 3, fig_w=2.1):
    """Distance to the G1-High reference, using the same scale as panel L."""
    mat, _ = mats[key]
    ylab = dict(STATE_KEYS)[key]
    if key == "dist_healthy":
        ylab = "Distance from\nG1-High (a.u.)"
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    gs = GridSpec(1, 1, figure=fig, left=0.52 / fig_w, right=1.0 - 0.04 / fig_w,
                  top=1.0 - 0.16 / fig_h, bottom=0.52 / fig_h)
    _draw_metric_axes(fig.add_subplot(gs[0]), mat, ylab)
    fig.patch.set_facecolor("white")
    _save(fig, out_noext)


BAR_COLORS = ["#BFA0A0", "#7E6E8A", "#7E8C68"]


def plot_m_decoding(results, out_noext, fig_h=2.5 * 2 / 3, fig_w=2.5 * 2 / 3):
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    gs = GridSpec(1, 1, figure=fig, left=0.245, right=0.985, top=0.955,
                  bottom=0.30)
    ax = fig.add_subplot(gs[0])

    labels = [r["name"] for r in results]
    xs = np.arange(len(results))
    for i, r in enumerate(results):
        ax.bar(xs[i], 100 * r["acc"], width=0.6,
               color=BAR_COLORS[i % len(BAR_COLORS)],
               edgecolor="black", linewidth=0.5, zorder=3)
        ax.errorbar(xs[i], 100 * r["acc"], yerr=100 * r["sd"], color="black",
                    lw=0.6, capsize=1.8, capthick=0.6, zorder=4)
        ax.plot([xs[i] - 0.34, xs[i] + 0.34], [100 * r["chance"]] * 2,
                color="black", lw=0.7, ls="--", zorder=5)
        ax.text(xs[i], 100 * r["acc"] + 100 * r["sd"] + 2.5,
                f"{100 * r['acc']:.0f}%", ha="center", va="bottom",
                fontsize=FONT_PT, fontweight="bold")

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=0, ha="center")
    ax.set_ylim(0, 118)
    _finish(ax, None, "Decoding accuracy (%)")
    ax.text(0.98, 0.70, "dashed = chance", transform=ax.transAxes,
            fontsize=FONT_PT, fontweight="bold", ha="right", va="bottom",
            color="0.35")
    fig.patch.set_facecolor("white")
    _save(fig, out_noext)


POP_FEATURE_NAMES = ["mean", "sd", "frac_active", "q25", "q50", "q75", "q90"]


def population_features(R):
    q = np.percentile(R, [25, 50, 75, 90], axis=1).T
    return np.column_stack([
        R.mean(axis=1),
        R.std(axis=1),
        (R > 0.5).mean(axis=1),
        q,
    ])


def decode_leave_one_repeat_out(feat_store, blocks, label_fn, name, chance,
                                kernel="linear"):
    blocks = aligned_repeats(feat_store, blocks)
    feats = {(g, b): np.asarray(feat_store[g][b], float) for g in GROUPS for b in blocks}
    if (len({x.shape for x in feats.values()}) != 1 or
            any(x.ndim != 2 or not x.size or not np.isfinite(x).all() for x in feats.values())):
        raise ValueError("Decoding requires complete, equally sized feature matrices per run")

    scores = []
    for held in blocks:
        Xtr, ytr, Xte, yte = [], [], [], []
        for g in GROUPS:
            lab = label_fn(g)
            if lab is None:
                raise ValueError(f"No label for {g}")
            for b in blocks:
                T = feats[(g, b)]
                if b == held:
                    Xte.append(T)
                    yte += [lab] * T.shape[0]
                else:
                    Xtr.append(T)
                    ytr += [lab] * T.shape[0]
        if len(Xte) != len(GROUPS) or set(yte) != set(ytr) or len(set(ytr)) < 2:
            raise ValueError(f"Incomplete training or held-out labels, repeat {held}")
        Xtr, Xte = np.vstack(Xtr), np.vstack(Xte)
        sc = StandardScaler().fit(Xtr)
        clf = SVC(kernel=kernel, C=1.0, gamma="scale")
        clf.fit(sc.transform(Xtr), np.asarray(ytr))
        scores.append(float(np.mean(clf.predict(sc.transform(Xte))
                                    == np.asarray(yte))))
    return {"name": name, "acc": float(np.mean(scores)),
            "sd": float(np.std(scores, ddof=1)),
            "chance": chance, "n_folds": len(scores), "kernel": kernel,
            "held_out_repeats": blocks, "per_fold": scores}


def main():
    ap = argparse.ArgumentParser(description="Figure 5 流形类面板 (k)(l)(m)")
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--only", default="", help="逗号分隔: k,l,m")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    out = output_dir(args.root, OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    want = {s.strip() for s in args.only.split(",") if s.strip()} or {"k", "l", "m"}
    if want - {"k", "l", "m"}:
        ap.error("Expected k,l,m")

    print("构建速率矩阵与 PCA 轨迹 ...")
    ts = load_trajectories(args.root)
    blocks = aligned_repeats(ts)
    print(f"  四组齐全 repeat = {blocks}")
    for g in GROUPS:
        v = np.mean([ts[g][b]["var"] for b in blocks], axis=0)
        nc = np.mean([ts[g][b]["n_cells"] for b in blocks])
        print(f"  {XTICK_SHORT[g]:<8} 细胞数均值={nc:5.1f}  "
              f"PC1-3 解释方差={100 * v[0]:.1f}/{100 * v[1]:.1f}/{100 * v[2]:.1f}%")

    if want & {"k", "l"}:
        shared, evr = build_shared_space(ts, blocks)
        print(f"  共享空间 PC1-3 解释方差 = "
              f"{100 * evr[0]:.1f}/{100 * evr[1]:.1f}/{100 * evr[2]:.1f}%")

    if "k" in want:
        print("(k) 3D 状态空间轨迹 ...")
        plot_k_trajectory(shared, blocks,
                          os.path.join(OUT_DIR, "K_pca_trajectory"), evr=evr)

    if "l" in want:
        print("(l) 群体状态量化 ...")
        mats = build_state_measures(shared, blocks)
        write_results(out / "s5_manifold", {key: res for key, (_, res) in mats.items()})
        plot_l_geometry(mats, os.path.join(OUT_DIR, "L_manifold_geometry"))
        plot_l_state_single(mats,
                            os.path.join(OUT_DIR, "L1_manifold_dist_healthy"))

    if "m" in want:
        print("(m) 同一编号共享种子，整组留一；折间 SD 仅作描述 ...")
        problems = [
            (lambda g: "high" if g.endswith("high") else "low",
             "Myelin", 0.5),
            (lambda g: "csds" if g.startswith("csds") else "normal",
             "Glial\ncomp.", 0.5),
            (lambda g: g, "4-grp", 0.25),
        ]
        feat_store = {g: {b: ts[g][b]["pop"] for b in blocks} for g in GROUPS}
        all_results = {}
        for kern, stub in (("linear", "M_svm_decoding"),
                           ("rbf", "M_svm_decoding_rbf")):
            results = []
            for fn, name, chance in problems:
                r = decode_leave_one_repeat_out(feat_store, blocks, fn, name,
                                                chance, kernel=kern)
                results.append(r)
                print(f"    [{kern:<6}] {name:<14} 准确率 = "
                      f"{100 * r['acc']:.1f}% ± {100 * r['sd']:.1f}  "
                      f"(随机 {100 * chance:.0f}%, {r['n_folds']} 折)")
            if results:
                all_results[kern] = results
                plot_m_decoding(results, os.path.join(OUT_DIR, stub))
        if all_results:
            p = os.path.join(OUT_DIR, "s5_decoding_results.csv")
            with open(p, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(["kernel", "problem", "accuracy", "sd", "chance",
                            "n_folds", "held_out_repeats", "per_fold"])
                for kern, results in all_results.items():
                    for r in results:
                        w.writerow([kern, r["name"].replace("\n", " "), r["acc"], r["sd"],
                                    r["chance"], r["n_folds"],
                                    ";".join(map(str, r["held_out_repeats"])),
                                    ";".join(map(str, r["per_fold"]))])
            print(f"  解码结果: {p}")

if __name__ == "__main__":
    main()
