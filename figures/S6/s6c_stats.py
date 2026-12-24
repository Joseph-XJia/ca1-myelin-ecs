"""Section 6, continuous wrap mapping: statistics for Figure 6 and its supplement.

python s6c_stats.py DATA_DIR

Reads DATA_DIR/{phase_metrics.csv, timecourse_500ms.csv, timecourse_100ms.csv, repeat<k>.npz} from
s6c_compute.py and writes DATA_DIR/stats/. Methods 2.4.5 and 2.4.7: the network is the unit; four
planned contrasts against the initial phase (paired t, Holm over the four, direction counts, d_z);
balanced REML random intercept for the repeat as a sensitivity analysis; Benjamini-Hochberg over the
planned family of 13 nonlinear descriptors per contrast (recurrence rate fixed by construction and not
tested); recovery minus degradation at common wrap counts; shared-PCA centroid distances against a
split-half null; leave-one-repeat-out RBF decoding of the phase (chance 20%). A contrast whose phase has
no events is undefined, not zero, and does not shrink the Holm family.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PHASES = ("initial", "degradation", "minimum", "recovery", "final")
LATER = PHASES[1:]
CLASSES = ("pyramidal", "interneuron")
NONLINEAR = ("sampen", "hfd", "lzc", "plzc", "shannon", "apen", "permen", "wavelet_ent", "hht_ent", "hurst",
             "rqa_rr", "rqa_det", "rqa_lam")
ENDPOINTS = (["rate_pyramidal", "rate_interneuron", "isi_cv_pyramidal", "isi_cv_interneuron",
              "power_delta", "power_theta", "power_beta", "power_gamma"]
             + [f"ppc_{b}_{ct}" for ct in CLASSES for b in ("theta", "gamma")]
             + [f"sfc_eq_{b}_{ct}" for ct in CLASSES for b in ("theta", "gamma")]
             + ["pac_mi", "ratio_10hz", "ratio_20hz"] + list(NONLINEAR))
N_SPLITS = 200


def holm(ps):
    ps = np.asarray(ps, float)
    out = np.full(ps.size, np.nan)
    ok = np.isfinite(ps)
    m = ps.size
    order = np.argsort(np.where(ok, ps, np.inf))
    running = 0.0
    for rank, i in enumerate(order):
        if not ok[i]:
            break
        running = max(running, min(1.0, (m - rank) * ps[i]))
        out[i] = running
    return out


def bh(ps, m):
    ps = np.asarray(ps, float)
    out = np.full(ps.size, np.nan)
    ok = np.where(np.isfinite(ps))[0]
    order = ok[np.argsort(ps[ok])]
    prev = 1.0
    for rank in range(len(order) - 1, -1, -1):
        i = order[rank]
        prev = min(prev, ps[i] * m / (rank + 1))
        out[i] = min(prev, 1.0)
    return out


def balanced_reml(y):
    n, k = y.shape
    means = y.mean(axis=0)
    res = y - means
    icpt = res.mean(axis=1)
    ms_between = k * (icpt @ icpt) / (n - 1)
    sigma2 = np.square(res - icpt[:, None]).sum() / ((n - 1) * (k - 1))
    tau2 = (ms_between - sigma2) / k
    if tau2 <= 0:
        tau2 = 0.0
        sigma2 = np.square(res).sum() / (k * (n - 1))
    return means, float(sigma2), float(tau2)


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def num(v):
    return np.nan if v in (None, "", "None") else float(v)


def phase_table(rows, reps):
    val = {(int(r["repeat"]), r["phase"]): r for r in rows}
    return {k: np.array([[num(val[(r, p)].get(k)) for p in PHASES] for r in reps]) for k in ENDPOINTS}


def contrasts(tab, reps):
    out, summary = [], []
    for k, y in tab.items():
        for j, p in enumerate(PHASES):
            v = y[:, j][np.isfinite(y[:, j])]
            summary.append(dict(metric=k, phase=p, n=int(v.size), mean=float(v.mean()) if v.size else None,
                                sd=float(v.std(ddof=1)) if v.size > 1 else None,
                                sem=float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None))
        complete = np.isfinite(y).all()
        if complete:
            means, sigma2, tau2 = balanced_reml(y)
        rows = []
        for j, p in enumerate(LATER, start=1):
            d = y[:, j] - y[:, 0]
            ok = np.isfinite(d)
            row = dict(metric=k, contrast=f"{p}-initial", n=int(ok.sum()))
            if ok.sum() < len(reps):
                row.update(status="undefined (no events in a phase)", mean_difference=None, p=np.nan)
                rows.append(row)
                continue
            row.update(mean_initial=float(y[:, 0].mean()), mean_phase=float(y[:, j].mean()),
                       mean_difference=float(d.mean()), ratio=float(y[:, j].mean() / y[:, 0].mean()) if y[:, 0].mean() else None,
                       n_positive=int((d > 0).sum()), n_negative=int((d < 0).sum()), n_zero=int((d == 0).sum()))
            if np.ptp(d) > 0:
                t = stats.ttest_1samp(d, 0.0)
                row.update(t=float(t.statistic), p=float(t.pvalue), dz=float(d.mean() / d.std(ddof=1)), status="ok")
            else:
                row.update(p=np.nan, status="identical differences" if d[0] == 0 else "no variation")
            if complete:
                c = np.zeros(len(PHASES))
                c[0], c[j] = -1.0, 1.0
                beta = float(means @ c)
                se = float(np.sqrt(sigma2 * (c @ c) / len(reps)))
                logp = float(np.log(2) + stats.norm.logsf(abs(beta / se))) if se > 0 else np.nan
                row.update(reml_estimate=beta, reml_se=se, reml_tau2=tau2, reml_sigma2=sigma2,
                           wald_log10_p=logp / np.log(10), wald_p=float(np.exp(logp)) if np.exp(logp) > 0 else np.nan)
            rows.append(row)
        for row, ph in zip(rows, holm([r.get("p", np.nan) for r in rows])):
            row["p_holm"] = ph
        for row, ph in zip(rows, holm([10 ** r["wald_log10_p"] if "wald_log10_p" in r else np.nan for r in rows])):
            row["wald_p_holm"] = ph if ph > 0 else np.nan
        out.extend(rows)
    for p in LATER:
        sel = [r for r in out if r["metric"] in NONLINEAR and r["contrast"] == f"{p}-initial"]
        ps = [r.get("p", np.nan) if r["metric"] != "rqa_rr" else np.nan for r in sel]
        for r, q in zip(sel, bh(ps, len(NONLINEAR))):
            r["q_bh13"] = q
    return out, summary


def unique_mean(x, y):
    order = np.argsort(x)
    x, y = x[order], y[order]
    ux, inv = np.unique(x, return_inverse=True)
    uy = np.bincount(inv, weights=y) / np.bincount(inv)
    return ux, uy


def same_wraps(tc_rows, reps, label):
    """Recovery minus degradation at the wrap counts covered by both phases, per repeat and class."""
    rows, curves = [], {}
    grids = {"pyramidal": np.arange(2.0, 16.01, 0.25), "interneuron": np.arange(2.0, 8.001, 0.1)}
    pairs = (("pyramidal", "pyramidal"), ("interneuron", "interneuron"), ("interneuron", "pyramidal"))
    for ct, wc in pairs:
        name = ct if ct == wc else f"{ct}_by_{wc}_wraps"
        diffs, halves = [], []
        curves[name] = {"grid": grids[wc], "degradation": [], "recovery": []}
        for r in reps:
            sel = {p: [x for x in tc_rows if int(x["repeat"]) == r and x["phase"] == p] for p in ("degradation", "recovery")}
            fx = {}
            for p, xs in sel.items():
                w = np.array([float(x[f"wraps_{wc}"]) for x in xs])
                v = np.array([float(x[f"rate_{ct}"]) for x in xs])
                fx[p] = unique_mean(w, v)
                g = grids[wc]
                inside = (g >= fx[p][0].min()) & (g <= fx[p][0].max())
                curves[name][p].append(np.where(inside, np.interp(g, *fx[p]), np.nan))
            lo = max(fx["degradation"][0].min(), fx["recovery"][0].min())
            hi = min(fx["degradation"][0].max(), fx["recovery"][0].max())
            g = np.linspace(lo, hi, 400)
            diffs.append(float(np.mean(np.interp(g, *fx["recovery"]) - np.interp(g, *fx["degradation"]))))
            halves.append((lo, hi))
        d = np.array(diffs)
        t = stats.ttest_1samp(d, 0.0)
        rows.append(dict(bins=label, cell_class=name, n=len(reps), mean_difference_hz=float(d.mean()),
                         sd=float(d.std(ddof=1)), n_positive=int((d > 0).sum()), n_negative=int((d < 0).sum()),
                         t=float(t.statistic), p=float(t.pvalue),
                         common_wraps_min=float(np.mean([h[0] for h in halves])),
                         common_wraps_max=float(np.mean([h[1] for h in halves])),
                         per_repeat=";".join(f"{x:.4f}" for x in d)))
    return rows, curves


def half_output(tc_rows, phase_rows, reps):
    """Mean pyramidal wraps at which the binned rate crosses half of the initial-phase rate."""
    out = []
    for r in reps:
        base = next(float(x["rate_pyramidal"]) for x in phase_rows if int(x["repeat"]) == r and x["phase"] == "initial")
        row = dict(repeat=r, initial_rate=base)
        for p in ("degradation", "recovery"):
            xs = [x for x in tc_rows if int(x["repeat"]) == r and x["phase"] == p]
            w, v = unique_mean(np.array([float(x["wraps_pyramidal"]) for x in xs]),
                               np.array([float(x["rate_pyramidal"]) for x in xs]))
            g = np.linspace(w.min(), w.max(), 2000)
            f = np.interp(g, w, v)
            above = f >= 0.5 * base
            row[f"half_wraps_{p}"] = float(g[np.argmax(above)]) if above.any() and not above.all() else np.nan
        out.append(row)
    return out


def axon_threshold(data, reps, min_bins=20):
    """Distal rate of single pyramidal axons by their own wrap count, degradation and recovery."""
    rate = {p: np.full((len(reps), 17), np.nan) for p in ("degradation", "recovery")}
    for i, r in enumerate(reps):
        with np.load(data / f"repeat{r}.npz") as z:
            for p in rate:
                c, b = z[f"axon_counts_{p}"], z[f"axon_bins_{p}"]
                ok = b >= min_bins
                rate[p][i, ok] = c[ok] / b[ok] / 0.1
    rows = []
    for w in range(2, 17):
        row = dict(wraps=w)
        for p in rate:
            v = rate[p][:, w]
            v = v[np.isfinite(v)]
            row.update({f"{p}_n": int(v.size), f"{p}_mean_hz": float(v.mean()) if v.size else None,
                        f"{p}_sem_hz": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None})
        rows.append(row)
    both = np.isfinite(rate["degradation"]) & np.isfinite(rate["recovery"])
    d = np.array([np.mean((rate["recovery"][i] - rate["degradation"][i])[both[i]]) for i in range(len(reps))])
    t = stats.ttest_1samp(d, 0.0)
    test = dict(mean_difference_hz=float(d.mean()), n_positive=int((d > 0).sum()), n_negative=int((d < 0).sum()),
                p=float(t.pvalue), per_repeat=";".join(f"{x:.4f}" for x in d))
    return rows, test, rate


def manifold(data, reps, rng):
    feats = {r: {} for r in reps}
    for r in reps:
        with np.load(data / f"repeat{r}.npz") as z:
            for p in PHASES:
                feats[r][p] = np.asarray(z[f"pop_{p}"], float)
    X = np.vstack([feats[r][p] for r in reps for p in PHASES])
    sc = StandardScaler().fit(X)
    pca = PCA(n_components=3, svd_solver="full").fit(sc.transform(X))
    proj = {r: {p: pca.transform(sc.transform(feats[r][p])) for p in PHASES} for r in reps}
    rows = []
    for r in reps:
        init = proj[r]["initial"]
        null = []
        for _ in range(N_SPLITS):
            idx = rng.permutation(len(init))
            a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
            null.append(np.linalg.norm(init[a].mean(0) - init[b].mean(0)))
        null = float(np.median(null))
        half = len(init) // 2
        contiguous = float(np.linalg.norm(init[:half].mean(0) - init[half:].mean(0)))
        row = dict(repeat=r, split_half_null=null, contiguous_halves=contiguous,
                   ratio_contiguous_halves=contiguous / null)
        for p in LATER:
            dist = float(np.linalg.norm(proj[r][p].mean(0) - init.mean(0)))
            row[f"distance_{p}"] = dist
            row[f"ratio_{p}"] = dist / null
        rows.append(row)
    traj = {p: np.mean([proj[r][p] for r in reps], axis=0) for p in PHASES}
    return rows, pca.explained_variance_ratio_, traj, feats


def decode(feats, reps, kernel="rbf"):
    folds, conf = [], np.zeros((len(PHASES), len(PHASES)))
    for held in reps:
        Xtr = np.vstack([feats[r][p] for r in reps if r != held for p in PHASES])
        ytr = np.concatenate([[i] * len(feats[r][p]) for r in reps if r != held for i, p in enumerate(PHASES)])
        Xte = np.vstack([feats[held][p] for p in PHASES])
        yte = np.concatenate([[i] * len(feats[held][p]) for i, p in enumerate(PHASES)])
        sc = StandardScaler().fit(Xtr)
        clf = SVC(kernel=kernel, C=1.0, gamma="scale").fit(sc.transform(Xtr), ytr)
        pred = clf.predict(sc.transform(Xte))
        folds.append(float(np.mean(pred == yte)))
        for a, b in zip(yte, pred):
            conf[a, b] += 1
    return dict(kernel=kernel, accuracy=float(np.mean(folds)), sd=float(np.std(folds, ddof=1)), per_fold=folds,
                confusion_counts=conf.tolist(), confusion_rows=(conf / conf.sum(axis=1, keepdims=True)).tolist(),
                chance=1.0 / len(PHASES))


def main():
    data = Path(sys.argv[1])
    out = data / "stats"
    out.mkdir(exist_ok=False)
    rows = read_csv(data / "phase_metrics.csv")
    reps = sorted({int(r["repeat"]) for r in rows})
    tab = phase_table(rows, reps)
    con, summ = contrasts(tab, reps)
    write_csv(out / "phase_contrasts.csv", con)
    write_csv(out / "phase_summary.csv", summ)

    hyst, curves = [], {}
    for width in (500, 100):
        tc = read_csv(data / f"timecourse_{width}ms.csv")
        h, c = same_wraps(tc, reps, f"{width} ms")
        hyst.extend(h)
        curves[width] = c
        write_csv(out / f"half_output_{width}ms.csv", half_output(tc, rows, reps))
    write_csv(out / "same_wraps.csv", hyst)
    np.savez_compressed(out / "same_wraps_curves.npz",
                        **{f"{w}_{ct}_{k}": np.asarray(v) for w, c in curves.items() for ct, d in c.items() for k, v in d.items()})

    ax_rows, ax_test, ax_rate = axon_threshold(data, reps)
    write_csv(out / "axon_rate_by_wraps.csv", ax_rows)
    (out / "axon_recovery_minus_degradation.json").write_text(json.dumps(ax_test, indent=2), encoding="utf-8")
    np.savez_compressed(out / "axon_rate_by_wraps.npz", **ax_rate)
    print("single pyramidal axons, distal rate by own wraps (degradation / recovery, Hz):")
    for row in ax_rows:
        print(f"  {row['wraps']:2d}: {row['degradation_mean_hz'] if row['degradation_mean_hz'] is not None else float('nan'):5.2f} / "
              f"{row['recovery_mean_hz'] if row['recovery_mean_hz'] is not None else float('nan'):5.2f}")
    print(f"  recovery - degradation over common wraps: {ax_test['mean_difference_hz']:+.3f} Hz "
          f"({ax_test['n_positive']}/{ax_test['n_negative']}, p = {ax_test['p']:.3g})")

    rng = np.random.default_rng(20261220)
    man, evr, traj, feats = manifold(data, reps, rng)
    write_csv(out / "manifold_distances.csv", man)
    np.savez_compressed(out / "manifold_trajectory.npz", evr=evr, **{p: traj[p] for p in PHASES})
    dec = {k: decode(feats, reps, k) for k in ("rbf", "linear")}
    (out / "decoding.json").write_text(json.dumps(dec, indent=2), encoding="utf-8")

    key = ["rate_pyramidal", "rate_interneuron", "power_delta", "power_theta", "power_beta", "power_gamma"]
    for r in con:
        if r["metric"] in key:
            print(f"{r['metric']:<18} {r['contrast']:<20} diff {r.get('mean_difference') or 0:9.3f} "
                  f"{r.get('n_positive', '-')}/{r.get('n_negative', '-')} p_holm {r.get('p_holm', np.nan):.3g} "
                  f"wald_holm {r.get('wald_p_holm', np.nan):.3g}")
    for h in hyst:
        print(f"same wraps {h['bins']} {h['cell_class']}: {h['mean_difference_hz']:+.3f} Hz "
              f"({h['n_positive']}/{h['n_negative']}, p = {h['p']:.3g})")
    print("PCA explained variance", np.round(evr, 3))
    for p in (*LATER, "contiguous_halves"):
        v = np.array([m[f"ratio_{p}"] for m in man])
        print(f"centroid distance / split-half null, {p}: median {np.median(v):.2f}, range {v.min():.2f}-{v.max():.2f}")
    for k, d in dec.items():
        print(f"decoding {k}: {100 * d['accuracy']:.1f} +- {100 * d['sd']:.1f}% (chance 20%); recall "
              + ", ".join(f"{p} {100 * d['confusion_rows'][i][i]:.0f}%" for i, p in enumerate(PHASES)))


if __name__ == "__main__":
    main()
