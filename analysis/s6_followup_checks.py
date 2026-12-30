"""Read-only follow-up on the 8 continuous-wrap S6 repeats.

python s6_followup_checks.py RUN_ROOT PHASE_DIR

1. Degradation against recovery at the same pyramidal wrap count, in 100 ms bins aligned to the
   updates (one wrap state per bin), with the bin's own update and with the previous one.
2. Phase-window check with the length control: a contrast counts as start-specific when removing the
   first 200 ms raises a flag that the equally short [a, a+4800) window does not.
"""
import os
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

AUDIT = Path(os.environ.get("RESULTS", "results"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures" / "S6"))
import phase_edge_check as pec  # noqa: E402

BIN_MS = 100.0
WRAP_EDGES = np.arange(2.5, 10.01, 0.5)


def curve(rate, wraps):
    out = np.full(WRAP_EDGES.size - 1, np.nan)
    idx = np.digitize(wraps, WRAP_EDGES) - 1
    for b in range(out.size):
        m = idx == b
        if m.any():
            out[b] = rate[m].mean()
    return out


def half_point(rate, wraps, half):
    c = curve(rate, wraps)
    mids = 0.5 * (WRAP_EDGES[:-1] + WRAP_EDGES[1:])
    ok = np.isfinite(c)
    c, mids = c[ok], mids[ok]
    for i in range(c.size - 1):
        if (c[i] - half) * (c[i + 1] - half) <= 0 and c[i] != c[i + 1]:
            return mids[i] + (half - c[i]) / (c[i + 1] - c[i]) * (mids[i + 1] - mids[i])
    return np.nan


def same_wraps(root):
    print("1. Degradation against recovery at the same pyramidal wraps (100 ms bins, 0.5-wrap classes 2.5-10)")
    res = {0: [], 1: []}
    halves = {0: [], 1: []}
    for r in range(1, 9):
        cells, _, _ = pec.load_run(root, r)
        data = root / f"r{r}" / f"sim_run_{r}_csds" / "data"
        with np.load(data / "rev_wrap_counts_csds.npz", allow_pickle=False) as z:
            t_upd = np.asarray(z["time_ms"], float)
            layers = np.asarray(z["layers"], float)
            types = z["cell_type"].astype(str)
        wp = layers[:, types == "pyramidal"].mean(axis=1)
        trains = cells["pyramidal"]
        base = sum(int(((s >= 200) & (s < 5000)).sum()) for s in trains) / len(trains) / 4.8
        for lag in (0, 1):
            seg = {}
            for name, a in (("degradation", 5000.0), ("recovery", 15000.0)):
                starts = a + BIN_MS * np.arange(50)
                rate = np.array([sum(int(((s >= t) & (s < t + BIN_MS)).sum()) for s in trains) / len(trains) / 0.1
                                 for t in starts])
                k = np.searchsorted(t_upd, starts) - lag
                seg[name] = (rate, wp[k])
            cd, cr = curve(*seg["degradation"]), curve(*seg["recovery"])
            both = np.isfinite(cd) & np.isfinite(cr)
            res[lag].append(float(np.mean(cr[both] - cd[both])))
            halves[lag].append((half_point(*seg["degradation"], 0.5 * base), half_point(*seg["recovery"], 0.5 * base)))
    for lag in (0, 1):
        d = np.array(res[lag])
        h = np.array(halves[lag])
        dh = h[:, 1] - h[:, 0]
        label = "own update" if lag == 0 else "previous update (100 ms earlier)"
        print(f"  wraps from the {label}:")
        print(f"    rate recovery - degradation at matched wraps: {d.mean():+.3f} Hz, +/- {int((d > 0).sum())}/{int((d < 0).sum())},"
              f" paired p = {stats.ttest_1samp(d, 0).pvalue:.3g}")
        print(f"    half-output wraps: degradation {np.nanmean(h[:, 0]):.2f}, recovery {np.nanmean(h[:, 1]):.2f},"
              f" difference {np.nanmean(dh):+.2f} (+/- {int((dh > 0).sum())}/{int((dh < 0).sum())},"
              f" p = {stats.ttest_1samp(dh[np.isfinite(dh)], 0).pvalue:.3g})")


def flags(full, alt):
    f, a = full[np.isfinite(full) & np.isfinite(alt)], alt[np.isfinite(full) & np.isfinite(alt)]
    if f.size == 0:
        return set()
    out = set()
    fm, am = f.mean(), a.mean()
    if np.sign(fm) != np.sign(am):
        out.add("sign")
    agree_f = (f > 0).sum() if fm > 0 else (f < 0).sum()
    agree_a = (a > 0).sum() if fm > 0 else (a < 0).sum()
    if agree_f - agree_a >= 2:
        out.add("direction_count")
    if fm != 0 and abs(am / fm - 1) > 0.2:
        out.add("size>20%")
    if f.size >= 3 and np.ptp(f) > 0 and np.ptp(a) > 0:
        pf, pa = stats.ttest_1samp(f, 0).pvalue, stats.ttest_1samp(a, 0).pvalue
        if (pf < 0.05) != (pa < 0.05):
            out.add("p_crosses_0.05")
    return out


def family(metric):
    for key, name in (("rate_", "rate"), ("spikes_", "rate"), ("event_rate", "rate"), ("power_", "band power"),
                      ("ratio_", "10/20 Hz ratio"), ("ppc_", "PPC"), ("sfc_", "SFC"), ("pac", "PAC")):
        if metric.startswith(key):
            return name
    return "nonlinear"


def edge_check(phase_dir):
    print("\n2. Phase-window check with the length control")
    with (phase_dir / "window_metrics.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    metrics = [k for k in rows[0] if k not in pec.KEYS]
    val = {(int(x["repeat"]), x["phase"], x["variant"]): x for x in rows}
    reps = sorted({int(x["repeat"]) for x in rows})

    def arr(m, p, v):
        return np.array([np.nan if val[(r, p, v)][m] in ("", "None") else float(val[(r, p, v)][m]) for r in reps])

    n_flag = n_start = n_estimable = 0
    fam = Counter()
    contrast = Counter()
    for m in metrics:
        for a, b in pec.CONTRASTS:
            full = arr(m, a, "full") - arr(m, b, "full")
            early = arr(m, a, "trimmed") - arr(m, b, "trimmed")
            late = arr(m, a, "tail") - arr(m, b, "tail")
            if not np.isfinite([full, early, late]).all():
                continue
            n_estimable += 1
            trim = flags(full, early)
            tail = flags(full, late)
            if trim:
                n_flag += 1
                if not tail:
                    n_start += 1
                    fam[family(m)] += 1
                    contrast[f"{a}-{b}"] += 1
    print(f"  flagged when the first 200 ms are removed: {n_flag} of {n_estimable} estimable "
          f"({len(metrics) * len(pec.CONTRASTS)} planned)")
    print(f"  not reproduced by the equally short window (start-specific): {n_start}")
    print(f"  start-specific by family: {dict(fam)}")
    print(f"  start-specific by contrast: {dict(contrast)}")


if __name__ == "__main__":
    same_wraps(Path(sys.argv[1]))
    edge_check(Path(sys.argv[2]))
