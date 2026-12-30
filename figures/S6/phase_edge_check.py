"""S6 robustness: drop the first 200 ms of every phase and recompute.

python phase_edge_check.py <production/network/dynamic> <new-output-dir> [--repeats 1 2 ...]

Read only. At the first update of the degradation phase (5000 ms) most axons
lose one wrap at the same time. Each phase window is analysed as a separate
recording, as in S5, so no band-pass filter crosses a phase boundary.
Variants of the four later phases: full [a, a+5000), trimmed [a+200, a+5000)
and a length control [a, a+4800); the initial phase is [200, 5000) in all three.
Field metrics use channel 0 after the 400 Hz low-pass; nonlinear descriptors
use the S5 100 Hz low-pass and 250 Hz output.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "analysis"), str(HERE.parent / "S5")]
import nonlinear_dynamics_extra as nde  # noqa: E402
import spike_lfp_metrics as slm  # noqa: E402
from spike_train_qc import collapse_hard_refractory  # noqa: E402

BATCH = "dynamic"
BATCHES = {BATCH}
FS = 40000
PER_MS = FS // 1000
RECORD_MS, DISCARD_MS, EDGE_MS, UPDATE_MS = 25000.0, 200.0, 200.0, 100.0
PHASES = ("initial", "degradation", "minimum", "recovery", "final")
STARTS = (0.0, 5000.0, 10000.0, 15000.0, 20000.0)
VARIANTS = ("full", "trimmed", "tail")
CLASSES = (("pyramidal", "axon"), ("interneuron", "soma"))
CONTRASTS = (("degradation", "initial"), ("minimum", "initial"), ("recovery", "initial"),
             ("final", "initial"), ("minimum", "degradation"), ("recovery", "minimum"),
             ("final", "recovery"))
KEYS = ("repeat", "phase", "variant", "t0_ms", "t1_ms")


def windows():
    for p, a in zip(PHASES, STARTS):
        if a < DISCARD_MS:
            for v in VARIANTS:
                yield p, v, DISCARD_MS, a + 5000.0
        else:
            yield p, "full", a, a + 5000.0
            yield p, "trimmed", a + EDGE_MS, a + 5000.0
            yield p, "tail", a, a + 5000.0 - EDGE_MS


def load_run(root, r):
    run = root / f"r{r}" / f"sim_run_{r}_csds"
    data = run / "data"
    if not (run / "run_done.json").is_file():
        raise FileNotFoundError(f"Run not finished: {run}")
    manifest = json.loads((run / "run_manifest.json").read_text())
    verified = json.loads((run.parent / "verified.json").read_text())
    if (verified["kind"] != "production" or verified["protocol"] != manifest["switches"]["protocol"]
            or verified["code"] != manifest["environment"]["NIMG_REV_CODE_DIGEST"]
            or not manifest["switches"]["NIMG_REV_S6_CONTINUOUS_WRAPS"]
            or manifest["switches"]["NIMG_REV_MYELIN_HOLD"] is not None
            or manifest["num_cells"] != 500 or manifest["repeat"] != r):
        raise ValueError(f"Not a verified CA1 trajectory: {run}")
    src = loadmat(data / "sim_spike_trains_csds.mat", squeeze_me=False)
    check = loadmat(data / "spikes_by_type_csds.mat", squeeze_me=True)
    for source in (src, check, manifest["event_detection"]):
        if (np.asarray(source["soma_threshold_mV"]).item() != -20
                or np.asarray(source["axon_threshold_mV"]).item() != 0):
            raise ValueError(f"Mixed soma and axon thresholds: {run}")
    if not math.isclose(float(np.asarray(src["total_time_ms"]).item()), RECORD_MS, abs_tol=1e-4):
        raise ValueError(f"Unexpected record length: {data}")
    cells = {}
    for ct, site in CLASSES:
        used = np.asarray(src[f"source_used_{ct}"]).ravel()
        raw = src[f"spike_times_{ct}_ms"]
        n = manifest["network"]["cell_type_counts"][ct]
        if (used.size != 1 or str(used[0]) != site or raw.dtype != object or raw.size != n
                or int(check[f"n_cells_{ct}"]) != n):
            raise ValueError(f"Unexpected event site or population: {data}, {ct}")
        trains = []
        for i, train in enumerate(raw.ravel()):
            st = np.asarray(train, dtype=float).ravel()
            if not np.array_equal(st, np.ravel(check[f"spikes_percell_{ct}_{i}_ms"])):
                raise ValueError(f"Event sources disagree: {data}, {ct} #{i}")
            if not np.isfinite(st).all() or np.any(st < 0) or np.any(st > RECORD_MS + 1e-4):
                raise ValueError(f"Invalid {ct} event time: {data}")
            # 24999.999999997 ms is the record endpoint, not an extra event.
            st = np.round(st, 6)
            trains.append(collapse_hard_refractory(st[(st >= DISCARD_MS) & (st < RECORD_MS)]))
        cells[ct] = trains
    lfp = loadmat(data / "lfp_signals_csds.mat", squeeze_me=True)
    n = int(RECORD_MS) * PER_MS + 1
    t = np.asarray(lfp["time"], dtype=float)
    if t.shape != (n,) or not np.allclose(t, np.arange(n) / PER_MS, rtol=0, atol=1e-5):
        raise ValueError(f"Unexpected LFP clock: {data}")
    raw = np.asarray(lfp["raw_lfp"])
    if raw.shape != (4, n) or not np.array_equal(raw, lfp["noisy_lfp"]):
        raise ValueError(f"Check LFP channels or synthetic noise: {data}")
    info = dict(repeat=r, commit=manifest.get("git", {}).get("commit"),
                structure_sha1=manifest["network"].get("structure_sha1"),
                **manifest["network"]["cell_type_counts"])
    return cells, raw[0].astype(float), info


def _finite(v):
    return float(v) if v is not None and np.isfinite(v) else None


def filtered_window(raw, t0, t1):
    """Filter only the analysis interval, so neither phase nor trimming edges leak in."""
    i0, i1 = int(round(t0 * PER_MS)), int(round(t1 * PER_MS))
    field = slm._lowpass(raw[i0:i1], slm.LFP_ARTIFACT_LOWPASS_HZ, FS)
    return field - field.mean()


def window_metrics(raw, lp100, cells, t0, t1):
    i0, i1 = int(round(t0 * PER_MS)), int(round(t1 * PER_MS))
    lfp = filtered_window(raw, t0, t1)
    t = np.arange(lfp.size) / PER_MS
    dur_s = (t1 - t0) / 1000.0
    sp = {ct: [s[(s >= t0) & (s < t1)] - t0 for s in trains] for ct, trains in cells.items()}
    out = {}
    for ct, trains in sp.items():
        k = sum(a.size for a in trains)
        out[f"spikes_{ct}"] = k
        out[f"rate_{ct}"] = k / len(trains) / dur_s
    out["event_rate"] = (out["spikes_pyramidal"] + out["spikes_interneuron"]) / dur_s
    psd = slm.metric_psd(lfp, FS)
    f, pxx = psd["f"], psd["pxx"]
    if not np.allclose(f, np.arange(f.size), rtol=0, atol=1e-9):
        raise ValueError("Unexpected Welch frequency grid")
    out.update({f"power_{b}": v for b, v in psd["band_power"].items()})
    for hz in (10, 20):
        out[f"ratio_{hz}hz"] = float(pxx[hz] / np.median(pxx[[hz - 3, hz - 2, hz - 1, hz + 1, hz + 2, hz + 3]]))
    for ct, bands in slm.metric_phase_locking(sp, lfp, t, FS).items():
        for band, d in bands.items():
            out[f"ppc_{band}_{ct}"] = _finite(d["ppc"]) if d["n"] >= 2 else None
    out["pac_mi"] = _finite(slm.metric_pac(lfp, FS)["mi"])
    for ct, d in slm.metric_sfc(sp, lfp, t, FS).items():
        for band, (lo, hi) in (("theta", (4.0, 12.0)), ("gamma", (30.0, 80.0))):
            m = (d["f"] >= lo) & (d["f"] < hi)
            out[f"sfc_{band}_{ct}"] = float(d["sfc"][m].mean()) if d["sfc"].size else None
    sig = sosfiltfilt(lp100, raw[i0:i1])[::FS // 250]
    sig = sig - sig.mean()
    rqa = nde.rqa_metrics(sig)
    nonlinear = dict(sampen=nde.sample_entropy(sig), hfd=nde.higuchi_fd(sig),
                     lzc=nde.lempel_ziv_complexity(sig), plzc=nde.permutation_lzc(sig),
                     shannon=nde.shannon_entropy(sig), apen=nde.approximate_entropy(sig),
                     permen=nde.permutation_entropy(sig), wavelet_ent=nde.wavelet_entropy(sig),
                     hht_ent=nde.hht_spectral_entropy(sig, 250), hurst=nde.hurst_exponent(sig),
                     rqa_rr=rqa["rr"], rqa_det=rqa["det"], rqa_lam=rqa["lam"])
    out.update({k: _finite(v) for k, v in nonlinear.items()})
    return out


def _jump(field, tc, w_ms):
    i, w = int(round(tc * PER_MS)), int(round(w_ms * PER_MS))
    return float(field[i:i + w].mean() - field[i - w:i].mean())


def _rate(cells, ct, t0, t1):
    k = sum(int(((s >= t0) & (s < t1)).sum()) for s in cells[ct])
    return k / len(cells[ct]) / ((t1 - t0) / 1000.0)


def transitions(field, cells, r):
    """Field step at each phase boundary against 47 ordinary updates before it."""
    rows = []
    for p, a in zip(PHASES[1:], STARTS[1:]):
        ctrl = np.array([_jump(field, a - k * UPDATE_MS, 50.0) for k in range(1, 48)])
        mad = 1.4826 * np.median(np.abs(ctrl - np.median(ctrl)))
        step = _jump(field, a, 50.0)
        i = int(round(a * PER_MS))
        row = dict(repeat=r, boundary_ms=a, phase=p, field_step_uV=step,
                   step_robust_z=(step - np.median(ctrl)) / mad if mad > 0 else None,
                   step_over_sd=step / field[i - int(4800 * PER_MS):i].std())
        for ct in cells:
            row[f"{ct}_before_200"] = _rate(cells, ct, a - 200.0, a)
            row[f"{ct}_first_200"] = _rate(cells, ct, a, a + 200.0)
            row[f"{ct}_200_1000"] = _rate(cells, ct, a + 200.0, a + 1000.0)
        rows.append(row)
    return rows


def update_locked(field, r):
    """Mean 20 ms field step at the regular 100 ms updates and at the midpoints between them."""
    rows = []
    for p, a in zip(PHASES, STARTS):
        first = 3 if a < DISCARD_MS else 1
        at = np.array([_jump(field, a + k * UPDATE_MS, 20.0) for k in range(first, 50)])
        mid = np.array([_jump(field, a + k * UPDATE_MS + 50.0, 20.0) for k in range(first, 50)])
        se = math.sqrt(at.var(ddof=1) / at.size + mid.var(ddof=1) / mid.size)
        rows.append(dict(repeat=r, phase=p, n_updates=at.size, update_step_uV=at.mean(),
                         midpoint_step_uV=mid.mean(), update_abs_uV=np.abs(at).mean(),
                         midpoint_abs_uV=np.abs(mid).mean(),
                         z=(at.mean() - mid.mean()) / se if se > 0 else None))
    return rows


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _arr(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _rel(new, ref):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ref != 0, (new - ref) / np.abs(ref), np.nan)


def _summ(d):
    d = d[np.isfinite(d)]
    if d.size == 0:
        return dict(n=0, mean=None, pos=0, neg=0, tie=0, p=None)
    p = None
    if d.size >= 3 and np.ptp(d) > 0:
        p = float(stats.ttest_1samp(d, 0.0).pvalue)
    return dict(n=int(d.size), mean=float(d.mean()), pos=int((d > 0).sum()), neg=int((d < 0).sum()),
                tie=int((d == 0).sum()), p=p)


def compare(rows, repeats):
    metrics = [k for k in rows[0] if k not in KEYS]
    val = {(x["repeat"], x["phase"], x["variant"]): x for x in rows}
    get = lambda m, p, v: _arr([val[(r, p, v)][m] for r in repeats])
    phase_rows, contrast_rows = [], []
    for m in metrics:
        for p in PHASES[1:]:
            full = get(m, p, "full")
            row = dict(metric=m, phase=p, n=int(np.isfinite(full).sum()),
                       mean_full=_finite(np.nanmean(full)) if np.isfinite(full).any() else None)
            for v in ("trimmed", "tail"):
                new = get(m, p, v)
                rel = _rel(new, full)
                rel = rel[np.isfinite(rel)]
                row[f"mean_{v}"] = _finite(np.nanmean(new)) if np.isfinite(new).any() else None
                row[f"median_rel_{v}"] = float(np.median(rel)) if rel.size else None
                row[f"max_abs_rel_{v}"] = float(np.abs(rel).max()) if rel.size else None
            phase_rows.append(row)
        for a, b in CONTRASTS:
            full = _summ(get(m, a, "full") - get(m, b, "full"))
            trim = _summ(get(m, a, "trimmed") - get(m, b, "trimmed"))
            tail = _summ(get(m, a, "tail") - get(m, b, "tail"))
            flags = []
            if full["mean"] is not None and trim["mean"] is not None:
                if np.sign(full["mean"]) != np.sign(trim["mean"]):
                    flags.append("sign")
                agree_full = full["pos"] if full["mean"] > 0 else full["neg"]
                agree_trim = trim["pos"] if full["mean"] > 0 else trim["neg"]
                if agree_full - agree_trim >= 2:
                    flags.append("direction_count")
                if full["mean"] != 0 and abs(trim["mean"] / full["mean"] - 1) > 0.2:
                    flags.append("size>20%")
            if full["p"] is not None and trim["p"] is not None and (full["p"] < 0.05) != (trim["p"] < 0.05):
                flags.append("p_crosses_0.05")
            contrast_rows.append(dict(
                metric=m, contrast=f"{a}-{b}", n=full["n"], mean_full=full["mean"], mean_trimmed=trim["mean"],
                mean_tail=tail["mean"], pos_neg_tie_full=f"{full['pos']}/{full['neg']}/{full['tie']}",
                pos_neg_tie_trimmed=f"{trim['pos']}/{trim['neg']}/{trim['tie']}",
                p_full=full["p"], p_trimmed=trim["p"], p_tail=tail["p"], flags=";".join(flags)))
    return phase_rows, contrast_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, nargs="+", default=list(range(1, 9)))
    args = parser.parse_args()
    if args.source.name not in BATCHES:
        parser.error(f"Expected one of {sorted(BATCHES)}")
    repeats = sorted(set(args.repeats))
    args.output.mkdir(parents=True, exist_ok=False)
    rows, trans, upd, prov = [], [], [], []
    lp100 = butter(6, 100, fs=FS, output="sos")
    for r in repeats:
        cells, x, info = load_run(args.source, r)
        # Transition diagnostics alone require a continuous signal.
        field = slm._lowpass(x, slm.LFP_ARTIFACT_LOWPASS_HZ, FS)
        initial = None
        for p, v, t0, t1 in windows():
            if p == "initial" and initial is not None:
                m = initial
            else:
                m = window_metrics(x, lp100, cells, t0, t1)
                initial = m if p == "initial" else initial
            rows.append(dict(repeat=r, phase=p, variant=v, t0_ms=t0, t1_ms=t1, **m))
        trans += transitions(field, cells, r)
        upd += update_locked(field, r)
        prov.append(info)
        print(f"r{r} OK", flush=True)
    _write(args.output / "provenance.csv", prov)
    _write(args.output / "window_metrics.csv", rows)
    _write(args.output / "transitions.csv", trans)
    _write(args.output / "update_locked.csv", upd)
    phase_rows, contrast_rows = compare(rows, repeats)
    _write(args.output / "phase_changes.csv", phase_rows)
    _write(args.output / "contrast_changes.csv", contrast_rows)
    flagged = [c for c in contrast_rows if c["flags"]]
    (args.output / "summary.json").write_text(json.dumps(dict(
        repeats=repeats, n_contrasts=len(contrast_rows), n_flagged=len(flagged),
        flagged=flagged), indent=2, allow_nan=False), encoding="utf-8")
    print(f"{len(repeats)} runs; {len(flagged)} of {len(contrast_rows)} contrasts flagged")


if __name__ == "__main__":
    main()
