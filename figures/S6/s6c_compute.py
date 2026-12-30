"""Section 6, continuous wrap mapping: per-phase readouts, time-resolved rates and population descriptors.

python s6c_compute.py RUN_ROOT PHASE_EDGE_DIR OUT_DIR [--workers 8]

RUN_ROOT is production/network/dynamic (r1..r8). PHASE_EDGE_DIR holds window_metrics.csv written by
phase_edge_check.py for the same runs; its full-window rows supply PPC, PAC and the 13 nonlinear
descriptors, computed with the static-network functions. Spikes follow phase_edge_check.load_run:
[0, 200) ms discarded, 3 ms counting rule, both event sites checked against the second spike file.
Phase windows: [200, 5000) ms for the initial phase, [a, a + 5000) ms otherwise.
Spike-field coherence is computed after drawing, within each repeat and cell class, as many spikes
(with a complete +-128 ms segment) as in the sparsest phase with events; the spectra of N_DRAWS draws
are averaged. In degradation and recovery, every pyramidal axon's distal events in the 100 ms after each
update are tallied by that axon's own wrap count. The record stores wrap columns by increasing cell index,
the order of the pyramidal spike trains; the step from silence at two and three wraps to firing at four
confirms the alignment. Never starts or stops a simulation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase_edge_check as pec  # noqa: E402

slm = pec.slm
FS, PER_MS = pec.FS, pec.PER_MS
PHASES, STARTS = pec.PHASES, pec.STARTS
CLASSES = ("pyramidal", "interneuron")
SFC_HALF_MS = 128.0
SFC_BANDS = {"theta": (4.0, 12.0), "gamma": (30.0, 80.0)}
N_DRAWS = 10
POP_BIN_MS = 50.0
POP_SIGMA_BINS = 2.0
SPEC_FMAX = 30.0
SPEC_BIN_MS = 25.0
REPRESENTATIVE = 1


def phase_windows():
    for p, a in zip(PHASES, STARTS):
        yield p, max(a, pec.DISCARD_MS), a + 5000.0


def restrict(trains, t0, t1):
    return [s[(s >= t0) & (s < t1)] - t0 for s in trains]


def load_wraps(root, r):
    data = root / f"r{r}" / f"sim_run_{r}_csds" / "data"
    with np.load(data / "rev_wrap_counts_csds.npz", allow_pickle=False) as z:
        t = np.asarray(z["time_ms"], float)
        layers = np.asarray(z["layers"], float)
        types = z["cell_type"].astype(str)
    if t.shape != (250,) or not np.allclose(np.diff(t), 100.0):
        raise ValueError(f"Unexpected update record: r{r}")
    return t, {ct: layers[:, types == ct] for ct in CLASSES}


def rate_matrix(trains, dur_ms):
    """Pyramidal rates in 50 ms bins, Gaussian smoothing renormalised at the window edges (as Fig 5)."""
    edges = np.arange(0.0, dur_ms + POP_BIN_MS / 2, POP_BIN_MS)
    R = np.zeros((edges.size - 1, len(trains)))
    for j, st in enumerate(trains):
        if st.size:
            R[:, j] = np.histogram(st, bins=edges)[0] / (POP_BIN_MS / 1000.0)
    rad = int(np.ceil(3 * POP_SIGMA_BINS))
    k = np.exp(-0.5 * (np.arange(-rad, rad + 1) / POP_SIGMA_BINS) ** 2)
    k /= k.sum()
    weight = np.convolve(np.ones(len(R)), k, mode="same")
    for j in range(R.shape[1]):
        R[:, j] = np.convolve(R[:, j], k, mode="same") / weight
    return R


def population_features(R):
    q = np.percentile(R, [25, 50, 75, 90], axis=1).T
    return np.column_stack([R.mean(axis=1), R.std(axis=1), (R > 0.5).mean(axis=1), q])


def equalised_sfc(spikes, lfps, r):
    """spikes[p][ct]: pooled spike times relative to the window; lfps[p]: demeaned window LFP."""
    out = {}
    for ci, ct in enumerate(CLASSES):
        eligible = {}
        for p in PHASES:
            dur = lfps[p].size / PER_MS
            s = spikes[p][ct]
            eligible[p] = s[(s >= SFC_HALF_MS) & (s < dur - SFC_HALF_MS - 1.0 / PER_MS)]
        counts = {p: eligible[p].size for p in PHASES}
        with_events = [c for c in counts.values() if c >= 5]
        n_eq = min(with_events) if with_events else 0
        out[ct] = {"n_eq": n_eq, "counts": counts, "spectra": {}, "bands": {}}
        for pi, p in enumerate(PHASES):
            if n_eq < 5 or counts[p] < 5:
                continue
            t = np.arange(lfps[p].size) / PER_MS
            rng = np.random.default_rng(1000 * r + 10 * ci + pi)
            curves, f_ref = [], None
            for _ in range(N_DRAWS):
                pick = np.sort(rng.choice(eligible[p], size=n_eq, replace=False))
                d = slm.metric_sfc({ct: [pick]}, lfps[p], t, FS, halfwidth_ms=SFC_HALF_MS)[ct]
                if d["n"] != n_eq:
                    raise ValueError(f"r{r} {ct} {p}: {d['n']} segments, expected {n_eq}")
                curves.append(d["sfc"])
                f_ref = d["f"]
            spec = np.mean(curves, axis=0)
            out[ct]["spectra"][p] = (f_ref, spec)
            out[ct]["bands"][p] = {b: float(spec[(f_ref >= lo) & (f_ref < hi)].mean()) for b, (lo, hi) in SFC_BANDS.items()}
    return out


def spectrogram(field):
    """Morlet power of the whole 25 s channel-0 LFP (S5 grid and normalisation), averaged in 25 ms bins."""
    x = slm._bandpass_fft(field - field.mean(), FS, 0.5, 300.0)
    grid = np.logspace(np.log10(0.5), np.log10(300.0), slm.MORLET_N_FREQ)
    freqs = grid[grid <= SPEC_FMAX]
    step = int(round(SPEC_BIN_MS * PER_MS))
    nbin = x.size // step
    power = np.empty((freqs.size, nbin))
    for i, f in enumerate(freqs):
        s = slm.MORLET_W0 * FS / (2.0 * np.pi * f)
        M = int(min(x.size, max(7, 2 * int(np.ceil(4 * s)) + 1)))
        M += 1 - M % 2
        m = slm.morlet2(M, s, w=slm.MORLET_W0)
        m = m / np.sqrt(np.sum(np.abs(m) ** 2) + 1e-20)
        pw = np.abs(slm.fftconvolve(x, m, mode="same")) ** 2
        power[i] = pw[: nbin * step].reshape(nbin, step).mean(axis=1)
    t_s = (np.arange(nbin) + 0.5) * SPEC_BIN_MS / 1000.0
    return freqs, t_s, power


def one_repeat(args):
    root, r, out = args
    root, out = Path(root), Path(out)
    cells, raw, info = pec.load_run(root, r)
    # The continuous field is only for the display spectrogram; every phase
    # statistic uses an independently filtered slice, including equalised SFC.
    field = slm._lowpass(raw, slm.LFP_ARTIFACT_LOWPASS_HZ, FS)
    t_upd, wr = load_wraps(root, r)
    rows, psd, pop, lfps, pooled = [], {}, {}, {}, {}
    f_psd = None
    for p, t0, t1 in phase_windows():
        lfp = pec.filtered_window(raw, t0, t1)
        lfps[p] = lfp
        dur = (t1 - t0) / 1000.0
        sp = {ct: restrict(cells[ct], t0, t1) for ct in CLASSES}
        pooled[p] = {ct: np.sort(np.concatenate(sp[ct])) if sp[ct] else np.array([]) for ct in CLASSES}
        row = dict(repeat=r, phase=p, t0_ms=t0, t1_ms=t1)
        a = STARTS[PHASES.index(p)]
        held = (t_upd >= a) & (t_upd < a + 5000.0)
        for ct in CLASSES:
            k = int(sum(s.size for s in sp[ct]))
            row[f"n_cells_{ct}"] = len(sp[ct])
            row[f"spikes_{ct}"] = k
            row[f"rate_{ct}"] = k / len(sp[ct]) / dur
            row[f"silent_frac_{ct}"] = float(np.mean([s.size == 0 for s in sp[ct]]))
            row[f"wraps_{ct}"] = float(wr[ct][held].mean())
            row[f"wraps_sd_axons_{ct}"] = float(wr[ct][held].mean(axis=0).std(ddof=1))
        isi = slm.metric_isi_cv(sp, min_spikes=3)
        for ct in CLASSES:
            cv = isi[ct]["cv"]
            row[f"isi_cv_{ct}"] = float(cv.mean()) if cv.size else None
            row[f"isi_cv_ncells_{ct}"] = int(cv.size)
        d = slm.metric_psd(lfp, FS)
        f_psd = d["f"] if f_psd is None else f_psd
        if not np.array_equal(f_psd, d["f"]):
            raise ValueError("PSD grid changed between phases")
        psd[p] = d["pxx"]
        row.update({f"power_{b}": float(v) for b, v in d["band_power"].items()})
        pop[p] = population_features(rate_matrix(sp["pyramidal"], t1 - t0))
        rows.append(row)
    sfc = equalised_sfc(pooled, lfps, r)
    for row in rows:
        for ct in CLASSES:
            row[f"sfc_n_eq_{ct}"] = sfc[ct]["n_eq"]
            for b in SFC_BANDS:
                row[f"sfc_eq_{b}_{ct}"] = sfc[ct]["bands"].get(row["phase"], {}).get(b)

    # Each pyramidal axon against its own wrap count: distal events in the 100 ms after each update.
    axon = {}
    for name, (a, b) in (("degradation", (5000.0, 10000.0)), ("recovery", (15000.0, 20000.0))):
        counts, bins = np.zeros(17), np.zeros(17)
        for k, t0 in enumerate(t_upd):
            if a <= t0 < b:
                w = wr["pyramidal"][k].astype(int)
                n = np.array([((s >= t0) & (s < t0 + 100.0)).sum() for s in cells["pyramidal"]], dtype=float)
                np.add.at(counts, w, n)
                np.add.at(bins, w, 1.0)
        axon[f"axon_counts_{name}"], axon[f"axon_bins_{name}"] = counts, bins

    tc = {}
    for width in (500.0, 100.0):
        starts = np.arange(500.0 if width == 500.0 else 200.0, 25000.0, width)
        out_rows = []
        for w0 in starts:
            w1 = w0 + width
            held = (t_upd >= w0) & (t_upd < w1)
            if not held.any():
                continue
            row = dict(repeat=r, t0_ms=w0, phase=PHASES[int(w0 // 5000.0)])
            for ct in CLASSES:
                row[f"rate_{ct}"] = sum(int(((s >= w0) & (s < w1)).sum()) for s in cells[ct]) / len(cells[ct]) / (width / 1000.0)
                row[f"wraps_{ct}"] = float(wr[ct][held].mean())
            out_rows.append(row)
        tc[width] = out_rows

    np.savez_compressed(out / f"repeat{r}.npz",
                        f_psd=f_psd, **{f"psd_{p}": psd[p] for p in PHASES},
                        **{f"pop_{p}": pop[p] for p in PHASES},
                        **{f"sfc_{ct}_{p}": sfc[ct]["spectra"][p][1] for ct in CLASSES for p in sfc[ct]["spectra"]},
                        sfc_f=next(iter(sfc["interneuron"]["spectra"].values()))[0],
                        t_upd=t_upd, **{f"wraps_{ct}": wr[ct] for ct in CLASSES}, **axon)
    if r == REPRESENTATIVE:
        freqs, t_s, power = spectrogram(field)
        np.savez_compressed(out / f"spectrogram_r{r}.npz", f=freqs, t_s=t_s, power=power)
        obj = {}
        for ct in CLASSES:
            arr = np.empty(len(cells[ct]), dtype=object)
            arr[:] = cells[ct]
            obj[ct] = arr
        np.savez_compressed(out / f"raster_r{r}.npz", **obj)
    return r, rows, tc, info, {ct: sfc[ct]["counts"] for ct in CLASSES}


def write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def check_against_phase_edge(rows, edge_csv):
    with edge_csv.open(encoding="utf-8") as f:
        edge = {(int(x["repeat"]), x["phase"]): x for x in csv.DictReader(f) if x["variant"] == "full"}
    worst = 0.0
    for row in rows:
        e = edge[(row["repeat"], row["phase"])]
        for k in ("rate_pyramidal", "rate_interneuron", "power_delta", "power_theta", "power_beta", "power_gamma"):
            a, b = float(row[k]), float(e[k])
            rel = abs(a - b) / max(abs(b), 1e-12)
            worst = max(worst, rel)
            if rel > 1e-9:
                raise ValueError(f"r{row['repeat']} {row['phase']} {k}: {a} vs phase-edge {b}")
        for k, v in e.items():
            if k.startswith(("ppc_", "pac_", "sampen", "hfd", "lzc", "plzc", "shannon", "apen", "permen",
                             "wavelet_ent", "hht_ent", "hurst", "rqa_", "ratio_")):
                row[k] = None if v in ("", "None") else float(v)
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("phase_edge", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--repeats", type=int, nargs="+", default=list(range(1, 9)))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(str(args.root), r, str(args.out)) for r in args.repeats]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = sorted(ex.map(one_repeat, jobs), key=lambda x: x[0])
    rows = [row for _, rr, _, _, _ in results for row in rr]
    worst = check_against_phase_edge(rows, args.phase_edge / "window_metrics.csv")
    write(args.out / "phase_metrics.csv", rows)
    for width in (500.0, 100.0):
        write(args.out / f"timecourse_{int(width)}ms.csv", [row for _, _, tc, _, _ in results for row in tc[width]])
    (args.out / "provenance.json").write_text(json.dumps(dict(
        root=str(args.root), repeats=args.repeats, phase_edge=str(args.phase_edge),
        sfc_draws=N_DRAWS, sfc_half_ms=SFC_HALF_MS, max_rel_diff_vs_phase_edge=worst,
        runs=[info for _, _, _, info, _ in results],
        sfc_eligible_counts={r: c for r, _, _, _, c in results}), indent=2), encoding="utf-8")
    print(f"{len(results)} repeats; rates and band powers match phase_edge_check (max rel diff {worst:.2e})")


if __name__ == "__main__":
    main()
