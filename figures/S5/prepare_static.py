"""Build the S5 figure inputs; never edit a simulation.

python prepare_static.py <runs/s5u2_d20cap06_n500> <new-input-dir>
Only the compact Morlet image is binned. All reported powers use the
unsmoothed Welch spectrum; tuning the display does not change the tests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt

from s5_inputs import (ANALYSED_MS, BATCH, DISCARD_MS, GROUPS, MERGE_MS, RECORD_MS,
                       RunIndex, group_files, output_dir, read_json)
from spike_train_qc import load_sim_spike_trains

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
import spike_lfp_metrics as slm


def filtered_lfp(data, g, r):
    path = group_files(data, g, r, "lfp_signals", "mat")
    mat = loadmat(path, squeeze_me=True)
    t = mat["time"].astype(float)
    fs = slm._fs_from_t(t)
    if (fs != 40000 or t.shape != (200001,) or
            not np.allclose(t, np.arange(t.size) / 40, rtol=0, atol=1e-5)):
        raise ValueError(f"Unexpected clock: {path}")
    if (mat["raw_lfp"].shape != (4, t.size) or
            not np.array_equal(mat["raw_lfp"], mat["noisy_lfp"])):
        raise ValueError(f"Check LFP channels or synthetic noise: {path}")
    # Use integer sample positions, not a floating-point comparison at 200 ms.
    idx = slice(int(DISCARD_MS * 40), int(RECORD_MS * 40))
    t = np.arange(t[idx].size) / 40
    raw = mat["raw_lfp"][0, idx].astype(float)
    x = slm._lowpass(raw, 400, fs)
    return t, x - x.mean(), fs


def spike_record(data, g, r, manifest):
    path = group_files(data, g, r, "sim_spike_trains", "mat")
    check = loadmat(group_files(data, g, r, "spikes_by_type", "mat"), squeeze_me=True)
    src = loadmat(path, squeeze_me=True)
    cells, duration, qc = load_sim_spike_trains(path, verbose=False)
    for ct, site in (("pyramidal", "axon"), ("interneuron", "soma")):
        if (src[f"source_used_{ct}"] != site or
                len(cells[ct]) != manifest["network"]["cell_type_counts"][ct] or
                int(check[f"n_cells_{ct}"]) != len(cells[ct])):
            raise ValueError(f"Unexpected event site or population: {path}")
        for i, st in enumerate(src[f"spike_times_{ct}_ms"]):
            if not np.array_equal(np.ravel(st), np.ravel(check[f"spikes_percell_{ct}_{i}_ms"])):
                raise ValueError(f"Event sources disagree at {path}, {ct} #{i}")
    return cells, duration, qc


def _or_none(a, fn):
    return float(fn(a)) if len(a) else None


def _write(path, doc):
    path.write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf-8")


def compute(data, g, r, dest, manifest):
    cells, duration, qc = spike_record(data, g, r, manifest)
    t, x, fs = filtered_lfp(data, g, r)
    counts = {ct: v["n_spikes_qc"] for ct, v in qc.items()}
    summary = dict(group=g, repeat=r, state=g.split("_")[0], duration_ms=duration,
                   fs_hz=fs, n_spikes=counts, lfp_channel=0, qc=qc, isi_cv={}, fano={},
                   sta_n={}, sfc_n={}, phase_locking={})
    rates = {ct: dict(n=len(fr), mean=float(fr.mean()), median=float(np.median(fr)),
                      std=float(fr.std(ddof=1))) for ct, fr in slm.metric_firing_rate(cells, duration).items()}
    summary["firing_rate"] = slm.augment_firing_rate_summary(rates, counts, duration)
    arrays = {}
    for ct, block in slm.metric_isi_cv(cells).items():
        cv, isi = block["cv"], block["isi_ms"]
        arrays[f"isi_{ct}_ms"] = isi
        summary["isi_cv"][ct] = dict(cv_mean=_or_none(cv, np.mean), cv_median=_or_none(cv, np.median),
                                     n_cv=len(cv), isi_mean_ms=_or_none(isi, np.mean))
    for ct, block in slm.metric_fano(cells, 0, duration).items():
        summary["fano"][ct] = dict(per_cell_median=_or_none(block["per_cell"], np.median),
                                   population=block["population"] if counts[ct] >= 2 else None)
    psd = slm.metric_psd(x, fs)
    if not np.allclose(psd["f"], np.arange(121), atol=1e-9, rtol=0):
        raise ValueError("Incorrect Welch frequency grid")
    summary["psd_band_power"] = {"band_power": psd["band_power"], "method": "Welch", "unit": "uV^2"}
    arrays.update(psd_f=psd["f"], psd_pxx=psd["pxx"])
    # Offline filter diagnostic only. Never use this unstable direct-form
    # trace as input to any statistic.
    b, a = butter(3, (4, 12), btype="band", fs=fs)
    with np.errstate(over="ignore", invalid="ignore"):
        invalid = int((~np.isfinite(filtfilt(b, a, x))).sum())
    summary["legacy_theta_invalid_samples"] = invalid
    for ct, bands in slm.metric_phase_locking(cells, x, t, fs).items():
        summary["phase_locking"][ct] = {}
        for band, d in bands.items():
            if d["n"] != counts[ct] or not np.isfinite(d["phases"]).all():
                raise ValueError(f"Invalid phase alignment: {g} r{r} {ct} {band}")
            summary["phase_locking"][ct][band] = dict(
                n=d["n"], plv=d["plv"] if d["n"] else None, ppc=d["ppc"] if d["n"] >= 2 else None)
    summary["pac"] = {"mi": float(slm.metric_pac(x, fs)["mi"])}
    for ct, d in slm.metric_sta(cells, x, t, fs).items():
        summary["sta_n"][ct] = d["n"]
        if d["n"]:
            arrays.update(sta_lag_ms=d["lag_ms"])
            arrays[f"sta_{ct}"] = d["sta"]
    for ct, d in slm.metric_sfc(cells, x, t, fs).items():
        summary["sfc_n"][ct] = d["n"]
        if d["sfc"].size:
            arrays.update(sfc_f=d["f"])
            arrays[f"sfc_{ct}"] = d["sfc"]
    spec = slm.metric_spectrogram(x, fs)
    # 4.8 s x 40 kHz = 1200 blocks of exactly 160 samples.
    arrays.update(spec_f=spec["f"], spec_t_s=spec["t_s"].reshape(1200, 160).mean(axis=1),
                  spec_Sxx=spec["Sxx"].reshape(-1, 1200, 160).mean(axis=2).astype(np.float32))
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError(f"Non-finite curve: {g} r{r}")
    dest.mkdir(parents=True, exist_ok=False)
    for stem in ("sim_spike_trains", "cell_type_layer_data", "connection_analysis", "spatial_distribution_data"):
        shutil.copy2(group_files(data, g, r, stem, "mat"), dest / f"{stem}_{g}.mat")
    for name in ("run_manifest.json", "run_done.json"):
        shutil.copy2(data.parent / name, dest.parent / name)
    shutil.copy2(data / "run_metadata.json", dest / "run_metadata.json")
    (dest / "SOURCE.txt").write_text(str(data), encoding="utf-8")
    _write(dest / "metrics_convention.json", dict(record_ms=RECORD_MS, discard_ms=DISCARD_MS,
           time_shift_ms=DISCARD_MS, merge_ms=MERGE_MS, analysed_ms=ANALYSED_MS,
           window="[200,5000) ms then last-kept-event dead time", phase_windows_ms=None,
           lfp="channel 0, zero-phase 400 Hz LP, demeaned, 3rd-order SOS bands",
           welch="1 s, 50% overlap, unsmoothed, half-open frequency bands"))
    np.savez_compressed(dest / f"compact_metrics_{g}.npz", **arrays)
    _write(dest / f"spikelfp_summary_{g}.json", summary)
    return invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    idx = RunIndex(args.source, test=False)
    if idx.root.name != BATCH or not idx.seeds:
        parser.error("Native S5 production tree with recorded network and input seeds required")
    out = output_dir(idx.root, args.output)
    rows = []
    by_structure = {}
    for g in GROUPS:
        for r in idx.blocks:
            d = idx.data[g][r]
            m = read_json(d.parent / "run_manifest.json")
            sha = m["network"]["structure_sha1"]
            key = g.split("_")[0], r
            if not sha or by_structure.setdefault(key, sha) != sha:
                raise ValueError(f"Structure differs between myelin levels: {key}")
            if idx.seeds[r] != (180900 + r, 917300 + r):
                raise ValueError(f"Unexpected seed pair for r{r}: {idx.seeds[r]}")
            rows.append(dict(group=g, repeat=r, network_seed=idx.seeds[r][0], input_seed=idx.seeds[r][1],
                        source=str(d), commit=m["git"]["commit"] or "not recorded",
                        structure_sha1=sha, **m["network"]["cell_type_counts"],
                        n_connections=m["network"]["n_connections"],
                        manifest_sha256=hashlib.sha256((d.parent / "run_manifest.json").read_bytes()).hexdigest()))
    out.mkdir(parents=True, exist_ok=False)
    for row in rows:
        g, r = row["group"], row["repeat"]
        d = idx.data[g][r]
        dest = out / f"experimental_group_{g}/run_{r:02d}/data"
        bad = compute(d, g, r, dest, read_json(d.parent / "run_manifest.json"))
        row["legacy_nonfinite_theta"] = bad
        print(g, r, "OK", "legacy nonfinite theta samples:", bad, flush=True)
    with (out / "provenance.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checked = RunIndex(out, test=False)
    if checked.seeds != idx.seeds or len(list(checked.summaries())) != 32:
        raise ValueError("S5 output verification failed")
    print("Verified 32 runs, 8 distinct seed pairs")


if __name__ == "__main__":
    main()
