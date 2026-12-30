"""S5 nonlinear descriptors and soma-aligned extracellular waveform templates.

Use the same four conditions, eight repeats and [200,5000) ms clock as
prepare_static.py. Parse neither pilot runs nor simulations of other arms.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

from s5_inputs import BATCH, GROUPS, RunIndex, group_files, output_dir
from spike_train_qc import collapse_hard_refractory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
import nonlinear_dynamics_extra as nde


def descriptors(x):
    """Crop before filtering, identical to the 4.8 s initial-phase analysis."""
    sig = sosfiltfilt(butter(6, 100, fs=40000, output="sos"), x[8000:200000])[::160]
    if sig.shape != (1200,):
        raise ValueError("Expected 1200 analysis samples")
    sig = sig - sig.mean()
    rqa = nde.rqa_metrics(sig)
    result = dict(sampen=nde.sample_entropy(sig), hfd=nde.higuchi_fd(sig),
                  lzc=nde.lempel_ziv_complexity(sig), plzc=nde.permutation_lzc(sig),
                  shannon=nde.shannon_entropy(sig), apen=nde.approximate_entropy(sig),
                  permen=nde.permutation_entropy(sig), wavelet_ent=nde.wavelet_entropy(sig),
                  hht_ent=nde.hht_spectral_entropy(sig, 250), hurst=nde.hurst_exponent(sig),
                  rqa_rr=rqa["rr"], rqa_det=rqa["det"], rqa_lam=rqa["lam"])
    if not np.isfinite(list(result.values())).all():
        raise ValueError(f"Invalid nonlinear descriptors: {result}")
    return result


def soma_events(data, g, r):
    """Cross-check indexed soma traces against spatial records, not the
    all-pyramidal fallback in ap_vs_lfp_detection_comparison*.mat."""
    spatial = loadmat(group_files(data, g, r, "spatial_distribution_data", "mat"),
                      simplify_cells=True)
    types = np.array([str(s).strip() for s in spatial["cell_types"]])
    expected = np.flatnonzero(np.isin(types, ["pyramidal", "interneuron"]))
    with np.load(group_files(data, g, r, "rev_raw_crossings", "npz"), allow_pickle=False) as z:
        if (len(types) != 500 or not np.array_equal(expected, z["cell_index"])
                or not np.array_equal(types[expected], z["cell_type"])
                or z["soma_threshold_mV"].item() != -20 or z["soma_rearm_mV"].item() != -35
                or z["axon_threshold_mV"].item() != 0 or z["axon_rearm_mV"].item() != -15):
            raise ValueError(f"Invalid soma sources: {data}")
        sizes = z["soma_n"]
        if len(expected) != len(sizes) or np.any(sizes < 0) or sizes.sum() != z["soma_t"].size:
            raise ValueError(f"Missing soma traces: {data}")
        return np.split(z["soma_t"], np.cumsum(sizes)[:-1]), types[expected]


def templates(x, neural, cell_types):
    """One template per cell; ≥10 complete ±0.75 ms snippets, somatic detector."""
    band = sosfiltfilt(butter(4, (500, 7500), btype="band", fs=40000, output="sos"), x[8000:200000])
    if len(neural) != len(cell_types):
        raise ValueError("Somatic event arrays and cell identifiers differ")
    by_type = {"pyramidal": [], "interneuron": []}
    for train, ct in zip(neural, cell_types):
        if ct not in by_type:
            continue
        t = np.round(np.asarray(train, dtype=float).reshape(-1), 6)
        if not np.isfinite(t).all():
            raise ValueError(f"Invalid somatic event for {ct}")
        t = collapse_hard_refractory(t[(t >= 200) & (t < 5000)])
        idx = np.rint(t * 40).astype(int)
        idx = idx[(idx >= 8030) & (idx < 199970)] - 8000
        if len(idx) >= 10:
            by_type[ct].append(band[idx[:, None] + np.arange(-30, 31)].mean(axis=0))
    return by_type


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("output")
    args = p.parse_args()
    index = RunIndex(args.source, test=False)
    if index.root.name != BATCH:
        p.error("Need the native S5 batch")
    out = output_dir(index.root, args.output)
    outputs = {"t_ms": np.arange(-30, 31) / 40, "source_batch": BATCH}
    keys, nl, ratios = [], [], []
    for g in GROUPS:
        pooled = {"pyramidal": [], "interneuron": []}
        for r in index.blocks:
            d = index.data[g][r]
            keys.append(f"{g}_r{r}")
            mat = loadmat(group_files(d, g, r, "lfp_signals", "mat"), squeeze_me=True)
            if not np.allclose(mat["time"], np.arange(200001) / 40, rtol=0, atol=1e-5):
                raise ValueError(f"Wrong clock: {d}")
            x = np.asarray(mat["raw_lfp"][0], float)
            by_type = templates(x, *soma_events(d, g, r))
            for ct, waves in by_type.items():
                pooled[ct].extend(waves)
                center = flank = ratio = None
                if waves:
                    avg = np.abs(np.mean(waves, axis=0))
                    center = avg[np.abs(outputs["t_ms"]) <= 0.15].max()
                    flank = avg[np.abs(outputs["t_ms"]) >= 0.6].max()
                    if flank > 0:
                        ratio = center / flank
                ratios.append(dict(source_batch=BATCH, group=g, repeat=r, cell_type=ct,
                                   n_cells=len(waves), center_uV=center, flank_uV=flank, ratio=ratio))
            nl.append(dict(source_batch=BATCH, group=g, repeat=r, **descriptors(x)))
            print(g, r, "templates:", {k: len(v) for k, v in by_type.items()}, flush=True)
        for ct, waves in pooled.items():
            outputs[f"{g}__soma__{ct}"] = np.asarray(waves)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "waveforms.npz", run_keys=keys, **outputs)
    for name, rows in (("nonlinear", nl), ("waveform_ratios", ratios)):
        with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
