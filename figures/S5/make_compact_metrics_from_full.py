# -*- coding: utf-8 -*-
"""Compact full S5 metrics in memory, or export to a separate empty tree."""
from __future__ import annotations

import argparse

import numpy as np

from s5_inputs import RunIndex, output_dir

N_SPEC_BINS = 1200
BLOCK = 166


def compact_arrays(d):
    """Preserve the submitted binning without touching or rebinning a compact NPZ."""
    n_time = d["spec_t_s"].size
    if n_time <= N_SPEC_BINS:
        raise ValueError(f"Expected a full spectrogram, got just {n_time} samples")
    block = min(BLOCK, n_time // N_SPEC_BINS)
    out = {}
    for k in d.files:
        a = d[k]
        if k == "spec_t_s":
            a = a[:N_SPEC_BINS * block].reshape(N_SPEC_BINS, block).mean(axis=1)
        elif k == "spec_Sxx":
            if a.ndim != 2 or a.shape[1] != n_time:
                raise ValueError("Spectrogram and time axis disagree")
            a = a[:, :N_SPEC_BINS * block].reshape(a.shape[0], N_SPEC_BINS, block).mean(axis=2)
            a = a.astype(np.float32)
        elif np.issubdtype(a.dtype, np.floating) and k != "spec_t_s":
            a = a.astype(np.float32)
        out[k] = a
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root")
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    index = RunIndex(args.root)
    out = output_dir(index.root, args.out_dir)
    if out.exists() and any(out.iterdir()):
        ap.error("Compaction requires an empty output directory")
    for g, r, path in index.files("spikelfp_metrics", "npz"):
        dst = out / f"experimental_group_{g}" / f"run_{r:02d}" / "data"
        dst.mkdir(parents=True, exist_ok=False)
        with np.load(path, allow_pickle=False) as data:
            np.savez_compressed(dst / f"compact_metrics_{g}.npz", **compact_arrays(data))


if __name__ == "__main__":
    main()
