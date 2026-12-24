#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np

HARD_REFRACTORY_MS = 3.0


def collapse_hard_refractory(spike_ms, refractory_ms: float = HARD_REFRACTORY_MS):
    st = np.sort(np.asarray(spike_ms, dtype=float).ravel())
    if st.size < 2:
        return st
    keep = [st[0]]
    for s in st[1:]:
        if s - keep[-1] >= refractory_ms:
            keep.append(s)
    return np.asarray(keep, dtype=float)


def apply_hard_refractory(cell_list, refractory_ms: float = HARD_REFRACTORY_MS):
    return [collapse_hard_refractory(a, refractory_ms) for a in cell_list]


def load_sim_spike_trains(mat_path, refractory_ms: float = HARD_REFRACTORY_MS,
                          verbose: bool = True):
    import scipy.io as sio

    d = sio.loadmat(mat_path, simplify_cells=True)
    total_time_ms = float(d["total_time_ms"])

    cells_by_type, qc = {}, {}
    for ct in ("pyramidal", "interneuron"):
        key = "spike_times_%s_ms" % ct
        if key not in d:
            continue
        raw = [np.atleast_1d(np.asarray(x, dtype=float).ravel()) for x in d[key]]
        merged = apply_hard_refractory(raw, refractory_ms)
        n_before = int(sum(a.size for a in raw))
        n_after = int(sum(a.size for a in merged))
        n_cells_hit = int(sum(1 for a, b in zip(raw, merged) if a.size != b.size))
        cells_by_type[ct] = merged
        qc[ct] = {
            "n_cells": len(raw),
            "n_spikes_raw": n_before,
            "n_spikes_qc": n_after,
            "n_removed": n_before - n_after,
            "frac_removed": (n_before - n_after) / n_before if n_before else 0.0,
            "n_cells_affected": n_cells_hit,
        }

    if verbose:
        for ct, info in qc.items():
            if info["n_removed"]:
                print("        [QC] %-11s 合并振铃: %d -> %d spikes "
                      "(-%.1f%%), 受影响细胞 %d/%d"
                      % (ct, info["n_spikes_raw"], info["n_spikes_qc"],
                         100 * info["frac_removed"], info["n_cells_affected"],
                         info["n_cells"]))
            else:
                print("        [QC] %-11s 无振铃需合并 (%d spikes)"
                      % (ct, info["n_spikes_qc"]))

    return cells_by_type, total_time_ms, qc
