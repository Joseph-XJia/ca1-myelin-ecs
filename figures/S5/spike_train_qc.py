#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S5 event counting convention. Read only; the source MAT is never trimmed in place.
An empty per-cell train is a real silent cell. Missing cell arrays are errors.
"""
from __future__ import annotations

import numpy as np

from s5_inputs import ANALYSED_MS, DISCARD_MS, MERGE_MS, RECORD_MS

HARD_REFRACTORY_MS = MERGE_MS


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


def load_unmerged_trains(mat_path):
    """Return trains on the analysis clock, before the event-counting merge.

    Keep the MATLAB cell dimension, even for a single silent cell. Working
    directly from a 5 s record and rereading a marked 4.8 s copy give the
    same times; neither operation writes a file or relies on a backup folder.
    """
    from scipy.io import loadmat

    data = loadmat(mat_path, squeeze_me=False)
    duration = float(np.asarray(data["total_time_ms"]).item())
    note = str(data.get("revision_note", "")).lower()
    marked = "200 ms discarded" in note
    if np.isclose(duration, RECORD_MS, rtol=0, atol=1e-4) and not marked:
        start = DISCARD_MS
    elif np.isclose(duration, ANALYSED_MS, rtol=0, atol=1e-4) and marked:
        start = 0.0
    else:
        raise ValueError(f"Unexpected or ambiguously trimmed recording ({duration} ms): {mat_path}")
    cells = {}
    for ct in ("pyramidal", "interneuron"):
        raw = data[f"spike_times_{ct}_ms"]
        if raw.dtype != object or not raw.size:
            raise ValueError(f"Missing {ct} cell array: {mat_path}")
        count = data.get(f"n_{ct}")
        if count is not None and np.asarray(count).item() != raw.size:
            raise ValueError(f"Inconsistent {ct} cell count: {mat_path}")
        cells[ct] = []
        for train in raw.ravel():
            st = np.asarray(train, dtype=float).ravel()
            if not np.isfinite(st).all() or np.any(st < 0) or np.any(st > duration + 1e-4):
                raise ValueError(f"Invalid {ct} event time: {mat_path}")
            # 4999.999999997 ms is the 5000 ms endpoint, not an extra
            # in-window event. A nanosecond is 1/25000 of a recorded tick.
            st = np.round(st, 6)
            cells[ct].append(np.sort(st[(st >= start) & (st < duration)]) - start)
    return cells, ANALYSED_MS


def load_sim_spike_trains(mat_path, refractory_ms: float = HARD_REFRACTORY_MS,
                          verbose: bool = True):
    unmerged, total_time_ms = load_unmerged_trains(mat_path)
    cells_by_type, qc = {}, {}
    for ct in ("pyramidal", "interneuron"):
        raw = unmerged[ct]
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
                print("        [QC] %-11s 计数窗合并: %d -> %d spikes "
                      "(-%.1f%%), 受影响细胞 %d/%d"
                      % (ct, info["n_spikes_raw"], info["n_spikes_qc"],
                         100 * info["frac_removed"], info["n_cells_affected"],
                         info["n_cells"]))
            else:
                print("        [QC] %-11s 无事件需合并 (%d spikes)"
                      % (ct, info["n_spikes_qc"]))

    return cells_by_type, total_time_ms, qc
