# -*- coding: utf-8 -*-
"""The spike-counting convention of the Methods in one place.

Methods: the first 200 ms of every trace is discarded before analysis (Section 5: 4800 ms remain; Section 6: the first 200 ms of
the initial phase only) and an event is retained if at least 3 ms have elapsed since the last retained event.
The simulations themselves detect spikes with a 2 ms absolute refractory period; the 3 ms merge is applied at analysis time,
with the rule of run_metrics_local_gpu._collapse_hard_refractory.
"""
from __future__ import annotations

import numpy as np

MERGE_MS = 3.0
DISCARD_MS = 200.0
SENSITIVITY_WINDOWS_MS = (0.0, 2.0, 3.0, 5.0, 10.0, 20.0)  # 0 = no merging


def merge_events(spike_ms, window_ms: float = MERGE_MS) -> np.ndarray:
    """Sorted spike times with every event that follows the last KEPT event by less than window_ms removed
    (a dead time after each retained event; the rule of the published pipeline, run_metrics_local_gpu._collapse_hard_refractory).
    A burst of events 1 ms apart therefore keeps one event every 3 ms, not one event in all."""
    st = np.sort(np.asarray(spike_ms, dtype=float).ravel())
    if st.size < 2 or window_ms <= 0.0:
        return st
    keep = [st[0]]
    for s in st[1:]:
        if s - keep[-1] >= window_ms:
            keep.append(s)
    return np.asarray(keep, dtype=float)


def merge_events_chain(spike_ms, window_ms: float = MERGE_MS) -> np.ndarray:
    """The other reading of 'retaining the first of each group': a group is a chain of events whose successive gaps are
    shorter than window_ms; only the first event of every chain is kept.  Differs from merge_events only for sequences of three
    or more events with successive gaps shorter than window_ms (reported as a sensitivity)."""
    st = np.sort(np.asarray(spike_ms, dtype=float).ravel())
    if st.size < 2 or window_ms <= 0.0:
        return st
    return st[np.concatenate([[True], np.diff(st) >= window_ms])]
