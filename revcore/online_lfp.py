# -*- coding: utf-8 -*-
"""Extracellular potential from the transmembrane current of every segment.

    phi_e(t) = sum_segments  T[e, s] * i_membrane_[s](t)

* ``i_membrane_`` is NEURON's total transmembrane current of a segment in nA
  (capacitive + ionic + synaptic), available after ``CVode.use_fast_imem(1)``.
* ``T`` is the line-source transfer matrix of lfpykit (mV per nA) built from the
  3-D start and end point of every segment.
* The product is accumulated once per integration step from a callback that
  NEURON calls at the end of every fixed step, so that neither the currents nor
  the voltages of the ~1e5 segments have to be stored.

Output unit: microvolt.  Sample k of the buffer belongs to t = k * dt.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import swc_import as _si

LAYER_NAMES = ("SO", "SP", "SR", "SLM")


class OnlineLFP:
    def __init__(self, electrodes, sigma: float = 0.3,
                 layer_fn: Optional[Callable[[float], str]] = None,
                 layer_names: Sequence[str] = LAYER_NAMES, method: str = "linesource"):
        self.electrodes = np.asarray(electrodes, float).reshape(-1, 3)
        self.sigma = float(sigma)
        self.method = method
        self.layer_fn = layer_fn
        self.layer_names = tuple(layer_names)
        self._cells: List[dict] = []
        self._ready = False
        self._k = 0
        self._cb_ref = None
        self.diagnostics: Dict[str, float] = {}

    # ------------------------------------------------------------------ cells
    def add_cell(self, label: str, sections: Sequence[object], cell_type: Optional[str] = None,
                 fallback_xyz: Optional[Sequence[float]] = None) -> None:
        self._cells.append(dict(label=label, sections=list(sections), cell_type=cell_type,
                                fallback=None if fallback_xyz is None else np.asarray(fallback_xyz, float)))

    # ------------------------------------------------------------------ setup
    def setup(self, n_steps: int, dt: float, every: int = 1) -> None:
        """Call after the model is complete (all sections, final nseg) and before finitialize.

        ``dt`` is the interval of the stored samples and ``n_steps`` their number; the integration step is
        ``dt / every`` and the potential is computed after every ``every``-th step only (NIMG_REV_DT)."""
        from neuron import h
        from lfpykit import CellGeometry, RecExtElectrode

        cv = h.CVode()
        cv.use_fast_imem(1)

        starts, ends, diams, refs = [], [], [], []
        cell_first, cell_type_of_seg = [], []
        n_no3d = 0
        for ci, c in enumerate(self._cells):
            cell_first.append(len(refs))
            for sec in c["sections"]:
                geo = _si.segment_endpoints(sec)
                if geo is None:
                    n_no3d += 1
                    o = c["fallback"] if c["fallback"] is not None else np.zeros(3)
                    nseg = int(sec.nseg)
                    edges = np.linspace(0.0, max(float(sec.L), 1e-3), nseg + 1)
                    s = np.column_stack([np.full(nseg, o[0]), np.full(nseg, o[1]), o[2] - edges[:-1]])
                    e = np.column_stack([np.full(nseg, o[0]), np.full(nseg, o[1]), o[2] - edges[1:]])
                    d = np.array([seg.diam for seg in sec])
                else:
                    s, e, d = geo
                starts.append(s)
                ends.append(e)
                diams.append(d)
                for seg in sec:
                    refs.append(seg)
                    cell_type_of_seg.append(ci)
        if not refs:
            raise RuntimeError("OnlineLFP.setup: no segments")
        S = np.vstack(starts)
        E = np.vstack(ends)
        D = np.concatenate(diams)
        n_seg = len(refs)
        self.n_seg = n_seg
        self.seg_start, self.seg_end, self.seg_diam = S, E, D
        self.cell_first = np.asarray(cell_first, dtype=int)
        self.cell_of_seg = np.asarray(cell_type_of_seg, dtype=int)

        geom = CellGeometry(x=np.column_stack([S[:, 0], E[:, 0]]),
                            y=np.column_stack([S[:, 1], E[:, 1]]),
                            z=np.column_stack([S[:, 2], E[:, 2]]), d=D)
        el = RecExtElectrode(geom, x=self.electrodes[:, 0], y=self.electrodes[:, 1], z=self.electrodes[:, 2],
                             sigma=self.sigma, method=self.method)
        T = np.asarray(el.get_transformation_matrix(), float) * 1e3  # mV/nA -> uV/nA
        self.T = T
        n_el = T.shape[0]
        self.n_el = n_el

        zmid = 0.5 * (S[:, 2] + E[:, 2])
        if self.layer_fn is not None:
            lay = np.array([self.layer_fn(float(z)) for z in zmid], dtype=object)
        else:
            lay = np.array(["all"] * n_seg, dtype=object)
        self.seg_layer = lay
        blocks = [T]
        for name in self.layer_names:
            blocks.append(T * (lay == name)[None, :])
        self._W = np.ascontiguousarray(np.vstack(blocks))

        self._pv = h.PtrVector(n_seg)
        for i, seg in enumerate(refs):
            self._pv.pset(i, seg._ref_i_membrane_)
        self._hvec = h.Vector(n_seg)
        self._x = self._hvec.as_numpy()
        self._refs = refs

        self.dt = float(dt)
        self._every = max(1, int(every))
        self._calls = 0
        self._n = int(n_steps) + 1
        self._buf = np.zeros((self._W.shape[0], self._n))
        self._k = 1  # column 0 is t = 0
        self._sum_abs_max = 0.0
        self._sum_net_max = 0.0
        self._diag_every = 4000

        self._cv = cv
        self._cb_ref = self._callback
        cv.extra_scatter_gather(0, self._cb_ref)
        self._ready = True
        self.diagnostics.update(dict(
            n_segments=int(n_seg), n_cells=len(self._cells), n_electrodes=int(n_el),
            sections_without_3d=int(n_no3d),
            segments_per_layer={str(n): int(np.sum(lay == n)) for n in self.layer_names},
            min_distance_um=float(np.min(np.linalg.norm(
                0.5 * (S + E)[None, :, :] - self.electrodes[:, None, :], axis=2))),
        ))

    # --------------------------------------------------------------- callback
    def _callback(self, *args) -> int:
        if self._every > 1:
            self._calls += 1
            if self._calls % self._every:
                return 0
        k = self._k
        if k < self._n:
            self._pv.gather(self._hvec)
            self._buf[:, k] = self._W @ self._x
            if k % self._diag_every == 0:
                self._update_diag()
            self._k = k + 1
        return 0

    def _update_diag(self) -> None:
        x = self._x
        net = np.add.reduceat(x, self.cell_first)
        tot = np.add.reduceat(np.abs(x), self.cell_first)
        self._sum_net_max = max(self._sum_net_max, float(np.max(np.abs(net))))
        self._sum_abs_max = max(self._sum_abs_max, float(np.max(tot)))

    def pointer_check(self, n_probe: int = 64):
        """Compare the gathered currents with ``seg.i_membrane_`` read one by one on a probe of segments.

        A PtrVector made before a Section was created afterwards is stale: ``gather`` then returns exact zeros without an
        error.  Returns (largest |gathered - direct| in nA, largest |direct| in nA) over the probe."""
        self._pv.gather(self._hvec)
        idx = np.unique(np.linspace(0, self.n_seg - 1, min(int(n_probe), self.n_seg)).astype(int))
        direct = np.array([float(self._refs[i].i_membrane_) for i in idx])
        gathered = np.array(self._x[idx], float)
        return float(np.max(np.abs(direct - gathered))), float(np.max(np.abs(direct)))

    def sample_initial(self) -> None:
        """Optional: call right after finitialize to store the t = 0 sample.

        Also checks the pointers (RuntimeError when stale).  The sample itself is an artefact: before the first step the
        capacitive current does not exist yet, the segment currents of a cell do not sum to zero, and result replaces
        this column by the next one."""
        if self._ready:
            diff, scale = self.pointer_check()
            self.diagnostics["pointer_check_t0_max_abs_diff_nA"] = diff
            if diff > 1e-9 + 1e-6 * scale:
                raise RuntimeError(
                    f"OnlineLFP: the current pointers are stale (largest difference {diff:.3e} nA against currents up to "
                    f"{scale:.3e} nA); a Section was created after setup().")
            self._pv.gather(self._hvec)
            self._buf[:, 0] = self._W @ self._x

    def currents_now(self) -> np.ndarray:
        """Transmembrane current of every segment at the current time (nA) - for tests."""
        self._pv.gather(self._hvec)
        return np.array(self._x, copy=True)

    # ------------------------------------------------------------ checkpoints
    def set_time_index(self, t_ms: float) -> None:
        """After a SaveState restore: continue filling from the restored time."""
        self._k = int(round(float(t_ms) / self.dt)) + 1

    def save_partial(self, path: str) -> None:
        np.save(path, self._buf[:, : self._k])

    def load_partial(self, path: str, t_ms: float) -> bool:
        if not os.path.exists(path):
            return False
        part = np.load(path)
        n = min(part.shape[1], self._n)
        if part.shape[0] != self._buf.shape[0]:
            return False
        self._buf[:, :n] = part[:, :n]
        self.set_time_index(t_ms)
        return True

    # ----------------------------------------------------------------- output
    def finish(self) -> None:
        if self._cb_ref is not None:
            try:
                self._cv.extra_scatter_gather_remove(self._cb_ref)
            except Exception:
                pass
            self._cb_ref = None
        self.diagnostics.update(dict(
            samples_written=int(self._k), samples_expected=int(self._n),
            max_abs_net_current_per_cell_nA=float(self._sum_net_max),
            max_sum_abs_current_per_cell_nA=float(self._sum_abs_max),
        ))
        try:
            from neuron import h
            self.diagnostics["h_dt_at_finish_ms"] = float(h.dt)
            self.diagnostics["integration_step_expected_ms"] = float(self.dt) / float(self._every)
            self.diagnostics["dt_consistent"] = bool(abs(float(h.dt) * self._every - self.dt) <= 1e-6 * self.dt)
            diff, scale = self.pointer_check()
            self.diagnostics["pointer_check_end_max_abs_diff_nA"] = diff
            self.diagnostics["pointer_check_end_max_abs_nA"] = scale
        except Exception as exc:  # diagnostics only
            self.diagnostics["finish_checks_error"] = f"{type(exc).__name__}: {exc}"

    def result(self):
        """t (ms), lfp (n_el, n_t) uV, lfp_by_layer (n_layers, n_el, n_t) uV.

        Column 0 (t = 0) is replaced by column 1.  The sample taken right after finitialize/fcurrent has no capacitive
        current, so the currents of a cell do not sum to zero: in the 500-cell production runs it was -1.2 ... -1.75 mV on
        every electrode against an LFP RMS of 0.09-0.17 mV.  The size of the replaced value is kept in
        diagnostics['t0_sample_abs_max_uV']."""
        n = min(self._k, self._n)
        t = np.arange(n) * self.dt
        total = np.array(self._buf[: self.n_el, :n])
        by_layer = np.stack([
            self._buf[(i + 1) * self.n_el:(i + 2) * self.n_el, :n] for i in range(len(self.layer_names))
        ], axis=0) if self.layer_names else np.zeros((0, self.n_el, n))
        by_layer = np.array(by_layer)
        if n >= 2:
            self.diagnostics["t0_sample_abs_max_uV"] = float(np.max(np.abs(total[:, 0])))
            total[:, 0] = total[:, 1]
            if by_layer.size:
                by_layer[..., 0] = by_layer[..., 1]
        return t, total, by_layer


def transfer_matrix(starts, ends, diams, electrodes, sigma=0.3, method="linesource") -> np.ndarray:
    """Stand-alone transfer matrix in uV/nA (for tests)."""
    from lfpykit import CellGeometry, RecExtElectrode

    S, E = np.asarray(starts, float), np.asarray(ends, float)
    el = np.asarray(electrodes, float).reshape(-1, 3)
    geom = CellGeometry(x=np.column_stack([S[:, 0], E[:, 0]]), y=np.column_stack([S[:, 1], E[:, 1]]),
                        z=np.column_stack([S[:, 2], E[:, 2]]), d=np.asarray(diams, float))
    return np.asarray(RecExtElectrode(geom, x=el[:, 0], y=el[:, 1], z=el[:, 2], sigma=sigma,
                                      method=method).get_transformation_matrix(), float) * 1e3
