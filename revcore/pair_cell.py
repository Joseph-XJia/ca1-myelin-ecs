# -*- coding: utf-8 -*-
"""Building blocks shared by the two-cell sections (Section_3, Section_4).

* ``build``            one reconstruction through revcore.swc_import, returned in the shape the
                       section code expects of a cell (soma, dend, axon, all_sections, ...);
* ``attach_chain``     node/internode chain on the distal end of the reconstructed initial segment;
* ``SegmentCurrents``  one ``i_membrane_`` vector per NEURON segment and the matrix that spreads the
                       segment currents over the 3-D intervals the plotting code uses as line sources;
* ``chain_conduction`` conduction along the chain from recorded node potentials;
* ``variation_rng``    seeded stream of the per-repeat parameter variation.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import axon_chain, flags, manifest, protocol, swc_import

_TREE_CACHE: Dict[str, swc_import.SwcTree] = {}

VARIATION_STAGE = 6   # stage number of the parameter variation in the per-stage seeding of Section_5/6


class PairCell:
    """A cell of Section_3 / Section_4: plain attribute holder (the section code adds more)."""

    def __init__(self):
        self.all_sections: List[object] = []
        self.soma = None
        self.dend: List[object] = []
        self.axon: List[object] = []
        self.is_interneuron = False
        self.morph_file = None
        self.dend_kind: Dict[str, str] = {}
        self.rev: dict = {}
        self._rev_built = None
        self._rev_chain = None


def _tree(path: str) -> swc_import.SwcTree:
    key = os.path.normpath(os.path.abspath(path))
    t = _TREE_CACHE.get(key)
    if t is None:
        protocol.verify_swc(key)
        t = swc_import.read_swc(key)
        _TREE_CACHE[key] = t
    return t


def build(morph_file: str, *, prefix: str = "", Ra: Optional[float] = None, cm: float = 1.0) -> PairCell:
    """Instantiate one reconstruction.

    Axon: with NIMG_REV_FIXED_AXON=1 only the first NIMG_REV_AIS_LENGTH_UM of the reconstructed main
    axon are built (``cell.axon == [initial segment]``); ``attach_chain`` then replaces ``cell.axon``
    by the chain.  With NIMG_REV_FIXED_AXON=0 the whole reconstructed axon is built.
    Frame: NIMG_REV_PAIR_ALIGN=1 -> dendritic axis on +z, soma at (0, 0, NIMG_REV_PAIR_SOMA_Z);
    0 -> coordinates of the file.
    """
    name_swc = os.path.basename(str(morph_file))
    if name_swc not in protocol.PYRAMIDAL + protocol.INTERNEURON:
        raise ValueError(f"Not a CA1 pair reconstruction: {name_swc}")
    tree = _tree(morph_file)
    pfx = str(prefix or "").strip()
    if pfx and not pfx.endswith("_"):
        pfx += "_"

    def name(kind, swc_id):
        if kind == "soma":
            return f"{pfx}soma"
        if kind == "axon":
            return f"{pfx}axon_{swc_id}"
        return f"{pfx}dend_{swc_id}"

    root = swc_import.soma_layout(tree)["root"]
    if flags.pair_align():
        position = [0.0, 0.0, float(flags.pair_soma_z())]
        align = "auto"
    else:
        position = [float(v) for v in tree.xyz[root]]
        align = None
    built = swc_import.build_cell(
        tree, name, position=position, align=align, azimuth=0.0,
        axon_mode="ais_only" if flags.fixed_axon() else "full",
        ais_length=flags.ais_length_um(), d_lambda=flags.d_lambda(), freq=flags.d_lambda_freq(),
        Ra=float(flags.pair_ra() if Ra is None else Ra), cm=float(cm), set_Ra=True,
    )
    cell = PairCell()
    cell.soma = built.soma
    cell.all_sections = list(built.all_sections)
    other_kinds = set()
    for m, sec in zip(built.meta, built.all_sections):
        if m["kind"] == "soma":
            continue
        if m["kind"] == "axon":
            cell.axon.append(sec)
        else:
            cell.dend.append(sec)
            cell.dend_kind[sec.name()] = m["kind"]   # 'basal' (SWC type 3) / 'apical' (type 4) / other
            if m["kind"] not in ("basal", "apical"):
                other_kinds.add(m["kind"])
    cell.morph_file = morph_file
    cell.is_interneuron = name_swc in protocol.INTERNEURON
    cell._rev_built = built
    ap = built.axon_path
    cell.rev = dict(
        morphology=name_swc,
        morphology_sha256=protocol.catalog()[name_swc]["sha256"],
        importer="revcore.swc_import", frame="slab (aligned)" if flags.pair_align() else "swc file",
        soma_position=[float(v) for v in built.position], soma_kind=built.soma_kind,
        n_sections=int(built.stats.get("nsec_total", 0)), n_segments=int(built.stats.get("nseg_total", 0)),
        dend_length_um=float(sum(m["L"] for m in built.meta if m["kind"] not in ("soma", "axon"))),
        dend_segments=int(sum(m["nseg"] for m in built.meta if m["kind"] not in ("soma", "axon"))),
        axon_sections_built=len(cell.axon),
        axon_length_built_um=float(built.stats.get("L_axon", 0.0)),
        main_axon_path_um=None if ap is None else float(ap["length"]),
        total_reconstructed_axon_um=None if ap is None else float(ap["total_axon_length"]),
        ais_length_um=None if built.ais is None else float(built.ais.L),
        other_swc_kinds_as_dendrite=sorted(other_kinds),
    )
    return cell


def basal_site(cell, min_len_um: float = 5.0):
    """Site of the single synapse on a postsynaptic cell: the middle of the thickest first-order basal dendrite.

    First-order = attached to the soma; basal = SWC type 3 (all dendrites of the interneurons); at least
    ``min_len_um`` long (the interneuron TF35 has a 1-um stub of 4 um diameter that is part of its soma
    contour).  Mean diameter decides, the section name breaks ties, so the choice is the same in every run.
    Returns dict(section, x, name, length_um, diam_um, path_um) or None when the cell has no such dendrite.
    """
    from neuron import h

    soma = cell.soma
    best = None
    for relax in (float(min_len_um), 1.0):
        for sec in cell.dend:
            if cell.dend_kind.get(sec.name()) != "basal":
                continue
            ref = h.SectionRef(sec=sec)
            if not ref.has_parent() or ref.parent.name() != soma.name():
                continue
            if float(sec.L) < relax:
                continue
            diam = sum(float(seg.diam) for seg in sec) / max(1, int(sec.nseg))
            if best is None or diam > best[0] + 1e-9 or (abs(diam - best[0]) <= 1e-9 and sec.name() < best[1].name()):
                best = (diam, sec)
        if best is not None:
            break
    if best is None:
        return None
    diam, sec = best
    h.distance(0, soma(0.5))
    return dict(section=sec, x=0.5, name=sec.name(), length_um=float(sec.L), diam_um=float(diam),
                path_um=float(h.distance(sec(0.5))))


def has_chain_anchor(cell) -> bool:
    b = getattr(cell, "_rev_built", None)
    return bool(flags.fixed_axon() and b is not None and b.ais is not None and b.axon_path is not None)


def attach_chain(cell, *, node_len: float, internode_len: float, diam: float, node_name, internode_name,
                 Ra: Optional[float] = None) -> dict:
    """Chain on the distal end of the initial segment, along the reconstructed main axon.

    ``cell.axon`` becomes the chain (as the section code did with its own chain); the initial
    segment stays in ``cell.all_sections`` and the chain sections are appended to it, so that
    every section of the cell is in ``all_sections`` exactly once.
    Returns the build_chain dict with ``node_mid_um`` (centre of every node, um from chain start).
    """
    b = cell._rev_built
    # audit: a second call used to leave the first chain connected in NEURON (only the Python lists were replaced),
    # so the initial segment had two children and the old nodes carried current; the old sections are deleted first.
    _old = getattr(cell, "_rev_chain", None)
    if _old is not None:
        from neuron import h as _h
        for _s in _old["sections"]:
            try:
                _h.delete_section(sec=_s)
            except Exception:
                pass
    chain = axon_chain.build_chain(
        b.ais, b.axon_path, start_arc=float(b.axon_path.get("ais_end_arc", 0.0)),
        node_len=float(node_len), internode_len=float(internode_len), diam=float(diam),
        node_name=node_name, internode_name=internode_name, Ra=Ra,
        total_length=flags.chain_length_um(), fit=flags.chain_fit(),
    )
    secs = list(chain["sections"])
    node_ids = set(id(s) for s in chain["nodes"])
    mids, node_index, cur = [], [], 0.0
    for i, s in enumerate(secs):
        L = float(s.L)
        if id(s) in node_ids:
            mids.append(cur + 0.5 * L)
            node_index.append(i)
        cur += L
    chain["node_mid_um"] = mids
    chain["node_section_index"] = node_index
    old = getattr(cell, "_rev_chain", None)
    old_ids = set(id(s) for s in (old["sections"] if old else []))
    cell.all_sections = [s for s in cell.all_sections if id(s) not in old_ids] + secs
    cell.axon = secs
    cell._rev_chain = chain
    cell.rev.update(
        chain_fit=chain["fit"], chain_length_um=float(chain["length"]), chain_n_nodes=len(chain["nodes"]),
        chain_n_internodes=len(chain["internodes"]), chain_internode_um=float(chain["internode_len"]),
        chain_nominal_internode_um=float(chain["nominal_internode_len"]),
        chain_rel_adjust=float(chain["rel_adjust"]), chain_diam_um=float(chain["diam"]),
        chain_last_section_is_node=bool(chain["last_section_is_node"]),
        chain_last_internode_um=float(chain["last_internode_len"]),
        path_soma_to_last_node_um=float(b.ais.L + (mids[-1] if mids else 0.0)),
    )
    return chain


class SegmentCurrents:
    """``i_membrane_`` of every segment of a list of sections.

    The plotting code of the two-cell sections builds its line sources from consecutive 3-D points
    (one source per interval, sections with fewer than two 3-D points left out).  ``W`` maps the
    segment currents on to those intervals: a segment's current is spread over the intervals it
    covers in proportion to the covered length.  Columns of ``W`` sum to one, so the total current
    is unchanged and no segment is counted twice.
    """

    def __init__(self, sections: Sequence[object]):
        from neuron import h
        self.vectors: List[object] = []
        self.n_intervals = 0
        rows, cols, vals = [], [], []
        self.skipped_sections = 0
        for sec in sections:
            n3d = int(sec.n3d())
            L = float(sec.arc3d(n3d - 1)) if n3d >= 2 else 0.0
            if n3d < 2:
                self.skipped_sections += 1
                continue
            nseg = int(sec.nseg)
            col0 = len(self.vectors)
            for k in range(nseg):
                v = h.Vector()
                v.record(sec((k + 0.5) / nseg)._ref_i_membrane_)
                self.vectors.append(v)
            arc = np.array([float(sec.arc3d(i)) for i in range(n3d)])
            if L <= 0.0:   # degenerate geometry: everything on the first interval
                for k in range(nseg):
                    rows.append(self.n_intervals)
                    cols.append(col0 + k)
                    vals.append(1.0)
                self.n_intervals += n3d - 1
                continue
            edges = np.linspace(0.0, L, nseg + 1)
            for j in range(n3d - 1):
                a0, a1 = arc[j], arc[j + 1]
                if a1 <= a0:
                    continue
                k0 = int(np.clip(np.searchsorted(edges, a0, side="right") - 1, 0, nseg - 1))
                k1 = int(np.clip(np.searchsorted(edges, a1, side="left") - 1, 0, nseg - 1))
                for k in range(k0, k1 + 1):
                    ov = min(a1, edges[k + 1]) - max(a0, edges[k])
                    if ov > 0.0:
                        rows.append(self.n_intervals + j)
                        cols.append(col0 + k)
                        vals.append(ov / (edges[k + 1] - edges[k]))
            self.n_intervals += n3d - 1
        self.n_segments = len(self.vectors)
        self._rows = np.asarray(rows, dtype=int)
        self._cols = np.asarray(cols, dtype=int)
        self._vals = np.asarray(vals, dtype=np.float64)

    def weight_matrix(self) -> np.ndarray:
        W = np.zeros((self.n_intervals, self.n_segments), dtype=np.float32)
        np.add.at(W, (self._rows, self._cols), self._vals.astype(np.float32))
        return W

    def collect(self):
        """(interval currents (n_intervals, n_t) float32, diagnostics).  Frees the hoc vectors."""
        if not self.vectors:
            return None, dict(n_segments=0, n_intervals=0)
        n_t = int(self.vectors[0].size())
        seg = np.empty((self.n_segments, n_t), dtype=np.float32)
        total = np.zeros(n_t, dtype=np.float64)
        absum = np.zeros(n_t, dtype=np.float64)
        for i, v in enumerate(self.vectors):
            a = np.asarray(v.as_numpy(), dtype=np.float64)
            if a.size != n_t:
                raise RuntimeError(f"segment current {i}: {a.size} samples, expected {n_t}")
            seg[i] = a
            total += a
            absum += np.abs(a)
            try:
                v.resize(0)
            except Exception:
                pass
        self.vectors = []
        W = self.weight_matrix()
        out = W @ seg
        col_sum = np.zeros(self.n_segments)
        np.add.at(col_sum, self._cols, self._vals)
        diag = dict(
            n_segments=int(self.n_segments), n_intervals=int(self.n_intervals), n_samples=n_t,
            sections_without_3d_points=int(self.skipped_sections),
            max_abs_net_current_nA=float(np.max(np.abs(total))) if n_t else 0.0,
            sample_of_max_abs_net_current=int(np.argmax(np.abs(total))) if n_t else None,
            net_current_first_sample_nA=float(total[0]) if n_t else None,
            # the sample at t = 0 is taken at initialisation, before a step has been made
            max_abs_net_current_after_first_sample_nA=float(np.max(np.abs(total[1:]))) if n_t > 1 else 0.0,
            max_sum_abs_current_nA=float(np.max(absum)) if n_t else 0.0,
            weight_column_sum_min=float(col_sum.min()) if col_sum.size else None,
            weight_column_sum_max=float(col_sum.max()) if col_sum.size else None,
            max_abs_net_current_after_spreading_nA=float(np.max(np.abs(out.sum(axis=0, dtype=np.float64)))) if n_t else 0.0,
        )
        return out, diag


def ap_events(t, v, threshold=protocol.SOMA_MV):
    """One event per upward crossing, even across chunk boundaries on an adaptive time grid."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    if v.ndim != 1 or t.shape != v.shape or not np.all(np.isfinite(v)):
        raise ValueError("Invalid AP trace")
    starts = np.flatnonzero((v[:-1] <= threshold) & (v[1:] > threshold)) + 1
    ends = np.flatnonzero((v[:-1] > threshold) & (v[1:] <= threshold)) + 1
    out = []
    for i in starts:
        k = np.searchsorted(ends, i)
        j = int(ends[k]) if k < ends.size else len(t)
        peak = int(i + np.argmax(v[i:j]))
        cross = t[i-1] + (threshold - v[i-1]) * (t[i] - t[i-1]) / (v[i] - v[i-1])
        dt = np.diff(t[i-1:min(j+1, len(t))])
        dv = np.diff(v[i-1:min(j+1, len(t))])
        rates = dv[dt > 0] / dt[dt > 0]
        out.append(dict(time=float(cross), peak_time=float(t[peak]), index=peak, peak=float(v[peak]),
                        width=float(t[min(j, len(t)-1)] - cross),
                        max_rise_rate=float(rates.max(initial=0)), max_fall_rate=float(rates.min(initial=0))))
    return out


def terminal_source(cell):
    """Use the exact same segment for the NetCon, peak measurement and arrival time."""
    chain = cell._rev_chain
    if not chain or not chain["nodes"] or not hasattr(chain["nodes"][-1](0.5), "hh"):
        raise RuntimeError("Missing active terminal node; somatic fallback is not allowed")
    return chain["nodes"][-1]


def check_release(conduction, release_times):
    """NetCon.record reports source times, not postsynaptic arrival after the delay."""
    start, stop = conduction["window_ms"]
    actual = [float(x) for x in release_times if start <= x < stop]
    conduction["source_events_ms"] = actual
    if bool(actual) != conduction["last_node_reaches_release_threshold"]:
        raise RuntimeError(f"NetCon/terminal crossing discrepancy in [{start}, {stop}) ms: {actual}")
    return bool(actual)


def crossing_time(t, v, level: float, t_from: float, t_to: float) -> Optional[float]:
    """First upward crossing of ``level`` in [t_from, t_to), linearly interpolated."""
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    n = min(t.size, v.size)
    t, v = t[:n], v[:n]
    sel = np.where((t >= t_from) & (t < t_to))[0]
    if sel.size < 2:
        return None
    i0, i1 = int(sel[0]), int(sel[-1])
    vv, tt = v[i0:i1 + 1], t[i0:i1 + 1]
    idx = np.where((vv[:-1] <= level) & (vv[1:] > level))[0]
    if idx.size == 0:
        return None
    k = int(idx[0])
    dv = vv[k + 1] - vv[k]
    if dv <= 0:
        return float(tt[k + 1])
    return float(tt[k] + (level - vv[k]) / dv * (tt[k + 1] - tt[k]))


def chain_conduction(t, node_traces: Sequence[np.ndarray], node_mid_um: Sequence[float], *,
                     t_from: float, t_to: float, level: float = protocol.AXON_MV,
                     release_threshold: Optional[float] = None, soma_trace=None) -> dict:
    """Conduction of the action potential evoked in [t_from, t_to) along the chain.

    Velocity = distance between the centres of the first and the last node / difference of their
    upward crossing times of ``level``; None when either node does not cross ``level``.
    """
    t = np.asarray(t, float)
    win = (t >= t_from) & (t < t_to)
    if win.sum() < 2 or len(node_traces) != len(node_mid_um) or not len(node_traces):
        raise ValueError("Incomplete node recordings or invalid stimulus window")
    peaks, below = [], []
    for v in node_traces:
        v = np.asarray(v, float)
        if v.shape != t.shape:
            raise ValueError("Node voltage and time arrays must match")
        w = v[win]
        if not np.isfinite(w).all():
            raise ValueError("Non-finite node voltage")
        if not np.any((w[:-1] <= level) & (w[1:] > level)):
            below.append(len(peaks))
        peaks.append(float(np.max(w)))
    out = dict(level_mV=float(level), soma_level_mV=protocol.SOMA_MV,
               window_ms=[float(t_from), float(t_to)], n_nodes=len(peaks),
               node_peaks_mV=[round(p, 2) for p in peaks],
               node_mid_um=[round(float(x), 2) for x in node_mid_um])
    out["first_node_below_level"] = below[0] if below else None
    out["nodes_above_level"] = int(len(peaks) - len(below))
    out["peak_first_node_mV"] = peaks[0]
    out["peak_last_node_mV"] = peaks[-1]
    if release_threshold is not None:
        out["release_threshold_mV"] = float(release_threshold)
        tr = crossing_time(t, node_traces[-1], release_threshold, t_from, t_to)
        out["t_cross_release_ms"] = tr
        out["last_node_reaches_release_threshold"] = tr is not None
    t0 = crossing_time(t, node_traces[0], level, t_from, t_to)
    t1 = crossing_time(t, node_traces[-1], level, t_from, t_to)
    out["reaches_last_node"] = t1 is not None
    out["t_cross_first_node_ms"] = t0
    out["t_cross_last_node_ms"] = t1
    dist = float(node_mid_um[-1] - node_mid_um[0]) if len(node_mid_um) >= 2 else 0.0
    out["distance_um"] = dist
    out["velocity_m_s"] = None
    if t0 is not None and t1 is not None and t1 > t0 and dist > 0:
        out["conduction_time_ms"] = float(t1 - t0)
        out["velocity_m_s"] = float(dist * 1e-3 / (t1 - t0))
    if soma_trace is not None:
        ts = crossing_time(t, soma_trace, protocol.SOMA_MV, t_from, t_to)
        out["t_cross_soma_ms"] = ts
        if ts is not None and t1 is not None:
            out["soma_to_last_node_ms"] = float(t1 - ts)
    return out


def variation_seed(repeat_index: int, offset: int = 0) -> List[int]:
    """Seed sequence of the parameter variation: (network seed of the repeat, stage 6, 0 pre / 1 post)."""
    return [int(manifest.network_seed_for_repeat(int(repeat_index) + 1)), VARIATION_STAGE, int(offset)]


def variation_rng(repeat_index: int, offset: int = 0):
    return np.random.default_rng(variation_seed(repeat_index, offset))
