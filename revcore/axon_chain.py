# -*- coding: utf-8 -*-
"""Node / internode chain laid out along the reconstructed main axon.

The chain replaces the part of the reconstructed axon distal to the initial
segment.  It is attached to the distal end of the initial segment, follows the
3-D course of the reconstructed main path (stem -> farthest tip) and ends with a
node at the reconstructed tip, so that

    soma -> initial segment -> node, internode, node, ..., node (terminal)

has the path length of the reconstruction.  The terminal node is the site used
for synaptic output and for counting pyramidal spikes.

Internodes keep the length handed in by the caller (k * d, rescaled and capped
by the calling section) up to a uniform adjustment that makes an integer number
of node+internode periods fit the reconstructed length; the adjustment is
returned so that it can be reported.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np


def interp_path(xyz: np.ndarray, arc: np.ndarray, s: float) -> np.ndarray:
    """Point at arc length ``s`` on a polyline; beyond the end, continue straight."""
    xyz = np.asarray(xyz, float)
    arc = np.asarray(arc, float)
    if s <= arc[0]:
        return xyz[0].copy()
    if s >= arc[-1]:
        if len(arc) >= 2 and arc[-1] > arc[-2]:
            u = (xyz[-1] - xyz[-2]) / (arc[-1] - arc[-2])
        else:
            u = np.array([0.0, 0.0, -1.0])
        n = float(np.linalg.norm(u))
        u = u / n if n > 0 else np.array([0.0, 0.0, -1.0])
        return xyz[-1] + u * (s - arc[-1])
    return np.array([np.interp(s, arc, xyz[:, k]) for k in range(3)])


def polyline_between(xyz: np.ndarray, arc: np.ndarray, a0: float, a1: float) -> List[np.ndarray]:
    pts = [interp_path(xyz, arc, a0)]
    for i in range(len(arc)):
        if a0 + 1e-6 < arc[i] < a1 - 1e-6:
            pts.append(np.asarray(xyz[i], float))
    pts.append(interp_path(xyz, arc, a1))
    return pts


def plan_chain(total_len: float, node_len: float, internode_len: float) -> Dict[str, float]:
    """Number of node+internode periods and the adjusted internode length.

    Layout: (node, internode) x n_pairs + terminal node, total length = total_len.
    """
    node_len = float(node_len)
    internode_len = float(internode_len)
    min_len = 2.0 * node_len + min(internode_len, 5.0)
    total = float(max(total_len, min_len))
    n_pairs = int(max(1, round((total - node_len) / (node_len + internode_len))))
    adj = (total - (n_pairs + 1) * node_len) / n_pairs
    return dict(n_pairs=n_pairs, internode_len=float(adj), total=total,
                rel_adjust=float(adj / internode_len - 1.0))


def build_chain(
    parent_sec,
    path: Optional[dict],
    *,
    start_arc: float,
    node_len: float,
    internode_len: float,
    diam: float,
    node_name: Callable[[int], str],
    internode_name: Callable[[int], str],
    parent_x: float = 1.0,
    Ra: Optional[float] = None,
    fallback_length: float = 100.0,
    fallback_origin=None,
    total_length: Optional[float] = None,
    fit: str = "adjust",
) -> dict:
    """Create the chain.  ``path`` is the ``axon_path`` dict of swc_import.build_cell.

    total_length  None: the chain covers the reconstructed path from ``start_arc`` to the tip.
                  number: the chain covers that many micrometres of the path (not more than
                  the reconstruction offers).
    fit           'adjust': (node, internode) x n + terminal node; the internode length is
                  changed uniformly so that the chain ends with a node exactly at the end.
                  'truncate': node, internode, node, ... with the lengths handed in; the last
                  section is cut where the chain length is reached and may be an internode
                  (the layout rule of the code as copied on 2026-).
    """
    from neuron import h

    if path is not None:
        xyz = np.asarray(path["xyz"], float)
        arc = np.asarray(path["arc"], float)
        avail = float(path["length"]) - float(start_arc)
    else:  # no reconstructed axon: straight chain pointing to -z
        o = np.zeros(3) if fallback_origin is None else np.asarray(fallback_origin, float)
        xyz = np.array([o, o + np.array([0.0, 0.0, -fallback_length])])
        arc = np.array([0.0, float(fallback_length)])
        start_arc = 0.0
        avail = float(fallback_length)
    if total_length is not None:
        avail = float(min(float(total_length), avail)) if path is not None else float(total_length)

    d = float(max(diam, 0.1))

    sections: List[object] = []
    nodes: List[object] = []
    internodes: List[object] = []
    cursor = float(start_arc)
    prev = parent_sec
    prev_x = float(parent_x)

    def make(name, a0, a1, nseg):
        nonlocal prev, prev_x
        sec = h.Section(name=name)
        if Ra is not None:
            sec.Ra = float(Ra)
        h.pt3dclear(sec=sec)
        for p in polyline_between(xyz, arc, a0, a1):
            h.pt3dadd(float(p[0]), float(p[1]), float(p[2]), d, sec=sec)
        sec.nseg = int(nseg)
        sec.connect(prev(prev_x))
        prev, prev_x = sec, 1.0
        sections.append(sec)
        return sec

    def internode_nseg(length):
        return int(max(3, 2 * int(length / 20.0) + 1))

    if fit == "truncate":
        end = float(start_arc) + float(max(avail, node_len + min(internode_len, 5.0)))
        idx = 0
        while cursor < end - 1e-9:
            ln = min(float(node_len), end - cursor)
            nodes.append(make(node_name(idx), cursor, cursor + max(ln, 1e-3), 1))
            cursor += ln
            if cursor >= end - 1e-9:
                break
            li = min(float(internode_len), end - cursor)
            internodes.append(make(internode_name(idx), cursor, cursor + max(li, 1e-3), internode_nseg(li)))
            cursor += li
            idx += 1
        return dict(
            sections=sections, nodes=nodes, internodes=internodes,
            n_pairs=len(internodes), internode_len=float(internode_len), node_len=float(node_len), diam=d,
            length=float(cursor - start_arc), start_arc=float(start_arc), rel_adjust=0.0,
            nominal_internode_len=float(internode_len), fit="truncate",
            last_section_is_node=bool(sections and sections[-1] in nodes),
            last_internode_len=float(internodes[-1].L) if internodes else 0.0,
        )

    plan = plan_chain(avail, node_len, internode_len)
    n_pairs = int(plan["n_pairs"])
    L_int = float(plan["internode_len"])
    for idx in range(n_pairs):
        nodes.append(make(node_name(idx), cursor, cursor + node_len, 1))
        cursor += node_len
        internodes.append(make(internode_name(idx), cursor, cursor + L_int, internode_nseg(L_int)))
        cursor += L_int
    nodes.append(make(node_name(n_pairs), cursor, cursor + node_len, 1))
    cursor += node_len

    return dict(
        sections=sections, nodes=nodes, internodes=internodes,
        n_pairs=n_pairs, internode_len=L_int, node_len=float(node_len), diam=d,
        length=float(cursor - start_arc), start_arc=float(start_arc),
        rel_adjust=float(plan["rel_adjust"]),
        nominal_internode_len=float(internode_len), fit="adjust",
        last_section_is_node=True, last_internode_len=L_int,
    )
