# -*- coding: utf-8 -*-
"""SWC -> NEURON sections with the reconstructed geometry.

What the importer does
----------------------
* one NEURON section per unbranched path of the reconstruction (a section ends
  at a branch point, at a tip, or where the SWC type changes);
* every SWC point becomes a 3-D point of its section (``pt3dadd``), so section
  length, segment area and axial resistance are those of the reconstruction;
* a section that branches off a neurite starts at the parent point with the
  diameter of the parent point, i.e. every SWC point closes a truncated cone
  that starts at its parent, as the SWC format defines it and as NEURON's own
  Import3D tool instantiates it (``branch_start='parent'``, default);
  ``branch_start='child'`` starts the branch with its own first diameter;
* neurites that leave the soma start at their own first point (the gap between
  the soma centre and the soma surface is not added to the neurite) and are
  connected to soma(0.5);
* soma: NeuroMorpho three-point soma -> cylinder with L = diam = 2 r;
  soma contour stored as a chain of points -> one section through the chain;
* nseg from the d_lambda rule (Hines & Carnevale 2001), always odd;
* optional rigid transform: the dendritic axis is rotated on to +z (the laminar
  axis of the slab), followed by a rotation about z and a translation of the
  soma root point to the position of the cell.

Axon
----
``axon_mode='full'``      the complete reconstructed axon is instantiated.
``axon_mode='ais_only'``  only the first ``ais_length`` um of the main axon path
                          (stem -> farthest tip) are instantiated; the 3-D
                          polyline of the whole main path is returned so that a
                          node/internode chain can be laid out along it.
``axon_mode='none'``      no axon.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

KIND_BY_TYPE = {1: "soma", 2: "axon", 3: "basal", 4: "apical"}


def kind_of(swc_type: int) -> str:
    return KIND_BY_TYPE.get(int(swc_type), f"type{int(swc_type)}")


# --------------------------------------------------------------------------- #
# reading
# --------------------------------------------------------------------------- #
@dataclass
class SwcTree:
    path: str
    ids: np.ndarray        # (N,) SWC ids
    types: np.ndarray      # (N,) SWC types
    xyz: np.ndarray        # (N, 3) um, file frame
    r: np.ndarray          # (N,) radius um
    parent: np.ndarray     # (N,) index of the parent point, -1 for a root
    children: List[List[int]]

    @property
    def n(self) -> int:
        return int(self.ids.size)


def read_swc(path: str) -> SwcTree:
    ids, types, xyz, rad, pid = [], [], [], [], []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = s.split()
            if len(p) < 7:
                continue
            ids.append(int(p[0]))
            types.append(int(p[1]))
            xyz.append((float(p[2]), float(p[3]), float(p[4])))
            rad.append(float(p[5]))
            pid.append(int(p[6]))
    if not ids:
        raise ValueError(f"no SWC points in {path}")
    ids_a = np.asarray(ids, dtype=int)
    index_of = {int(i): k for k, i in enumerate(ids_a)}
    parent = np.full(ids_a.size, -1, dtype=int)
    children: List[List[int]] = [[] for _ in range(ids_a.size)]
    for k, p in enumerate(pid):
        if p == -1 or p not in index_of:
            continue
        parent[k] = index_of[p]
        children[index_of[p]].append(k)
    return SwcTree(
        path=str(path), ids=ids_a, types=np.asarray(types, dtype=int),
        xyz=np.asarray(xyz, dtype=float), r=np.asarray(rad, dtype=float),
        parent=parent, children=children,
    )


# --------------------------------------------------------------------------- #
# geometry helpers (file frame, no NEURON needed)
# --------------------------------------------------------------------------- #
def _seglen(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def frustum_area(length: float, d0: float, d1: float) -> float:
    """Lateral area of a truncated cone (um^2)."""
    r0, r1 = 0.5 * d0, 0.5 * d1
    return math.pi * (r0 + r1) * math.sqrt(length * length + (r0 - r1) ** 2)


def soma_layout(tree: SwcTree) -> dict:
    """How the soma is represented.  Returns kind, 3-D points (file frame) and diameters."""
    soma_idx = [int(k) for k in np.where(tree.types == 1)[0]]
    if not soma_idx:
        raise ValueError(f"no soma points in {tree.path}")
    roots = [k for k in soma_idx if tree.parent[k] == -1]
    root = roots[0] if roots else soma_idx[0]
    c = tree.xyz[root]
    r0 = float(tree.r[root])
    soma_set = set(soma_idx)

    def cyl():
        return [c - np.array([0.0, r0, 0.0]), c.copy(), c + np.array([0.0, r0, 0.0])], [2 * r0] * 3

    if len(soma_idx) == 1:
        pts, d = cyl()
        return dict(kind="single", root=root, idx=soma_idx, pts=pts, diam=d)

    soma_children = {k: [j for j in tree.children[k] if j in soma_set] for k in soma_idx}
    if len(soma_idx) == 3 and len(soma_children[root]) == 2:
        a, b = soma_children[root]
        # NeuroMorpho three-point soma: the two satellite points sit one radius away
        # on opposite sides of the centre.  Equivalent cylinder L = diam = 2 r.
        da, db = _seglen(tree.xyz[a], c), _seglen(tree.xyz[b], c)
        if r0 > 0 and abs(da - r0) <= 0.25 * r0 and abs(db - r0) <= 0.25 * r0:
            return dict(kind="three_point", root=root, idx=soma_idx,
                        pts=[tree.xyz[a].copy(), c.copy(), tree.xyz[b].copy()], diam=[2 * r0] * 3)
    if all(len(v) <= 1 for v in soma_children.values()):
        chain, k = [root], root
        while soma_children[k]:
            k = soma_children[k][0]
            chain.append(k)
        if len(chain) == len(soma_idx):
            return dict(kind="chain", root=root, idx=soma_idx,
                        pts=[tree.xyz[k].copy() for k in chain],
                        diam=[2.0 * float(tree.r[k]) for k in chain])
    pts, d = cyl()
    return dict(kind="fallback_cylinder", root=root, idx=soma_idx, pts=pts, diam=d)


def unbranched_sections(tree: SwcTree, skip_types: Sequence[int] = ()) -> List[dict]:
    """Split the non-soma points into unbranched runs.

    Returns dicts with: pts (indices in order), parent_point (index or -1),
    parent_is_soma, type.
    """
    skip = set(int(t) for t in skip_types)
    is_soma = tree.types == 1
    order: List[int] = []
    stack = [int(k) for k in np.where(tree.parent == -1)[0]][::-1]
    while stack:  # depth-first, parents before children, file order among siblings
        k = stack.pop()
        order.append(k)
        stack.extend(reversed(tree.children[k]))
    sec_of: Dict[int, int] = {}
    secs: List[dict] = []
    for k in order:
        if is_soma[k] or int(tree.types[k]) in skip:
            continue
        p = int(tree.parent[k])
        if p >= 0 and int(tree.types[p]) in skip:
            continue  # descendant of a skipped neurite
        starts = (
            p < 0 or is_soma[p] or tree.types[p] != tree.types[k]
            or len(tree.children[p]) > 1 or p not in sec_of
        )
        if starts:
            sec_of[k] = len(secs)
            secs.append(dict(pts=[k], parent_point=p, parent_is_soma=bool(p >= 0 and is_soma[p]),
                             type=int(tree.types[k])))
        else:
            sec_of[k] = sec_of[p]
            secs[sec_of[p]]["pts"].append(k)
    for s in secs:
        p = s["parent_point"]
        s["parent_section"] = sec_of.get(p, -1) if (p >= 0 and not s["parent_is_soma"]) else -1
    return secs


def section_points(tree: SwcTree, sec: dict, branch_start: str = "parent"):
    """3-D points (file frame) and diameters of one unbranched section."""
    idx = sec["pts"]
    pts = [tree.xyz[k].copy() for k in idx]
    diam = [2.0 * float(tree.r[k]) for k in idx]
    p = sec["parent_point"]
    if p >= 0 and not sec["parent_is_soma"]:
        pts.insert(0, tree.xyz[p].copy())
        diam.insert(0, 2.0 * float(tree.r[p]) if branch_start == "parent" else diam[0])
    if len(pts) < 2 or sum(_seglen(pts[i], pts[i + 1]) for i in range(len(pts) - 1)) <= 0.0:
        # single-point section: give it a nominal 1-um stub pointing away from its parent
        ref = tree.xyz[p] if p >= 0 else pts[0] - np.array([1.0, 0.0, 0.0])
        v = pts[-1] - ref
        nv = float(np.linalg.norm(v))
        v = v / nv if nv > 0 else np.array([1.0, 0.0, 0.0])
        pts = [pts[-1] - v, pts[-1]]
        diam = [diam[-1], diam[-1]]
    return pts, diam


def axon_main_path(tree: SwcTree) -> Optional[dict]:
    """Path from the axon stem to the farthest axon tip (by path length)."""
    ax = np.where(tree.types == 2)[0]
    if ax.size == 0:
        return None
    stems = [int(k) for k in ax if tree.parent[k] < 0 or tree.types[tree.parent[k]] != 2]
    best = None
    for stem in stems:
        dist = {stem: 0.0}
        stack = [stem]
        tips = []
        while stack:
            k = stack.pop()
            kids = [j for j in tree.children[k] if tree.types[j] == 2]
            if not kids:
                tips.append(k)
            for j in kids:
                dist[j] = dist[k] + _seglen(tree.xyz[j], tree.xyz[k])
                stack.append(j)
        tip = max(tips, key=lambda t: dist[t])
        if best is None or dist[tip] > best["length"]:
            path = [tip]
            while path[-1] != stem:
                path.append(int(tree.parent[path[-1]]))
            path.reverse()
            p = int(tree.parent[stem])
            best = dict(
                stem=stem, tip=tip, pts=path, length=float(dist[tip]),
                arc=np.array([dist[k] for k in path]),
                parent_point=p,
                stem_gap=_seglen(tree.xyz[stem], tree.xyz[p]) if p >= 0 else 0.0,
                n_axon_points=int(len(dist)),
                total_axon_length=float(sum(
                    _seglen(tree.xyz[k], tree.xyz[tree.parent[k]]) for k in dist if k != stem)),
            )
    return best


def swc_reference_geometry(tree: SwcTree, branch_start: str = "parent") -> dict:
    """Length and area of the reconstruction by kind, in the importer's convention."""
    out: Dict[str, Dict[str, float]] = {}
    for sec in unbranched_sections(tree):
        pts, diam = section_points(tree, sec, branch_start)
        kind = kind_of(sec["type"])
        d = out.setdefault(kind, dict(length=0.0, area=0.0, n_sections=0))
        d["n_sections"] += 1
        for i in range(len(pts) - 1):
            ell = _seglen(pts[i], pts[i + 1])
            d["length"] += ell
            d["area"] += frustum_area(ell, diam[i], diam[i + 1])
    lay = soma_layout(tree)
    L = sum(_seglen(lay["pts"][i], lay["pts"][i + 1]) for i in range(len(lay["pts"]) - 1))
    A = sum(frustum_area(_seglen(lay["pts"][i], lay["pts"][i + 1]), lay["diam"][i], lay["diam"][i + 1])
            for i in range(len(lay["pts"]) - 1))
    out["soma"] = dict(length=L, area=A, n_sections=1, kind=lay["kind"])
    return out


# --------------------------------------------------------------------------- #
# rigid transform
# --------------------------------------------------------------------------- #
def rotation_to_z(a: np.ndarray) -> np.ndarray:
    """Rotation matrix that takes direction ``a`` on to +z (smallest rotation)."""
    a = np.asarray(a, float)
    n = float(np.linalg.norm(a))
    if n <= 0:
        return np.eye(3)
    a = a / n
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, z)
    s = float(np.linalg.norm(v))
    c = float(np.dot(a, z))
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def rotation_about_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def dendritic_axis(tree: SwcTree, mode: Optional[str]) -> Optional[np.ndarray]:
    """Direction from the soma root to the centroid of the apical tree ('apical'),
    of all dendrites ('dendrite'), or 'auto' = apical if present, else all dendrites."""
    if mode is None or mode == "none":
        return None
    root = soma_layout(tree)["root"]
    if mode in ("apical", "auto"):
        sel = np.where(tree.types == 4)[0]
        if sel.size == 0 and mode == "auto":
            sel = np.where((tree.types == 3) | (tree.types == 4))[0]
    else:
        sel = np.where((tree.types == 3) | (tree.types == 4))[0]
    if sel.size == 0:
        return None
    return tree.xyz[sel].mean(axis=0) - tree.xyz[root]


# --------------------------------------------------------------------------- #
# NEURON instantiation
# --------------------------------------------------------------------------- #
def lambda_f(pts: Sequence[np.ndarray], diam: Sequence[float], freq: float, Ra: float, cm: float) -> float:
    """AC length constant (um) of a section given by 3-D points (as lambda_f in stdlib.hoc)."""
    L = sum(_seglen(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    if L <= 0:
        return 1e9
    lam = 0.0
    for i in range(len(pts) - 1):
        lam += _seglen(pts[i], pts[i + 1]) / math.sqrt(max(diam[i] + diam[i + 1], 1e-9))
    lam *= math.sqrt(2.0) * 1e-5 * math.sqrt(4.0 * math.pi * freq * Ra * cm)
    return L / lam


def nseg_d_lambda(pts, diam, d_lambda: float = 0.1, freq: float = 100.0, Ra: float = 35.4, cm: float = 1.0) -> int:
    L = sum(_seglen(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    lam = lambda_f(pts, diam, freq, Ra, cm)
    return int((L / (d_lambda * lam) + 0.9) / 2) * 2 + 1


@dataclass
class BuiltCell:
    soma: object
    all_sections: List[object]
    by_kind: Dict[str, List[object]]
    ais: Optional[object]
    axon_path: Optional[dict]          # model frame: xyz (M,3), arc (M,), diam (M,), length, ais_end_arc
    meta: List[dict]                   # per section: name, kind, swc_id, nseg, L
    morph_file: str
    position: np.ndarray
    rotation: np.ndarray
    soma_kind: str
    stats: Dict[str, float] = field(default_factory=dict)


def _default_name(kind: str, swc_id: int) -> str:
    return f"{kind}_{swc_id}"


def build_cell(
    swc,
    name_fn: Callable[[str, int], str] = _default_name,
    *,
    position: Optional[Sequence[float]] = None,
    align: Optional[str] = None,
    azimuth: float = 0.0,
    axon_mode: str = "full",
    ais_length: float = 30.0,
    d_lambda: float = 0.1,
    freq: float = 100.0,
    Ra: float = 35.4,
    cm: float = 1.0,
    set_Ra: bool = False,
    branch_start: str = "parent",
) -> BuiltCell:
    """Instantiate one reconstruction.  ``swc`` is a path or a SwcTree."""
    from neuron import h

    tree = swc if isinstance(swc, SwcTree) else read_swc(swc)
    lay = soma_layout(tree)
    root_xyz = tree.xyz[lay["root"]].copy()
    pos = np.zeros(3) if position is None else np.asarray(position, float).reshape(3)
    axis = dendritic_axis(tree, align)
    R = rotation_to_z(axis) if axis is not None else np.eye(3)
    if azimuth:
        R = rotation_about_z(float(azimuth)) @ R

    def tf(p):
        return R @ (np.asarray(p, float) - root_xyz) + pos

    def make(name, pts_file, diam, nseg):
        sec = h.Section(name=name)
        if set_Ra:
            sec.Ra = Ra
        h.pt3dclear(sec=sec)
        for p, d in zip(pts_file, diam):
            q = tf(p)
            h.pt3dadd(float(q[0]), float(q[1]), float(q[2]), float(max(d, 1e-3)), sec=sec)
        sec.nseg = int(nseg)
        return sec

    all_sections: List[object] = []
    by_kind: Dict[str, List[object]] = {}
    meta: List[dict] = []

    def register(sec, kind, swc_id, pts_file, diam):
        all_sections.append(sec)
        by_kind.setdefault(kind, []).append(sec)
        L = sum(_seglen(pts_file[i], pts_file[i + 1]) for i in range(len(pts_file) - 1))
        A = sum(frustum_area(_seglen(pts_file[i], pts_file[i + 1]), diam[i], diam[i + 1])
                for i in range(len(pts_file) - 1))
        meta.append(dict(name=sec.name(), kind=kind, swc_id=int(swc_id), nseg=int(sec.nseg), L=L, area=A))

    # ---- soma -------------------------------------------------------------
    soma = make(name_fn("soma", int(tree.ids[lay["root"]])), lay["pts"], lay["diam"], 1)
    register(soma, "soma", int(tree.ids[lay["root"]]), lay["pts"], lay["diam"])
    soma_c = tf(root_xyz)

    # ---- dendrites (and the full axon when requested) ----------------------
    skip = () if axon_mode == "full" else (2,)
    secs = unbranched_sections(tree, skip_types=skip)
    built: List[object] = []
    for s in secs:
        pts, diam = section_points(tree, s, branch_start)
        kind = kind_of(s["type"])
        sec = make(name_fn(kind, int(tree.ids[s["pts"][0]])), pts, diam,
                   nseg_d_lambda(pts, diam, d_lambda, freq, Ra, cm))
        if s["parent_is_soma"] or s["parent_section"] < 0:
            sec.connect(soma(0.5))
            # keep the reconstructed position: the 3-D points must not be translated on to
            # the soma centre when NEURON (re)computes the shape
            h.pt3dstyle(1, float(soma_c[0]), float(soma_c[1]), float(soma_c[2]), sec=sec)
        else:
            sec.connect(built[s["parent_section"]](1.0))
        built.append(sec)
        register(sec, kind, int(tree.ids[s["pts"][0]]), pts, diam)

    # ---- axon: initial segment only -----------------------------------------
    ais = None
    axon_path = None
    mp = axon_main_path(tree)
    if mp is not None:
        pts_m = np.array([tf(tree.xyz[k]) for k in mp["pts"]])
        axon_path = dict(
            xyz=pts_m, arc=np.asarray(mp["arc"], float),
            diam=np.array([2.0 * float(tree.r[k]) for k in mp["pts"]]),
            length=float(mp["length"]), stem_gap=float(mp["stem_gap"]),
            total_axon_length=float(mp["total_axon_length"]),
            stem_swc_id=int(tree.ids[mp["stem"]]), tip_swc_id=int(tree.ids[mp["tip"]]),
            ais_end_arc=0.0, parent_is_soma=bool(mp["parent_point"] >= 0 and tree.types[mp["parent_point"]] == 1),
        )
        if axon_mode == "ais_only":
            ais_len = float(min(max(ais_length, 1.0), max(mp["length"], 1.0)))
            arc = np.asarray(mp["arc"], float)
            keep = [i for i in range(len(arc)) if arc[i] < ais_len - 1e-9]
            pts_f = [tree.xyz[mp["pts"][i]].copy() for i in keep]
            dia_f = [2.0 * float(tree.r[mp["pts"][i]]) for i in keep]
            j = keep[-1] + 1 if keep else 0
            if j < len(arc):  # interpolate the end point at exactly ais_len
                a0 = arc[j - 1] if j > 0 else 0.0
                w = (ais_len - a0) / max(arc[j] - a0, 1e-12)
                p0 = tree.xyz[mp["pts"][j - 1]] if j > 0 else tree.xyz[mp["pts"][0]]
                p1 = tree.xyz[mp["pts"][j]]
                d0 = 2.0 * float(tree.r[mp["pts"][j - 1]]) if j > 0 else 2.0 * float(tree.r[mp["pts"][0]])
                d1 = 2.0 * float(tree.r[mp["pts"][j]])
                pts_f.append(p0 + w * (p1 - p0))
                dia_f.append(d0 + w * (d1 - d0))
            if len(pts_f) < 2:
                pts_f = [tree.xyz[mp["pts"][0]].copy(), tree.xyz[mp["pts"][min(1, len(mp["pts"]) - 1)]].copy()]
                dia_f = [dia_f[0], dia_f[0]]
            L_ais = sum(_seglen(pts_f[i], pts_f[i + 1]) for i in range(len(pts_f) - 1))
            nseg_ais = int(max(3, 2 * int(L_ais / 20.0) + 1))
            ais = make(name_fn("axon", int(tree.ids[mp["stem"]])), pts_f, dia_f, nseg_ais)
            pp = mp["parent_point"]
            if pp < 0 or tree.types[pp] == 1:
                ais.connect(soma(0.5))
                h.pt3dstyle(1, float(soma_c[0]), float(soma_c[1]), float(soma_c[2]), sec=ais)
            else:
                par = None
                for s, sec in zip(secs, built):
                    if s["pts"][-1] == pp:
                        par = sec
                        break
                ais.connect(par(1.0) if par is not None else soma(0.5))
            register(ais, "axon", int(tree.ids[mp["stem"]]), pts_f, dia_f)
            axon_path["ais_end_arc"] = float(L_ais)

    stats: Dict[str, float] = {}
    for m in meta:
        stats[f"L_{m['kind']}"] = stats.get(f"L_{m['kind']}", 0.0) + m["L"]
        stats[f"A_{m['kind']}"] = stats.get(f"A_{m['kind']}", 0.0) + m["area"]
        stats[f"nsec_{m['kind']}"] = stats.get(f"nsec_{m['kind']}", 0) + 1
        stats[f"nseg_{m['kind']}"] = stats.get(f"nseg_{m['kind']}", 0) + m["nseg"]
    stats["nseg_total"] = int(sum(m["nseg"] for m in meta))
    stats["nsec_total"] = len(meta)

    return BuiltCell(
        soma=soma, all_sections=all_sections, by_kind=by_kind, ais=ais, axon_path=axon_path,
        meta=meta, morph_file=tree.path, position=pos, rotation=R, soma_kind=lay["kind"], stats=stats,
    )


# --------------------------------------------------------------------------- #
# geometry of instantiated sections (used by the LFP recorder and by tests)
# --------------------------------------------------------------------------- #
def section_pt3d(sec) -> np.ndarray:
    """(n3d, 5) array: x, y, z, diam, arc of the 3-D points of a section."""
    n = int(sec.n3d())
    out = np.empty((n, 5))
    for i in range(n):
        out[i] = (sec.x3d(i), sec.y3d(i), sec.z3d(i), sec.diam3d(i), sec.arc3d(i))
    return out


def segment_endpoints(sec):
    """Start and end coordinates of every segment of a section, from its 3-D points.

    Returns (start (nseg,3), end (nseg,3), diam (nseg,)).  A section without 3-D
    points gets no coordinates (returns None).
    """
    n = int(sec.n3d())
    if n < 2:
        return None
    p = section_pt3d(sec)
    arc = p[:, 4]
    L = float(arc[-1])
    nseg = int(sec.nseg)
    if L <= 0:
        return None
    edges = np.linspace(0.0, L, nseg + 1)
    xyz = np.column_stack([np.interp(edges, arc, p[:, k]) for k in range(3)])
    diam = np.array([seg.diam for seg in sec])
    return xyz[:-1], xyz[1:], diam
