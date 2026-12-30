# -*- coding: utf-8 -*-
"""Test 1 - geometry of the corrected SWC import.

For every reconstruction used by Sections 3-6:
  * path length per neurite type, measured directly on the SWC file
    (sum of |x_k - x_parent| over points whose parent is not a soma point),
    against the summed length of the instantiated NEURON sections;
  * membrane area: truncated cones of the SWC file (every point closes a cone that
    starts at its parent point) against the summed segment areas that NEURON reports;
  * number of sections / segments, soma representation, main axon path;
  * what the baseline import produced for the same file (for the record);
  * orientation after alignment.

Pass criterion: |relative error| <= 1 % for length and area of every neurite type.

Run from the repository root:  python run/test_geometry.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from neuron import h  # noqa: E402

from revcore import swc_import as si  # noqa: E402

TOL = 0.01


def raw_swc_measures(tree: si.SwcTree) -> dict:
    """Independent of the section-splitting code."""
    out = {}
    for k in range(tree.n):
        t = int(tree.types[k])
        if t == 1:
            continue
        p = int(tree.parent[k])
        if p < 0 or tree.types[p] == 1:
            continue
        ell = float(np.linalg.norm(tree.xyz[k] - tree.xyz[p]))
        d = out.setdefault(si.kind_of(t), dict(length=0.0, area_child_diam=0.0, area_parent_diam=0.0, n_points=0))
        d["length"] += ell
        rk, rp = float(tree.r[k]), float(tree.r[p])
        # importer convention: a branch starts with the diameter of its own first point
        first_of_branch = (tree.types[p] != tree.types[k]) or (len(tree.children[p]) > 1)
        d["area_child_diam"] += si.frustum_area(ell, 2 * (rk if first_of_branch else rp), 2 * rk)
        d["area_parent_diam"] += si.frustum_area(ell, 2 * rp, 2 * rk)
    for k in range(tree.n):
        t = int(tree.types[k])
        if t != 1:
            out.setdefault(si.kind_of(t), dict(length=0.0, area_child_diam=0.0, area_parent_diam=0.0, n_points=0))
            out[si.kind_of(t)]["n_points"] += 1
    return out


def baseline_import_measures(tree: si.SwcTree) -> dict:
    """What the baseline Section_5 create_neuron_from_swc instantiated for this file:
    one section per point with L = diam = 2 r, soma = first soma point only, points whose
    parent chain passes through another soma point dropped."""
    soma_idx = np.where(tree.types == 1)[0]
    first = int(soma_idx[0])
    kept = {first}
    L = {}
    A = {}
    n = {}
    for k in range(tree.n):
        if tree.types[k] == 1:
            continue
        p = int(tree.parent[k])
        if p not in kept:
            continue
        kept.add(k)
        kind = si.kind_of(int(tree.types[k]))
        d = 2.0 * float(tree.r[k])
        L[kind] = L.get(kind, 0.0) + d
        A[kind] = A.get(kind, 0.0) + math.pi * d * d
        n[kind] = n.get(kind, 0) + 1
    d0 = 2.0 * float(tree.r[first])
    return dict(L=L, A=A, n=n, soma_L=d0, soma_area=math.pi * d0 * d0,
                n_sections=len(kept), dropped_points=int(tree.n - len(soma_idx) - (len(kept) - 1)))


def neuron_measures(cell: si.BuiltCell) -> dict:
    out = {}
    for kind, secs in cell.by_kind.items():
        L = sum(float(s.L) for s in secs)
        A = sum(float(seg.area()) for s in secs for seg in s)
        out[kind] = dict(length=L, area=A, n_sections=len(secs), nseg=sum(int(s.nseg) for s in secs))
    return out


def first_branch_arc(tree: si.SwcTree) -> float:
    mp = si.axon_main_path(tree)
    if mp is None:
        return float("nan")
    for i, k in enumerate(mp["pts"]):
        if len([j for j in tree.children[k] if tree.types[j] == 2]) > 1:
            return float(mp["arc"][i])
    return float(mp["length"])


def main() -> int:
    files = sorted(set(
        glob.glob(os.path.join(ROOT, "Section_4", "neuron_morphologies", "*", "*.swc"))
        + glob.glob(os.path.join(ROOT, "Section_3", "neuron_morphologies", "*", "*.swc"))
        + glob.glob(os.path.join(ROOT, "Section_6", "neuron_morphologies", "*", "*.swc"))
    ))
    from revcore.protocol import morphology_paths, verify_swc
    for section in (3, 4, 6):
        morphology_paths(section)
    seen = {}
    for f in files:  # identical files appear in several section folders
        verify_swc(f)
        seen.setdefault(os.path.basename(f), f)
    report = {}
    worst = 0.0
    n_fail = 0
    for base, f in sorted(seen.items()):
        tree = si.read_swc(f)
        raw = raw_swc_measures(tree)
        old = baseline_import_measures(tree)
        is_neuron = bool(np.any((tree.types == 3) | (tree.types == 4)) and np.any(tree.types == 2))
        cell = si.build_cell(tree, lambda kind, i, b=base: f"{kind}_{i}_{b[:8]}",
                             position=(0.0, 0.0, 0.0), align="auto" if is_neuron else None, axon_mode="full")
        nm = neuron_measures(cell)
        rec = dict(file=os.path.relpath(f, ROOT), soma_kind=cell.soma_kind,
                   soma_L=float(cell.soma.L), soma_diam=float(cell.soma(0.5).diam),
                   soma_area=float(sum(seg.area() for seg in cell.soma)),
                   nsec=cell.stats["nsec_total"], nseg=cell.stats["nseg_total"], kinds={},
                   baseline=dict(n_sections=old["n_sections"], soma_L=old["soma_L"], soma_area=old["soma_area"],
                                 dropped_points=old["dropped_points"], L=old["L"], A=old["A"]))
        print(f"\n=== {base}  ({tree.n} SWC points)")
        print(f"  soma: {cell.soma_kind}; L={rec['soma_L']:.2f} um diam={rec['soma_diam']:.2f} um "
              f"area={rec['soma_area']:.0f} um2   | baseline import: L=diam={old['soma_L']:.2f} um "
              f"area={old['soma_area']:.0f} um2")
        print(f"  sections={rec['nsec']}  segments={rec['nseg']}   | baseline import: {old['n_sections']} sections "
              f"(1 segment each), {old['dropped_points']} SWC points dropped")
        for kind in sorted(raw):
            r, m = raw[kind], nm.get(kind, dict(length=0.0, area=0.0, n_sections=0, nseg=0))
            eL = (m["length"] - r["length"]) / r["length"] if r["length"] > 0 else 0.0
            eA = (m["area"] - r["area_parent_diam"]) / r["area_parent_diam"] if r["area_parent_diam"] > 0 else 0.0
            ok = abs(eL) <= TOL and abs(eA) <= TOL
            worst = max(worst, abs(eL), abs(eA))
            n_fail += 0 if ok else 1
            rec["kinds"][kind] = dict(swc_length=r["length"], nrn_length=m["length"], rel_err_length=eL,
                                      swc_area=r["area_parent_diam"], swc_area_child_diam=r["area_child_diam"],
                                      nrn_area=m["area"], rel_err_area=eA,
                                      n_sections=m["n_sections"], nseg=m["nseg"], n_points=r["n_points"])
            print(f"  {kind:7s} length SWC {r['length']:9.1f} um | NEURON {m['length']:9.1f} um ({eL:+.3%})   "
                  f"area SWC {r['area_parent_diam']:9.0f} um2 | NEURON {m['area']:9.0f} um2 ({eA:+.3%})   "
                  f"sections {m['n_sections']:4d} segs {m['nseg']:5d}   "
                  f"| baseline: L {old['L'].get(kind, 0.0):7.1f} um, area {old['A'].get(kind, 0.0):6.0f} um2   "
                  f"{'OK' if ok else 'FAIL'}")
        if cell.axon_path is not None:
            ap = cell.axon_path
            mean_d = 2.0 * float(np.mean(tree.r[tree.types == 2]))
            rec["axon"] = dict(main_path_length=ap["length"], stem_gap=ap["stem_gap"],
                               total_axon_length=ap["total_axon_length"], mean_diam=mean_d,
                               first_branch_arc=first_branch_arc(tree),
                               main_path_mean_diam=float(np.mean(ap["diam"])),
                               diam_first_30um=float(np.mean(ap["diam"][ap["arc"] <= 30.0])))
            print(f"  axon main path (stem -> farthest tip) {ap['length']:.1f} um (+ {ap['stem_gap']:.1f} um from the "
                  f"parent point); whole axon {ap['total_axon_length']:.0f} um; mean diam all points {mean_d:.3f} um, "
                  f"main path {rec['axon']['main_path_mean_diam']:.3f} um, first 30 um "
                  f"{rec['axon']['diam_first_30um']:.3f} um; first branch at {rec['axon']['first_branch_arc']:.1f} um")
        if is_neuron:
            # orientation check in the model frame
            def centroid(kind):
                secs = cell.by_kind.get(kind, [])
                if not secs:
                    return None
                pts = np.vstack([si.section_pt3d(s)[:, :3] for s in secs])
                return pts.mean(axis=0), pts.min(axis=0), pts.max(axis=0)
            for kind in ("apical", "basal", "axon"):
                c = centroid(kind)
                if c is not None:
                    rec.setdefault("frame", {})[kind] = dict(centroid=c[0].tolist(), zmin=float(c[1][2]), zmax=float(c[2][2]))
                    print(f"  model frame {kind:6s}: centroid ({c[0][0]:7.1f}, {c[0][1]:7.1f}, {c[0][2]:7.1f})  "
                          f"z from {c[1][2]:7.1f} to {c[2][2]:7.1f}")
        # INFORMATION ONLY: what h.define_shape would do to the reconstructed 3-D points.  The importer sets
        # pt3dstyle(1, soma centre) on the neurites of the soma; for the contour somas of the interneurons define_shape
        # moves them by several um.  Nothing in the project calls define_shape, the geometry is unchanged through
        # finitialize and continuerun, so this is not a failure.  Two attempts at a fix (soma(0.5); the neurite's own first
        # point) did not remove the shift, the second made it larger, so the original call is kept.  Done last: it moves points.
        def _pts(c):
            return {s.name(): np.array([[h.x3d(i, sec=s), h.y3d(i, sec=s), h.z3d(i, sec=s)] for i in range(int(h.n3d(sec=s)))])
                    for s in c.all_sections}
        before = _pts(cell)
        h.define_shape()
        after = _pts(cell)
        shift = max([float(np.max(np.linalg.norm(after[k] - before[k], axis=1))) for k in before if len(before[k])] or [0.0])
        rec["define_shape_max_shift_um"] = shift
        print(f"  define_shape() (information only, never called by the project): largest shift of a 3-D point {shift:.4g} um")
        report[base] = rec
        for s in cell.all_sections:
            h.delete_section(sec=s)
    out = os.path.join(ROOT, "run", "out")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "test_geometry.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(f"\nworst relative error {worst:.4%}; failures {n_fail}")
    print("TEST GEOMETRY:", "PASS" if n_fail == 0 else "FAIL")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
