# -*- coding: utf-8 -*-
"""Checks of revcore.pair_cell (the building blocks of the two-cell sections).

    python run/test_pair_cell.py

1. geometry of the four Section_3 cells against the reconstruction (length by kind, soma, frame);
2. chain layout for the two axon options;
3. segment currents: current conservation and the spreading on to 3-D intervals;
4. conduction measure on synthetic traces;
5. the variation stream is reproducible.
Prints PASS/FAIL per check and ends with RESULT: PASS or RESULT: FAIL.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from neuron import h  # noqa: E402

from revcore import flags, pair_cell, swc_import  # noqa: E402

MORPH = os.path.join(ROOT, "Section_3", "neuron_morphologies")
FILES = {
    "c10261": os.path.join(MORPH, "pyramidal_neuron", "c10261.CNG.swc"),
    "c11471": os.path.join(MORPH, "pyramidal_neuron", "c11471.CNG.swc"),
    "DL43j_LK": os.path.join(MORPH, "interneuron", "DL43j_LK.CNG.swc"),
    "TF35": os.path.join(MORPH, "interneuron", "TF35-Axo-axonic-cell.CNG.swc"),
}

ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all = ok_all and bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")


def main():
    h.load_file("stdrun.hoc")
    print("files:", {k: os.path.basename(v) for k, v in FILES.items()})

    # ---- 1. geometry ---------------------------------------------------------
    print("1. geometry")
    for key, path in FILES.items():
        tree = swc_import.read_swc(path)
        ref = swc_import.swc_reference_geometry(tree)
        ref_dend = sum(v["length"] for k, v in ref.items() if k not in ("soma", "axon"))
        cell = pair_cell.build(path)
        L_dend = sum(float(s.L) for s in cell.dend)
        want = np.array([0.0, 0.0, flags.pair_soma_z()])
        d_root = min(float(np.linalg.norm(np.array([cell.soma.x3d(i), cell.soma.y3d(i), cell.soma.z3d(i)]) - want))
                     for i in range(int(cell.soma.n3d())))
        zs = np.array([s.z3d(int(s.n3d()) - 1) for s in cell.dend])
        mean_d = float(np.mean(2.0 * tree.r[tree.types == 2])) if np.any(tree.types == 2) else float("nan")
        print(f"   {key}: sections {len(cell.all_sections)} (dend {len(cell.dend)}, axon {len(cell.axon)}), "
              f"segments {cell.rev['n_segments']}, dendrite {L_dend:.1f} um (file {ref_dend:.1f}), "
              f"main axon path {cell.rev['main_axon_path_um']}, all axon {cell.rev['total_reconstructed_axon_um']}, "
              f"mean axon diam {mean_d:.3f} um, AIS diam {cell.axon[0].diam if cell.axon else None}, "
              f"dend tip z range [{zs.min():.0f}, {zs.max():.0f}], soma kind {cell.rev['soma_kind']}, "
              f"other kinds {cell.rev['other_swc_kinds_as_dendrite']}")
        check(f"{key}: dendritic length equals the reconstruction", abs(L_dend - ref_dend) <= 1e-3 * max(ref_dend, 1.0),
              f"{L_dend:.2f} vs {ref_dend:.2f}")
        check(f"{key}: soma root point at (0, 0, {flags.pair_soma_z()})", d_root < 1e-3, f"distance {d_root:.2e} um")
        if flags.fixed_axon():
            check(f"{key}: one initial segment of {flags.ais_length_um()} um",
                  len(cell.axon) == 1 and abs(cell.axon[0].L - min(flags.ais_length_um(), cell.rev['main_axon_path_um'])) < 1e-3,
                  f"L = {cell.axon[0].L:.3f}" if cell.axon else "no axon")
        names = [s.name() for s in cell.all_sections]
        check(f"{key}: every section once in all_sections", len(set(id(s) for s in cell.all_sections)) == len(names))
        del cell

    # ---- 2. chain ------------------------------------------------------------
    print("2. chain")
    for opt, env in (("P", {"NIMG_REV_CHAIN_LENGTH_UM": "100", "NIMG_REV_CHAIN_FIT": "truncate"}),
                     ("R", {"NIMG_REV_CHAIN_LENGTH_UM": "full", "NIMG_REV_CHAIN_FIT": "adjust"})):
        os.environ.update(env)
        cell = pair_cell.build(FILES["c10261"])
        n_before = len(cell.all_sections)
        ch = pair_cell.attach_chain(cell, node_len=1.0, internode_len=80.0, diam=1.0,
                                    node_name=lambda i: f"t_node_{i}", internode_name=lambda i: f"t_internode_{i}",
                                    Ra=100.0)
        L = sum(float(s.L) for s in ch["sections"])
        print(f"   option {opt}: {len(ch['nodes'])} nodes, {len(ch['internodes'])} internodes, internode {ch['internode_len']:.2f} um, "
              f"chain {L:.1f} um, node centres {[round(x, 1) for x in ch['node_mid_um'][:3]]} ... {round(ch['node_mid_um'][-1], 1)}, "
              f"last section is node: {ch['last_section_is_node']}")
        check(f"option {opt}: chain sections appended to all_sections", len(cell.all_sections) == n_before + len(ch["sections"]))
        check(f"option {opt}: cell.axon is the chain", cell.axon == ch["sections"])
        check(f"option {opt}: chain starts at the end of the initial segment",
              ch["sections"][0].parentseg().sec.name() == cell._rev_built.ais.name() and ch["sections"][0].parentseg().x == 1.0)
        if opt == "P":
            check("option P: chain length 100 um", abs(L - 100.0) < 1e-3, f"{L:.3f}")
        else:
            want = cell.rev["main_axon_path_um"] - cell._rev_built.axon_path["ais_end_arc"]
            check("option R: chain covers the main axon path", abs(L - want) < 1e-3, f"{L:.2f} vs {want:.2f}")
        # second call replaces the chain
        old_n = len(cell.axon)
        n_nrn_before = sum(1 for _ in h.allsec())
        pair_cell.attach_chain(cell, node_len=1.0, internode_len=60.0, diam=1.0,
                               node_name=lambda i: f"t_node_{i}", internode_name=lambda i: f"t_internode_{i}", Ra=100.0)
        check(f"option {opt}: rebuilding replaces the chain", len(set(id(s) for s in cell.all_sections)) == len(cell.all_sections)
              and len(cell.all_sections) == n_before + len(cell.axon))
        n_nrn_after = sum(1 for _ in h.allsec())
        n_children = len(h.SectionRef(sec=cell._rev_built.ais).child)
        check(f"option {opt}: the first chain is deleted in NEURON as well (12-03 audit)",
              n_nrn_after - n_nrn_before == len(cell.axon) - old_n and n_children == 1,
              f"sections {n_nrn_before} -> {n_nrn_after} (chain {old_n} -> {len(cell.axon)}), children of the initial segment {n_children}")
        del cell, ch

    # ---- 3. segment currents ---------------------------------------------------
    print("3. segment currents")
    os.environ.update({"NIMG_REV_CHAIN_LENGTH_UM": "100", "NIMG_REV_CHAIN_FIT": "truncate"})
    cell = pair_cell.build(FILES["c10261"])
    ch = pair_cell.attach_chain(cell, node_len=1.0, internode_len=80.0, diam=1.0,
                                node_name=lambda i: f"u_node_{i}", internode_name=lambda i: f"u_internode_{i}", Ra=100.0)
    for sec in cell.all_sections:
        sec.insert("hh")
    stim = h.IClamp(cell.soma(0.5))
    stim.delay, stim.dur, stim.amp = 5.0, 0.3, 6.0
    cv = h.CVode()
    cv.use_fast_imem(1)
    cv.active(1)
    sc = pair_cell.SegmentCurrents(cell.all_sections)
    n_int = sum(int(s.n3d()) - 1 for s in cell.all_sections)
    n_seg = sum(int(s.nseg) for s in cell.all_sections)
    t = h.Vector()
    t.record(h._ref_t)
    h.finitialize(-65.0)
    h.continuerun(15.0)
    cur, diag = sc.collect()
    tt = np.array(t)
    print(f"   {diag}")
    check("one vector per segment", diag["n_segments"] == n_seg, f"{diag['n_segments']} vs {n_seg}")
    check("one row per 3-D interval", cur.shape[0] == n_int, f"{cur.shape[0]} vs {n_int}")
    check("every segment's current is distributed exactly once",
          abs(diag["weight_column_sum_min"] - 1.0) < 1e-6 and abs(diag["weight_column_sum_max"] - 1.0) < 1e-6)
    net = cur.sum(axis=0, dtype=np.float64)
    on = (tt > 5.02) & (tt < 5.28)
    off = (tt < 4.9) | (tt > 5.5)
    print(f"   net current: during the pulse {np.median(net[on]):.4f} nA (injected 6 nA), outside max |.| {np.max(np.abs(net[off])):.2e} nA; "
          f"sum of |segment currents| max {diag['max_sum_abs_current_nA']:.2f} nA")
    check("net membrane current equals the injected current during the pulse", abs(abs(np.median(net[on])) - 6.0) < 0.02)
    check("net membrane current is zero outside the pulse", np.max(np.abs(net[off])) < 1e-3 * diag["max_sum_abs_current_nA"])
    cv.active(0)
    cv.use_fast_imem(0)
    del cell, ch, sc, stim

    # ---- 4. conduction measure -------------------------------------------------
    print("4. conduction measure")
    t = np.arange(0.0, 20.0, 0.005)

    def ap(t0, peak):
        return -70.0 + (peak + 70.0) * np.exp(-0.5 * ((t - t0) / 0.3) ** 2)

    mids = [0.5, 100.5, 200.5, 300.5]
    good = [ap(10.0 + 0.1 * i, 30.0) for i in range(4)]
    r = pair_cell.chain_conduction(t, good, mids, t_from=5.0, t_to=15.0, release_threshold=-34.0)
    check("propagating spike: reaches the last node", r["reaches_last_node"] and r["first_node_below_level"] is None)
    check("propagating spike: velocity 1.000 m/s", abs(r["velocity_m_s"] - 1.0) < 2e-3, f"{r['velocity_m_s']:.5f}")
    bad = [ap(10.0, 30.0), ap(10.1, -10.0), ap(10.2, -45.0), ap(10.3, -60.0)]
    r = pair_cell.chain_conduction(t, bad, mids, t_from=5.0, t_to=15.0, release_threshold=-34.0)
    check("failing spike: not at the last node, no velocity, failure located at node 2",
          (not r["reaches_last_node"]) and r["velocity_m_s"] is None and r["first_node_below_level"] == 2
          and r["last_node_reaches_release_threshold"] is False, str({k: r[k] for k in ("node_peaks_mV", "first_node_below_level")}))

    # ---- 5. variation stream -----------------------------------------------------
    print("5. variation stream")
    a = pair_cell.variation_rng(3, 0).normal(0, 0.05, 4)
    b = pair_cell.variation_rng(3, 0).normal(0, 0.05, 4)
    c = pair_cell.variation_rng(3, 1).normal(0, 0.05, 4)
    d = pair_cell.variation_rng(4, 0).normal(0, 0.05, 4)
    check("same repeat, same cell: identical", np.array_equal(a, b))
    check("pre/post and repeats differ", not np.array_equal(a, c) and not np.array_equal(a, d),
          f"seed {pair_cell.variation_seed(3, 0)}")

    print("RESULT:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
