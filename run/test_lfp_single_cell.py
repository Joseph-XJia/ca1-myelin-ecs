# -*- coding: utf-8 -*-
"""Tests 2 and 3 - transmembrane currents and extracellular potential of one cell.

A. Independent reference.  The same reconstruction is loaded by LFPy (its own
   Import3D-based loader, its own discretisation) as a passive cell with one
   synapse, and the potential at a set of contacts is computed by LFPy.  The
   revcore import + OnlineLFP recorder must reproduce it.
B. Bookkeeping.  On a cell with active soma/dendrites and a node/internode chain
   the potential accumulated by the per-step callback must equal T @ I computed
   afterwards from the recorded current of every segment, and the currents of
   the cell must sum to zero at every step (no electrode current is injected).

Run from the repository root:  python run/test_lfp_single_cell.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SWC = os.path.join(ROOT, "Section_6", "neuron_morphologies", "pyramidal_neuron", "c10261.CNG.swc")
ELECTRODES = np.array([
    [40.0, 0.0, 0.0], [0.0, 60.0, 10.0], [-80.0, 150.0, 0.0], [30.0, 300.0, -20.0],
    [100.0, -100.0, 30.0], [0.0, -150.0, 0.0], [200.0, 200.0, 100.0], [15.0, 10.0, 25.0],
])
SYN_XYZ = (0.0, 200.0, 0.0)   # on the apical tree of c10261 in the file frame
PAS = dict(g_pas=1.0e-4, e_pas=-65.0)
RA, CM, DT, TSTOP, T_SYN = 150.0, 1.0, 0.025, 40.0, 5.0
SYN = dict(tau1=0.5, tau2=5.0, e=0.0, weight=0.005)


def _shim_lfpy_isinstance():
    """Some NEURON builds expose hoc templates (h.SectionList) as objects rather than
    Python types, and LFPy's ``isinstance(x, neuron.h.SectionList)`` then raises.  Give the
    LFPy modules an isinstance that falls back to the hoc class name.  No effect elsewhere."""
    import builtins
    import neuron
    try:
        builtins.isinstance(None, neuron.h.SectionList)
        return False
    except TypeError:
        pass

    def _isinstance(obj, cls):
        try:
            return builtins.isinstance(obj, cls)
        except TypeError:
            try:
                want = str(cls.hname()).split("[")[0]
                return hasattr(obj, "hname") and str(obj.hname()).split("[")[0] == want
            except Exception:
                return False

    import LFPy
    for name in ("cell", "templatecell", "network", "pointprocess", "run"):
        m = getattr(LFPy, name, None)
        if m is not None:
            m.isinstance = _isinstance
    return True


def lfpy_reference():
    import LFPy

    _shim_lfpy_isinstance()
    cell = LFPy.Cell(morphology=SWC, v_init=PAS["e_pas"], Ra=RA, cm=CM, passive=True,
                     passive_parameters=dict(PAS), nsegs_method="lambda_f", lambda_f=100.0,
                     dt=DT, tstart=0.0, tstop=TSTOP, pt3d=False)
    idx = int(cell.get_closest_idx(x=SYN_XYZ[0], y=SYN_XYZ[1], z=SYN_XYZ[2]))
    syn = LFPy.Synapse(cell, idx=idx, syntype="Exp2Syn", weight=SYN["weight"], record_current=False,
                       tau1=SYN["tau1"], tau2=SYN["tau2"], e=SYN["e"])
    syn.set_spike_times(np.array([T_SYN]))
    el = LFPy.RecExtElectrode(cell, x=ELECTRODES[:, 0], y=ELECTRODES[:, 1], z=ELECTRODES[:, 2],
                              sigma=0.3, method="linesource")
    cell.simulate(probes=[el], rec_imem=True, rec_vmem=True)
    out = dict(
        t=np.array(cell.tvec), lfp_uV=np.array(el.data) * 1e3, vsoma=np.array(cell.vmem[0]),
        nseg=int(cell.totnsegs), area=float(np.sum(cell.area)), length=float(np.sum(cell.length)),
        syn_xyz=(float(cell.x[idx].mean()), float(cell.y[idx].mean()), float(cell.z[idx].mean())),
        soma_xyz=(float(cell.x[0].mean()), float(cell.y[0].mean()), float(cell.z[0].mean())),
        soma_area=float(cell.area[0]),
    )
    cell.__del__()
    return out


def closest_segment(sections, xyz):
    from revcore import swc_import as si
    best = (None, 1e30)
    target = np.asarray(xyz, float)
    for sec in sections:
        geo = si.segment_endpoints(sec)
        if geo is None:
            continue
        mid = 0.5 * (geo[0] + geo[1])
        d = np.linalg.norm(mid - target[None, :], axis=1)
        i = int(np.argmin(d))
        if d[i] < best[1]:
            best = ((sec, (i + 0.5) / sec.nseg, mid[i]), float(d[i]))
    return best[0]


def revcore_passive():
    from neuron import h
    from revcore import swc_import as si
    from revcore.online_lfp import OnlineLFP

    h.load_file("stdrun.hoc")
    cell = si.build_cell(SWC, lambda k, i: f"{k}_{i}_ref", position=None, align=None, axon_mode="full",
                         Ra=RA, cm=CM, set_Ra=True)
    for sec in cell.all_sections:
        sec.cm = CM
        sec.insert("pas")
        sec.g_pas = PAS["g_pas"]
        sec.e_pas = PAS["e_pas"]
    sec, x, mid = closest_segment([s for s in cell.all_sections if s is not cell.soma], SYN_XYZ)
    syn = h.Exp2Syn(sec(x))
    syn.tau1, syn.tau2, syn.e = SYN["tau1"], SYN["tau2"], SYN["e"]
    nc = h.NetCon(None, syn)
    nc.weight[0] = SYN["weight"]
    nc.delay = 0.0
    fih = h.FInitializeHandler(lambda source=nc: source.event(T_SYN))
    h.dt = DT
    h.celsius = 37.0
    n_steps = int(round(TSTOP / DT))
    rec = OnlineLFP(ELECTRODES, sigma=0.3)
    rec.add_cell("ref", cell.all_sections)
    rec.setup(n_steps, DT)
    vs = h.Vector().record(cell.soma(0.5)._ref_v)
    h.finitialize(PAS["e_pas"])
    rec.sample_initial()
    h.continuerun(TSTOP)
    rec.finish()
    t, lfp, _ = rec.result()
    out = dict(t=t, lfp_uV=lfp.copy(), vsoma=np.array(vs), nseg=rec.n_seg,
               area=float(sum(seg.area() for s in cell.all_sections for seg in s)),
               length=float(sum(s.L for s in cell.all_sections)), syn_xyz=tuple(float(v) for v in mid),
               soma_area=float(sum(seg.area() for seg in cell.soma)), diag=dict(rec.diagnostics))
    del fih, nc, syn
    for s in cell.all_sections:
        h.delete_section(sec=s)
    return out


def bookkeeping_active():
    """Active cell with initial segment + chain: callback vs recorded currents, sum of currents."""
    from neuron import h
    from revcore import swc_import as si, axon_chain as ac
    from revcore.online_lfp import OnlineLFP

    cell = si.build_cell(SWC, lambda k, i: f"{k}_{i}_act", position=(3.0, -4.0, -90.0), align="auto",
                         azimuth=0.7, axon_mode="ais_only", ais_length=30.0)
    for sec in cell.all_sections:
        sec.insert("hh")
        sec.gnabar_hh, sec.gkbar_hh, sec.gl_hh, sec.el_hh = 1.2, 0.35, 0.001, -60.0
    cell.ais.gnabar_hh, cell.ais.gkbar_hh = 2.0, 0.3
    chain = ac.build_chain(cell.ais, cell.axon_path, start_arc=cell.axon_path["ais_end_arc"],
                           node_len=1.0, internode_len=44.0, diam=0.31,
                           node_name=lambda i: f"axon_node_{i}_act", internode_name=lambda i: f"axon_internode_{i}_act")
    for sec in chain["nodes"]:
        sec.insert("hh")
        sec.gnabar_hh, sec.gkbar_hh, sec.gl_hh = 0.366, 0.3, 0.001
    for sec in chain["internodes"]:
        sec.insert("pas")
        sec.cm, sec.g_pas, sec.e_pas = 1.0 / 17.0, 3e-4 / 17.0, -65.0
    secs = cell.all_sections + chain["sections"]
    apical = [s for s in cell.by_kind.get("apical", [])]
    syns, ncs = [], []
    for j in range(6):
        s = apical[(7 * j + 3) % len(apical)]
        syn = h.Exp2Syn(s(0.5))
        syn.tau1, syn.tau2, syn.e = 0.5, 5.0, 0.0
        nc = h.NetCon(None, syn)
        nc.weight[0] = 0.8
        syns.append(syn)
        ncs.append(nc)
    times = [5.0, 30.0, 33.0]
    fih = h.FInitializeHandler(lambda: [nc.event(t) for nc in ncs for t in times])
    h.dt = DT
    h.celsius = 37.0
    tstop = 60.0
    n_steps = int(round(tstop / DT))
    el = np.array([[0, 0, -80], [10, 0, -80], [5, 8.66, -80], [5, -8.66, -80]], float)
    from Section_1_layers import layer_fn  # noqa: F401  (installed below)
    rec = OnlineLFP(el, sigma=0.3, layer_fn=layer_fn)
    rec.add_cell("act", secs)
    rec.setup(n_steps, DT)
    ivecs = [h.Vector().record(seg._ref_i_membrane_) for seg in rec._refs]
    vsoma = h.Vector().record(cell.soma(0.5)._ref_v)
    vtip = h.Vector().record(chain["nodes"][-1](0.5)._ref_v)
    tvec = h.Vector().record(h._ref_t)
    cb_times = []
    cv = h.CVode()
    probe = lambda *a: (cb_times.append(float(h.t)), 0)[1]  # noqa: E731
    cv.extra_scatter_gather(0, probe)
    h.finitialize(-70.0)
    h.fcurrent()      # as in the network runs: the currents of t = 0 then have no capacitive part
    rec.sample_initial()
    I0 = rec.currents_now()       # what sample_initial gathered: the unbalanced t = 0 currents
    h.continuerun(tstop)
    cv.extra_scatter_gather_remove(probe)
    rec.finish()
    t, lfp, by_layer = rec.result()
    I = np.array([np.array(v) for v in ivecs])            # (n_seg, n_t) nA
    ref = rec.T @ I                                       # uV
    n = min(ref.shape[1], lfp.shape[1])
    # column 0 (t = 0) is replaced by column 1 in result: compare from column 1 on
    err_cb = float(np.max(np.abs(ref[:, 1:n] - lfp[:, 1:n])) / max(np.max(np.abs(ref[:, 1:])), 1e-30))
    t0_replaced = bool(np.array_equal(lfp[:, 0], lfp[:, 1]))
    t0_artefact_uV = float(np.max(np.abs(rec.T @ I0)))
    t0_net_ratio = float(abs(I0.sum()) / max(np.abs(I0).sum(), 1e-30))
    net = I.sum(axis=0)[1:]
    tot = np.abs(I).sum(axis=0)[1:]
    rel_net = float(np.max(np.abs(net)) / np.max(tot))
    layer_sum_err = float(np.max(np.abs(by_layer.sum(axis=0)[:, :n] - lfp[:, :n])) / max(np.max(np.abs(lfp)), 1e-30))

    def n_spikes(v, thr=-20.0):
        v = np.asarray(v)
        return int(np.sum((v[1:] > thr) & (v[:-1] <= thr)))

    out = dict(
        n_seg=rec.n_seg, n_steps=n_steps, callbacks=len(cb_times),
        first_callback_t=cb_times[0] if cb_times else None, last_callback_t=cb_times[-1] if cb_times else None,
        samples=int(lfp.shape[1]), recorded_samples=int(I.shape[1]),
        max_rel_err_callback_vs_recorded=err_cb, t0_replaced=t0_replaced, t0_artefact_uV=t0_artefact_uV,
        t0_net_current_ratio=t0_net_ratio,
        max_abs_net_current_nA=float(np.max(np.abs(net))), max_sum_abs_current_nA=float(np.max(tot)),
        rel_net_current=rel_net, layer_sum_rel_err=layer_sum_err,
        soma_spikes=n_spikes(vsoma), terminal_node_spikes=n_spikes(vtip, thr=0.0),
        lfp_peak_uV=[float(np.max(np.abs(lfp[i]))) for i in range(lfp.shape[0])],
        chain=dict(n_pairs=chain["n_pairs"], internode_len=chain["internode_len"], length=chain["length"],
                   rel_adjust=chain["rel_adjust"]),
        ais_L=float(cell.ais.L), path_len=float(cell.axon_path["length"]),
        soma_to_terminal=float(cell.ais.L + chain["length"]), diag=dict(rec.diagnostics),
    )
    del fih
    return out


def stale_pointer_check():
    """A Section created after setup leaves the PtrVector stale (gather returns zeros without an error): sample_initial must raise."""
    from neuron import h
    from revcore.online_lfp import OnlineLFP

    h.load_file("stdrun.hoc")
    soma = h.Section(name="stale_soma")
    soma.L = soma.diam = 20.0
    soma.insert("pas")
    soma.e_pas = -65.0
    soma.g_pas = 1e-3
    h.pt3dclear(sec=soma)
    h.pt3dadd(0.0, 0.0, 0.0, 20.0, sec=soma)
    h.pt3dadd(0.0, 0.0, 20.0, 20.0, sec=soma)
    rec = OnlineLFP(np.array([[30.0, 0.0, 10.0]]), sigma=0.3)
    rec.add_cell("stale", [soma])
    h.dt = 0.025
    rec.setup(10, 0.025)
    late = h.Section(name="stale_late")        # created after setup: the pointers of the recorder are now stale
    late.insert("pas")
    h.finitialize(-70.0)
    h.fcurrent()
    diff, scale = rec.pointer_check()
    stale = diff > 1e-9 + 1e-6 * scale     # whether this NEURON version really invalidates the pointers
    raised = False
    try:
        rec.sample_initial()
    except RuntimeError:
        raised = True
    rec.finish()
    h.delete_section(sec=late)
    h.delete_section(sec=soma)
    return stale, raised, diff


def main() -> int:
    # layer function identical to Section_1/s1/l0_axiom/ca1_layers.py
    import types
    sys.path.insert(0, os.path.join(ROOT, "Section_1"))
    from s1.l0_axiom.ca1_layers import determine_ca1_layer_short
    mod = types.ModuleType("Section_1_layers")
    mod.layer_fn = determine_ca1_layer_short
    sys.modules["Section_1_layers"] = mod

    ok = True
    print("A. passive cell: LFPy reference vs revcore import + OnlineLFP")
    ref = lfpy_reference()
    new = revcore_passive()
    n = min(ref["lfp_uV"].shape[1], new["lfp_uV"].shape[1])
    print(f"   LFPy   : {ref['nseg']} segments, length {ref['length']:.1f} um, area {ref['area']:.0f} um2, "
          f"soma area {ref['soma_area']:.0f} um2, synapse at {tuple(round(v, 1) for v in ref['syn_xyz'])}")
    print(f"   revcore: {new['nseg']} segments, length {new['length']:.1f} um, area {new['area']:.0f} um2, "
          f"soma area {new['soma_area']:.0f} um2, synapse at {tuple(round(v, 1) for v in new['syn_xyz'])}")
    dv = float(np.max(np.abs(ref["vsoma"][:n] - new["vsoma"][:n])))
    print(f"   somatic EPSP peak: LFPy {ref['vsoma'].max() - PAS['e_pas']:.4f} mV, revcore "
          f"{new['vsoma'].max() - PAS['e_pas']:.4f} mV (max |difference| over time {dv:.4f} mV)")
    rows = []
    for i in range(ELECTRODES.shape[0]):
        a, b = ref["lfp_uV"][i, :n], new["lfp_uV"][i, :n]
        rel = float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(a ** 2)), 1e-30))
        cc = float(np.corrcoef(a, b)[0, 1])
        pk = float(np.max(np.abs(b)) / max(np.max(np.abs(a)), 1e-30))
        rows.append(dict(electrode=ELECTRODES[i].tolist(), rel_rms=rel, corr=cc, peak_ratio=pk,
                         peak_ref_uV=float(np.max(np.abs(a)))))
        print(f"   contact {ELECTRODES[i].tolist()}: peak {np.max(np.abs(a)):.4g} uV (LFPy), ratio {pk:.4f}, "
              f"relative RMS difference {rel:.4f}, correlation {cc:.6f}")
    worst = max(r["rel_rms"] for r in rows)
    pass_a = worst <= 0.05
    ok &= pass_a
    print(f"   worst relative RMS difference {worst:.4f}  -> {'PASS' if pass_a else 'FAIL'} (criterion 0.05)")

    print("\nB. active cell with initial segment + chain: bookkeeping")
    b = bookkeeping_active()
    print(f"   segments {b['n_seg']}; steps {b['n_steps']}; callbacks {b['callbacks']} "
          f"(first at t={b['first_callback_t']}, last at t={b['last_callback_t']}); samples {b['samples']}")
    print(f"   callback vs T@I from recorded currents (columns 1 on): max relative error {b['max_rel_err_callback_vs_recorded']:.3e}")
    print(f"   t = 0 column: |sum i| / sum |i| = {b['t0_net_current_ratio']:.3f} (no capacitive current before the first step), "
          f"artefact up to {b['t0_artefact_uV']:.1f} uV, replaced by column 1 in result(): {b['t0_replaced']}")
    print(f"   pointer checks: t0 {b['diag'].get('pointer_check_t0_max_abs_diff_nA')}, end "
          f"{b['diag'].get('pointer_check_end_max_abs_diff_nA')} nA; dt consistent {b['diag'].get('dt_consistent')}")
    print(f"   sum of currents over the cell: max |net| {b['max_abs_net_current_nA']:.3e} nA against max sum|i| "
          f"{b['max_sum_abs_current_nA']:.3e} nA (ratio {b['rel_net_current']:.3e})")
    print(f"   layers add up to the total: max relative error {b['layer_sum_rel_err']:.3e}")
    print(f"   spikes: soma {b['soma_spikes']}, terminal node {b['terminal_node_spikes']}; "
          f"peak potential at the four contacts {['%.1f' % v for v in b['lfp_peak_uV']]} uV")
    print(f"   chain: {b['chain']['n_pairs']} internodes of {b['chain']['internode_len']:.2f} um "
          f"(adjusted {b['chain']['rel_adjust']:+.2%}), initial segment {b['ais_L']:.1f} um, "
          f"soma surface -> terminal node {b['soma_to_terminal']:.1f} um, reconstruction {b['path_len']:.1f} um")
    pass_b = (b["callbacks"] == b["n_steps"] and b["max_rel_err_callback_vs_recorded"] < 1e-9
              and b["rel_net_current"] < 1e-6 and b["layer_sum_rel_err"] < 1e-9
              and abs(b["soma_to_terminal"] - b["path_len"]) < 1e-3 * b["path_len"]
              and b["t0_replaced"] and b["diag"].get("pointer_check_t0_max_abs_diff_nA", 1.0) < 1e-9
              and b["diag"].get("pointer_check_end_max_abs_diff_nA", 1.0) < 1e-9 and b["diag"].get("dt_consistent") is True)
    ok &= pass_b
    print(f"   -> {'PASS' if pass_b else 'FAIL'}")

    print("\nC. stale current pointers are detected")
    stale, raised, diff = stale_pointer_check()
    if stale:
        print(f"   Section created after setup(): pointers stale (difference {diff:.3e} nA); sample_initial() raised RuntimeError: "
              f"{raised} -> {'PASS' if raised else 'FAIL'}")
        ok &= raised
    else:
        print(f"   Section created after setup(): this NEURON version ({__import__('neuron').__version__}) leaves the pointers valid "
              f"(difference {diff:.3e} nA); nothing to detect -> SKIP (the audit saw zeros with NEURON 9.0.0)")

    out = os.path.join(ROOT, "run", "out")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "test_lfp_single_cell.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(A=dict(rows=rows, ref_nseg=ref["nseg"], new_nseg=new["nseg"], worst_rel_rms=worst), B=b),
                  fh, indent=1, default=float)
    print("\nTEST LFP SINGLE CELL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
