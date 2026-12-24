# -*- coding: utf-8 -*-
"""Run ONE Section_3 connection (pre -> post, one wrap count, one repeat) through the monolith's
own ``simulate_connection`` and write a compact JSON with what the run did and what came out.

    python run/run_s3_connection.py --conn P-P --layers 16 --repeat 0 --tag pp16

No figures are made.  Works with the code as copied (NIMG_REV_FIXED_IMPORT=0) and with the
corrected paths, so the two can be compared on the same connection.

--noise 0      parameter variation off (ENABLE_BIOLOGICAL_NOISE = False)
--noise 1      parameter variation on, as in production
--env K=V      extra environment (switches), repeatable; applied before the monolith is imported
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

CONN = {"P-P": ("pyramidal", "pyramidal"), "P-I": ("pyramidal", "interneuron"),
        "I-P": ("interneuron", "pyramidal"), "I-I": ("interneuron", "interneuron")}


def _f(x):
    try:
        import numpy as np
        if x is None:
            return None
        if isinstance(x, (bool, np.bool_)):
            return bool(x)
        if isinstance(x, (int, np.integer)):
            return int(x)
        v = float(x)
        return v if v == v else None
    except Exception:
        return None


def describe_cell(mb, cell):
    """Lengths, segment counts and mechanisms of the cell as it stands in NEURON."""
    from neuron import h
    soma = cell.soma
    dend = list(getattr(cell, "dend", []) or [])
    axon = list(getattr(cell, "axon", []) or [])
    alls = list(getattr(cell, "all_sections", []) or [])
    d = dict(
        morph=os.path.basename(str(getattr(cell, "morph_file", ""))),
        n_all_sections=len(alls), n_dend_sections=len(dend), n_axon_list_sections=len(axon),
        soma_L=_f(soma.L), soma_diam=_f(soma(0.5).diam), soma_Ra=_f(soma.Ra), soma_nseg=int(soma.nseg),
        dend_length_um=_f(sum(s.L for s in dend)), dend_nseg=int(sum(s.nseg for s in dend)),
        axon_list_length_um=_f(sum(s.L for s in axon)), axon_list_nseg=int(sum(s.nseg for s in axon)),
    )
    # sections that still hang on the cell but are in neither list (e.g. the SWC axon of the code as copied)
    other = [s for s in alls if s is not soma and s not in dend and s not in axon]
    d["other_sections"] = len(other)
    d["other_length_um"] = _f(sum(s.L for s in other))
    d["other_named_axon"] = int(sum(1 for s in other if "axon" in s.name()))
    nodes = [s for s in axon if "_node_" in s.name()]
    inter = [s for s in axon if "_internode_" in s.name()]
    d["n_nodes"] = len(nodes)
    d["n_internodes"] = len(inter)
    if nodes:
        n0 = nodes[0]
        m = mb._hh_seg(n0(0.5))
        d.update(node_L=_f(n0.L), node_diam=_f(n0.diam), node_Ra=_f(n0.Ra),
                 node_gnabar=_f(m.gnabar), node_gkbar=_f(m.gkbar), node_gl=_f(m.gl))
        d["first_node_parent"] = str(h.SectionRef(sec=n0).parent.name()) if h.SectionRef(sec=n0).has_parent() else None
    if inter:
        i0 = inter[0]
        d.update(internode_L_first=_f(i0.L), internode_L_last=_f(inter[-1].L), internode_nseg=int(i0.nseg),
                 internode_cm=_f(i0(0.5).cm), internode_g_pas=_f(i0(0.5).g_pas), internode_e_pas=_f(i0(0.5).e_pas))
    if axon:
        d["last_axon_section"] = axon[-1].name()
    d["soma_gnabar"] = _f(mb._hh_seg(soma(0.5)).gnabar)
    d["soma_el"] = _f(mb._hh_seg(soma(0.5)).el)
    if dend:
        d["dend0_gnabar"] = _f(mb._hh_seg(dend[0](0.5)).gnabar)
        d["dend0_el"] = _f(mb._hh_seg(dend[0](0.5)).el)
    rev = getattr(cell, "rev", None)
    if isinstance(rev, dict):
        d["rev"] = {k: v for k, v in rev.items() if isinstance(v, (int, float, str, bool, type(None), list, dict))}
    return d


def probe_synapse_site(mb, res):
    """Where the synapse sits on the postsynaptic cell and how stiff that place is.

    Input and transfer resistances are taken with NEURON's Impedance class at 0 Hz, with the
    voltage-dependent conductances linearised about the state at the end of the run (rest).
    """
    from neuron import h
    cell = res["post_cell"]
    soma = cell.soma
    dends = [s for s in mb._cell_dendrite_sections(cell) if s is not soma]
    out = {}
    syn = res.get("synapse")
    try:
        seg = syn.get_segment()
        sec, x = seg.sec, float(seg.x)
    except Exception as exc:  # pragma: no cover
        return {"error": repr(exc)}
    h.distance(0, soma(0.5))

    def info(s, xx=0.5):
        z = mb.get_section_z_at_rel_position(s, xx)
        return dict(name=s.name(), x=_f(xx), L=_f(s.L), diam=_f(s(xx).diam), nseg=int(s.nseg),
                    path_to_soma_um=_f(h.distance(s(xx))), z=_f(z),
                    layer=mb.determine_ca1_layer(z) if z is not None else None,
                    n_children=int(len(s.children())),
                    gnabar=_f(mb._hh_seg(s(xx)).gnabar))

    out["site"] = info(sec, x)
    out["site_mode"] = getattr(cell, "_rev_syn_site_mode", None)
    try:
        tree = list(soma.wholetree())
        out["site_connected_to_soma"] = bool(any(s == sec for s in tree))
        out["sections_connected_to_soma"] = len(tree)
        out["sections_of_cell"] = len(list(cell.all_sections))
        out["root_sections_of_cell"] = int(sum(1 for s in cell.all_sections if not h.SectionRef(sec=s).has_parent()))
    except Exception as exc:  # pragma: no cover
        out["topology_error"] = repr(exc)
    try:
        rule_sec = mb._ca1_ca1_so_dendrite(cell) if res.get("post_type_name") == "pyramidal" else (cell.dend[0] if cell.dend else None)
        out["site_of_rule_as_written"] = None if rule_sec is None else info(rule_sec, 0.5)
    except Exception as exc:  # pragma: no cover
        out["site_of_rule_as_written"] = {"error": repr(exc)}
    layers = {}
    for s in dends:
        z = mb.get_section_z_at_rel_position(s, 0.5)
        lay = mb.determine_ca1_layer(z) if z is not None else "none"
        layers[lay] = layers.get(lay, 0) + 1
    out["dendritic_sections_by_layer"] = layers
    so = sorted([s for s in dends if mb.get_section_z_at_rel_position(s, 0.5) is not None
                 and mb.determine_ca1_layer(mb.get_section_z_at_rel_position(s, 0.5)) == "SO"], key=lambda s: s.name())
    out["first_SO_sections_by_name"] = [info(s) for s in so[:5]]
    try:
        imp = h.Impedance()
        imp.loc(x, sec=sec)
        imp.compute(0, 1)
        out["Rin_site_MOhm"] = _f(imp.input(x, sec=sec))
        out["Rtransfer_site_to_soma_MOhm"] = _f(imp.transfer(0.5, sec=soma))
        imp2 = h.Impedance()
        imp2.loc(0.5, sec=soma)
        imp2.compute(0, 1)
        out["Rin_soma_MOhm"] = _f(imp2.input(0.5, sec=soma))
        out["v_site_end_mV"] = _f(sec(x).v)
        out["v_soma_end_mV"] = _f(soma(0.5).v)
    except Exception as exc:
        out["impedance_error"] = repr(exc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn", default="P-P", choices=sorted(CONN))
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--repeat", type=int, default=0, help="0-based repeat index (Section_1 run = repeat + 1)")
    ap.add_argument("--noise", type=int, default=1)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-root", default=os.path.join(HERE, "out", "s3"))
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--ms", type=float, default=None, help="tstop override (default: SIM_TIME_MS = 500)")
    ap.add_argument("--dt", type=float, default=None,
                    help="integration step in ms (config.dt, default 0.025); the step of a fixed-step run "
                         "(NIMG_REV_PAIR_FIXED_STEP=1), and the sampling step bound of a CVode run")
    ap.add_argument("--repo", default=None,
                    help="code tree whose Section_3 is run (default: the tree this file is in); used to run "
                         "the copied code of an earlier deployment with this harness")
    args = ap.parse_args()
    repo = os.path.abspath(os.path.expanduser(args.repo)) if args.repo else REPO

    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.environ.setdefault("MPLBACKEND", "Agg")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "1")

    tag = args.tag or f"{args.conn}_L{args.layers:02d}_r{args.repeat}"
    out_dir = os.path.join(args.out_root, tag)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "connection_summary.json")
    if os.path.exists(out_json):
        print(f"already done: {out_json}")
        return 0

    os.chdir(repo)
    for p in (os.path.join(repo, "Section_3"), repo):
        if p not in sys.path:
            sys.path.insert(0, p)
    import logging
    logging.basicConfig(filename=os.path.join(out_dir, "run.log"), level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s", encoding="utf-8")
    t0 = time.time()
    from s3.l2_pipeline import monolith_body as mb
    import numpy as np

    mb.ENABLE_BIOLOGICAL_NOISE = bool(args.noise)
    pre_type, post_type = CONN[args.conn]
    config = mb.SimConfig(model_type="detailed", save_dir=out_dir)
    config.save_dir = out_dir
    if args.ms:
        config.sim_time = float(args.ms)
    if args.dt:
        config.dt = float(args.dt)
    mb._ECS_REPEAT_INDEX = int(args.repeat)
    config.update_myelination(args.layers, pre_type=pre_type, post_type=post_type)
    mp = mb.MyelinParameters(layers=args.layers, thickness=None, integrity=1.0, myelin_index_override=None)
    t1 = time.time()
    res = mb.simulate_connection(pre_type, post_type, config, mp, int(args.repeat))
    t2 = time.time()

    doc = dict(conn=args.conn, pre_type=pre_type, post_type=post_type, layers=int(args.layers),
               repeat_index=int(args.repeat), noise=int(args.noise), tstop_ms=_f(config.sim_time),
               config_dt_ms=_f(getattr(config, "dt", None)),
               wall_import_s=round(t1 - t0, 2), wall_simulate_s=round(t2 - t1, 2),
               environment={k: v for k, v in sorted(os.environ.items()) if k.startswith(("NIMG_REV_", "S3_"))},
               code_tree=repo)
    try:
        with open(os.path.join(repo, "DEPLOYED_COMMIT.txt"), encoding="utf-8") as fh:
            doc["deployed_commit"] = fh.read().strip()
    except OSError:
        pass
    try:
        from revcore import flags as _fl
        doc["switches"] = _fl.snapshot()
    except Exception:
        pass
    if res is None:
        doc["status"] = "simulate_connection returned None"
    else:
        doc["status"] = "ok"
        t = np.asarray(res["t"], float)
        doc["n_samples"] = int(t.size)
        doc["dt_min_max"] = [_f(np.min(np.diff(t))), _f(np.max(np.diff(t)))] if t.size > 1 else None
        doc["pre_cell"] = describe_cell(mb, res["pre_cell"])
        doc["post_cell"] = describe_cell(mb, res["post_cell"])
        doc["pre_soma_ap_times_ms"] = [round(float(a["time"]), 3) for a in (res.get("soma_aps") or [])]
        doc["post_ap_count"] = int(res.get("ap_count") or 0)
        doc["netcon_source_mode"] = res.get("netcon_source_mode")
        prop = res.get("axon_ap_propagation") or {}
        for k in ("terminal_ap_peak", "synaptic_transmission_success", "netcon_release_threshold",
                  "propagation_success", "safety_factor", "method", "axon_length"):
            v = prop.get(k)
            doc[k] = v if isinstance(v, (str, bool, type(None))) else _f(v)
        doc["conduction_velocity_m_s"] = _f(res.get("conduction_velocity"))
        doc["conduction_velocity_method"] = res.get("conduction_velocity_method")
        doc["axon_point_types"] = list(res.get("axon_point_types") or [])
        vs = res.get("axon_vs_array") or []
        first_stim = float(mb.STIM_FIRST_MS)
        pair0 = float(mb.STIM_PAIR_MS[0])
        win = (t >= first_stim) & (t < pair0)
        doc["axon_point_peaks_first_stim_mV"] = [_f(np.max(np.asarray(v)[win])) for v in vs if len(v) == t.size]
        doc["pre_soma_peak_first_stim_mV"] = _f(np.max(np.asarray(res["v_pre"])[win]))
        psp = res.get("first_psp_metrics") or {}
        doc["psp"] = {k: _f(psp.get(k)) for k in ("amplitude", "baseline", "peak", "rise_time", "decay_tau",
                                                 "half_width", "latency", "trigger_start")}
        vpost = np.asarray(res["v_post"], float)
        base = (t >= first_stim - 10.0) & (t < first_stim)
        doc["post_syn_site_baseline_mV"] = _f(np.mean(vpost[base]))
        doc["post_syn_site_extreme_dev_first_stim_mV"] = _f(
            vpost[win][np.argmax(np.abs(vpost[win] - np.mean(vpost[base])))] - np.mean(vpost[base]))
        doc["myelin_cm_actual"] = _f(res.get("myelin_cm_actual"))
        doc["myelin_g_pas_actual"] = _f(res.get("myelin_g_pas_actual"))
        vp = res.get("varied_params") or {}
        doc["variation"] = {k: _f(vp.get(k)) for k in ("node_spacing_var", "membrane_cap_var", "axon_diam_var",
                                                      "tau1_variation_factor", "tau2_variation_factor")}
        pim, qim = res.get("pre_imem"), res.get("post_imem")
        doc["pre_imem_shape"] = None if pim is None else list(np.shape(pim))
        doc["post_imem_shape"] = None if qim is None else list(np.shape(qim))
        for k in ("rev_conduction", "rev_lfp", "rev_seeds", "rev_cells", "rev_synapse", "rev_post"):
            if k in res:
                doc[k] = res[k]
        doc["conduction_velocity_legacy_m_s"] = _f(res.get("conduction_velocity_legacy"))
        doc["conduction_velocity_legacy_method"] = res.get("conduction_velocity_legacy_method")
        doc["syn_section"] = (res.get("rev_synapse") or {}).get("section")
        res["post_type_name"] = post_type
        try:
            doc["post_probe"] = probe_synapse_site(mb, res)
        except Exception as exc:
            doc["post_probe"] = {"error": repr(exc)}
        doc["peak_rss_mb"] = None
        try:
            from revcore import manifest as _mf
            doc["peak_rss_mb"] = _mf.peak_rss_mb()
        except Exception:
            pass
        extra = {f"axon_{i}": np.asarray(v, float) for i, v in enumerate(vs)}
        if res.get("v_post_other_rev") is not None:
            # v_post is the trace the PSP metrics use; this is the other place (soma or synapse site)
            extra["v_post_" + str(res.get("v_post_other_rev_place") or "other")] = np.asarray(res["v_post_other_rev"], float)
        np.savez_compressed(os.path.join(out_dir, "traces.npz"), t=t, v_pre=np.asarray(res["v_pre"], float),
                            v_post=vpost, **extra)
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, out_json)
    print(json.dumps({k: doc.get(k) for k in ("conn", "layers", "status", "wall_simulate_s", "netcon_source_mode",
                                              "terminal_ap_peak", "synaptic_transmission_success",
                                              "conduction_velocity_m_s", "conduction_velocity_method")},
                     ensure_ascii=False))
    return 0 if res is not None else 1


if __name__ == "__main__":
    sys.exit(main())
