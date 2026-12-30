# -*- coding: utf-8 -*-
"""Run ONE Section_4 connection (pre -> post, one repeat, the whole 2,500-ms demyelination /
remyelination course) through the monolith's own ``simulate_connection`` and write a compact JSON
with what the run did and what came out.

    python run/run_s4_connection.py --conn P-P --repeat 0 --noise 0 --tag pp_r0

Default is the section's light mode (S4_LIGHTWEIGHT_SWEEP=1: no membrane currents, no figures);
``--full`` runs with currents, heat map and figures.  Works with the code as copied (an earlier
deployment given with ``--repo``, or NIMG_REV_FIXED_IMPORT=0) and with the corrected paths, so the
two can be compared on the same connection.  The summary is built from the returned result only
(the section deletes the cells before it returns), with the same code for every tree.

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


def _plain(o, depth=0):
    """Numbers, strings, lists and dicts only (anything else is dropped or turned into text)."""
    import numpy as np
    if depth > 8:
        return None
    if o is None or isinstance(o, (str, bool)):
        return o
    if isinstance(o, (int, float, np.integer, np.floating, np.bool_)):
        return _f(o)
    if isinstance(o, dict):
        return {str(k): _plain(v, depth + 1) for k, v in o.items()}
    if isinstance(o, np.ndarray):
        return _plain(o.tolist(), depth + 1) if o.size <= 64 else f"<array {list(o.shape)}>"
    if isinstance(o, (list, tuple)):
        return [_plain(v, depth + 1) for v in o] if len(o) <= 64 else f"<list of {len(o)}>"
    return str(o)


def _peak_rss_mb():
    try:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        pass
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss)) / (1024.0 * 1024.0)
    except Exception:
        return None


def _upward(t, v, level):
    import numpy as np
    v = np.asarray(v, float)
    i = np.nonzero((v[:-1] <= level) & (v[1:] > level))[0]
    return [round(float(t[j + 1]), 3) for j in i]


def summarize(res, np):
    from revcore.protocol import SOMA_MV
    t = np.asarray(res["t"], float)
    v_pre = np.asarray(res["v_pre"], float)
    v_post = np.asarray(res["v_post"], float)
    doc = dict(n_samples=int(t.size), t_end_ms=_f(t[-1]) if t.size else None,
               dt_min_max=[_f(np.min(np.diff(t))), _f(np.max(np.diff(t)))] if t.size > 1 else None)
    stim_info = list(res.get("stim_info") or [])
    doc["stimuli"] = [dict(time=_f(s.get("time")), type=s.get("type"), phase=s.get("phase")) for s in stim_info]
    doc["soma_threshold_mV"] = SOMA_MV
    doc["pre_soma_spike_times_ms"] = _upward(t, v_pre, SOMA_MV)
    doc["post_trace_upward_ms"] = _upward(t, v_post, SOMA_MV)
    doc["pre_soma_peak_mV"] = _f(np.max(v_pre))
    doc["post_trace_peak_mV"] = _f(np.max(v_post))
    doc["post_trace_min_mV"] = _f(np.min(v_post))

    vs = [np.asarray(v, float) for v in (res.get("axon_vs_array") or [])]
    doc["axon_point_types"] = [str(x) for x in (res.get("axon_point_types") or [])]
    doc["axon_locations"] = _plain(res.get("axon_locations"))

    phases = {}
    for name in (res.get("phase_names") or []):
        single = [float(s["time"]) for s in stim_info if s.get("phase") == name and s.get("type") == "single"]
        first = [float(s["time"]) for s in stim_info if s.get("phase") == name and s.get("type") == "paired_1st"]
        if not single:
            continue
        t0 = single[0]
        t1 = first[0] if first else t0 + 150.0
        win = (t >= t0) & (t < t1)
        base = (t >= t0 - 5.0) & (t <= t0 - 1.0)
        d = dict(single_stim_ms=t0, window_end_ms=t1)
        if np.any(win) and np.any(base):
            b = float(np.mean(v_post[base]))
            dev = v_post[win] - b
            d.update(post_baseline_mV=b, post_extreme_deviation_mV=float(dev[np.argmax(np.abs(dev))]),
                     pre_soma_peak_mV=float(np.max(v_pre[win])),
                     axon_point_peaks_mV=[_f(np.max(v[win])) for v in vs if v.size == t.size])
        phases[str(name)] = d
    for r in (res.get("psp_results") or []):
        m = r.get("psp_metrics") or {}
        d = phases.setdefault(str(r.get("stim_phase")), {})
        if r.get("stim_type") == "single":
            d.update(layers=_f(r.get("num_layers")), myelin_index=_f(r.get("myelin_index")),
                     psp_amplitude_mV=_f(m.get("amplitude")), psp_baseline_mV=_f(m.get("baseline")),
                     psp_peak_value_mV=_f(m.get("peak_value")), psp_time_to_peak_ms=_f(m.get("time_to_peak")),
                     psp_rise_time_ms=_f(m.get("rise_time")), psp_decay_time_ms=_f(m.get("decay_time")),
                     psp_half_width_ms=_f(m.get("half_width")),
                     terminal_ap_peak_mV=_f(m.get("terminal_ap_peak")),
                     netcon_release_threshold_mV=_f(m.get("netcon_release_threshold")),
                     synaptic_transmission_success=_plain(m.get("synaptic_transmission_success")))
        elif r.get("stim_type") == "paired_complete":
            d.update(paired_stim_ms=_f(r.get("stim_time")), paired_layers=_f(r.get("num_layers")),
                     paired_max_amplitude_mV=_f(m.get("max_amplitude")), paired_summation_mV=_f(m.get("summation")),
                     paired_total_auc_mV_ms=_f(m.get("total_auc")))
    doc["phases"] = phases
    ap = res.get("ap_propagation") or {}
    doc["ap_propagation"] = {k: _plain(v) for k, v in ap.items()
                             if isinstance(v, (int, float, str, bool, type(None), dict, np.floating, np.integer))}
    for k in ("rev_conduction", "rev_lfp", "rev_seeds", "rev_cells", "rev_synapse", "rev_post", "rev_run",
              "rev_variation"):
        if k in res:
            doc[k] = _plain(res[k])
    pim, qim = res.get("pre_imem"), res.get("post_imem")
    doc["pre_imem_shape"] = None if pim is None else list(np.shape(pim))
    doc["post_imem_shape"] = None if qim is None else list(np.shape(qim))
    return doc, t, v_pre, v_post, vs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conn", default="P-P", choices=sorted(CONN))
    ap.add_argument("--repeat", type=int, default=0, help="0-based repeat index (Section_1 run = repeat + 1)")
    ap.add_argument("--noise", type=int, default=1)
    ap.add_argument("--full", action="store_true", help="currents, heat map and figures (default: light mode)")
    ap.add_argument("--dt", type=float, default=None,
                    help="integration step in ms (config.dt; default 0.025, the fixed step of Section 4)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-root", default=os.path.join(HERE, "out", "s4"))
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--repo", default=None,
                    help="code tree whose Section_4 is run (default: the tree this file is in); used to run "
                         "the copied code of an earlier deployment with this harness")
    args = ap.parse_args()
    repo = os.path.abspath(os.path.expanduser(args.repo)) if args.repo else REPO

    os.environ["S4_LIGHTWEIGHT_SWEEP"] = "0" if args.full else "1"
    for kv in args.env:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    os.environ.setdefault("MPLBACKEND", "Agg")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(k, "1")

    tag = args.tag or f"{args.conn}_r{args.repeat}"
    out_dir = os.path.join(os.path.abspath(args.out_root), tag)
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "connection_summary.json")
    if os.path.exists(out_json):
        print(f"already done: {out_json}")
        return 0

    os.chdir(repo)
    for p in (os.path.join(repo, "Section_4"), repo):
        if p not in sys.path:
            sys.path.insert(0, p)
    import logging
    logging.basicConfig(filename=os.path.join(out_dir, "run.log"), level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s", encoding="utf-8")
    t0 = time.time()
    from s4.l2_pipeline import monolith_body as mb
    import numpy as np

    # the section appends debugging lines to Section_4/debug.log inside the code tree; keep them with the run
    mb.DEBUG_LOG_PATH = os.path.join(out_dir, "debug.log")
    mb.ENABLE_BIOLOGICAL_NOISE = bool(args.noise)
    mb.SIMULATION_STATE = "csds"
    pre_type, post_type = CONN[args.conn]
    config = mb.SimConfig(save_dir=out_dir)
    config.save_dir = out_dir
    if args.dt:
        config.dt = float(args.dt)
    mb._ECS_REPEAT_INDEX = int(args.repeat)
    manager = mb.MyelinDynamics(state="csds")
    t1 = time.time()
    res = mb.simulate_connection(pre_type, post_type, config, manager, time_series_simulation=True,
                                 repeat_index=int(args.repeat))
    t2 = time.time()

    doc = dict(conn=args.conn, pre_type=pre_type, post_type=post_type, repeat_index=int(args.repeat),
               noise=int(args.noise), light=not args.full, config_dt_ms=_f(getattr(config, "dt", None)),
               wall_import_s=round(t1 - t0, 2), wall_simulate_s=round(t2 - t1, 2),
               environment={k: v for k, v in sorted(os.environ.items()) if k.startswith(("NIMG_REV_", "S4_"))},
               code_tree=repo, peak_rss_mb=_peak_rss_mb())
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
        summary, t, v_pre, v_post, vs = summarize(res, np)
        doc.update(summary)
        extra = {f"axon_{i}": v for i, v in enumerate(vs)}
        if res.get("v_post_other_rev") is not None:
            # v_post is the trace the PSP metrics use; this is the other place (soma or synapse site)
            extra["v_post_" + str(res.get("v_post_other_rev_place") or "other")] = np.asarray(res["v_post_other_rev"])
        np.savez_compressed(os.path.join(out_dir, "traces.npz"), t=t, v_pre=v_pre, v_post=v_post, **extra)
    files = [(f, os.path.getsize(os.path.join(d, f))) for d, _, fs in os.walk(out_dir) for f in fs]
    doc["out_dir_files"] = len(files)
    doc["out_dir_size_mb"] = round(sum(s for _, s in files) / 1e6, 1)
    doc["out_dir_largest"] = [[f, round(s / 1e6, 1)] for f, s in sorted(files, key=lambda x: -x[1])[:6]]
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False, default=str)
    os.replace(tmp, out_json)
    brief = {k: doc.get(k) for k in ("conn", "status", "wall_simulate_s", "peak_rss_mb", "n_samples")}
    brief["psp_mV"] = {k: (v or {}).get("psp_amplitude_mV") for k, v in (doc.get("phases") or {}).items()}
    print(json.dumps(brief, ensure_ascii=False))
    return 0 if res is not None else 1


if __name__ == "__main__":
    sys.exit(main())
