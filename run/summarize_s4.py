# -*- coding: utf-8 -*-
"""Summary of Section_4 runs per (batch, connection, phase of the myelin course).

    python run/summarize_s4.py ROOT [ROOT ...] [--json OUT] [--batch NAME ...]

Reads both kinds of products:
  <ROOT>/<batch>_<conn>_r<r>/connection_summary.json        (run/run_s4_connection.py)
  <ROOT>/<batch>/<pre>_to_<post>/repeat_<n>/rev_manifest.json   (production path, run/run_s4_main.py)

For every phase: wrap count at the single stimulus, in how many repeats the release threshold was
reached at the release site, in how many the spike reached the last node of the chain, conduction
velocity, PSP amplitude of the single stimulus (trace used for the metrics), deflection at the soma
and at the synapse site, amplitude of the paired response.  Mean +- sd over the repeats present.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ORDER = {"P-P": 0, "P-I": 1, "I-P": 2, "I-I": 3}
SHORT = {("pyramidal", "pyramidal"): "P-P", ("pyramidal", "interneuron"): "P-I",
         ("interneuron", "pyramidal"): "I-P", ("interneuron", "interneuron"): "I-I"}
PHASES = ["initial", "degradation", "minimum", "recovery", "final"]


def ms(vals, nd=2, w=7):
    v = [float(x) for x in vals if isinstance(x, (int, float)) and x == x]
    if not v:
        return " " * (w - 1) + "-" + " " * (nd + 5)
    if len(v) == 1:
        return f"{v[0]:{w}.{nd}f}" + " " * (nd + 5)
    return f"{np.mean(v):{w}.{nd}f}+-{np.std(v, ddof=1):{nd + 3}.{nd}f}"


def load(root, only):
    runs = []
    for p in glob.glob(os.path.join(root, "*", "connection_summary.json")):
        tag = os.path.basename(os.path.dirname(p))
        parts = tag.rsplit("_", 2)            # <batch>_<conn>_r<r>
        batch = parts[0] if len(parts) == 3 else tag
        if only and batch not in only:
            continue
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("status") != "ok":
            print(f"   not ok: {p}: {d.get('status')}")
            continue
        runs.append(dict(batch=batch, conn=d.get("conn"), repeat=d.get("repeat_index"), noise=d.get("noise"),
                         env=d.get("environment"), phases=d.get("phases") or {},
                         cond=d.get("rev_conduction") or {}, post=d.get("rev_post") or {},
                         cells=d.get("rev_cells") or {}, wall=d.get("wall_simulate_s"), rss=d.get("peak_rss_mb"),
                         n_pre_spikes=len(d.get("pre_soma_spike_times_ms") or []),
                         n_post_up=len(d.get("post_trace_upward_0mV_ms") or []), source="harness"))
    for p in glob.glob(os.path.join(root, "*", "*_to_*", "repeat_*", "rev_manifest.json")):
        batch = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(p))))
        if only and batch not in only:
            continue
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        pre, post = str(d.get("connection_type", "_to_")).split("_to_")
        runs.append(dict(batch=batch, conn=SHORT.get((pre, post), d.get("connection_type")),
                         repeat=(d.get("repeat") or 0) - 1, noise=int(bool(d.get("biological_noise"))),
                         env=d.get("environment"), phases=d.get("phases") or {},
                         cond=d.get("conduction") or {}, post=d.get("post") or {}, cells=d.get("cells") or {},
                         wall=None, rss=d.get("peak_rss_mb"), n_pre_spikes=(d.get("conduction") or {}).get("n_spikes_soma"),
                         n_post_up=((d.get("post") or {}).get("soma") or {}).get("n_upward_crossings_0mV"),
                         source="manifest"))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--batch", action="append", default=[])
    args = ap.parse_args()
    runs = []
    for root in args.roots:
        runs.extend(load(root, args.batch))
    groups = {}
    for r in runs:
        groups.setdefault((r["batch"], r["conn"]), []).append(r)
    out = []
    last_batch = None
    for key in sorted(groups, key=lambda k: (k[0], ORDER.get(k[1], 9))):
        batch, conn = key
        docs = sorted(groups[key], key=lambda d: d.get("repeat") or 0)
        n = len(docs)
        if batch != last_batch:
            print(f"\n== batch {batch}: noise {docs[0].get('noise')}, source {docs[0].get('source')}, "
                  f"environment {docs[0].get('env')}")
            last_batch = batch
        pre = [(d["cells"].get("pre") or {}) for d in docs]
        print(f"-- {conn}: {n} repeat(s) {[d.get('repeat') for d in docs]}; presynaptic chain: "
              f"nodes {ms([p.get('chain_n_nodes') for p in pre], 0, 4).strip()}, internode "
              f"{ms([p.get('chain_internode_um') for p in pre], 1, 5).strip()} um, length "
              f"{ms([p.get('chain_length_um') for p in pre], 0, 5).strip()} um, calibre "
              f"{ms([p.get('chain_diam_um') for p in pre], 3, 5).strip()} um; pre soma spikes "
              f"{[d.get('n_pre_spikes') for d in docs]}; post trace crossings of 0 mV {[d.get('n_post_up') for d in docs]}; "
              f"wall s {ms([d.get('wall') for d in docs], 0, 5).strip()}; peak RSS MB {ms([d.get('rss') for d in docs], 0, 5).strip()}")
        print("   phase        wraps | release reach |  velocity m/s (n)     | PSP amplitude mV (all repeats; failed release = 0) | soma deflection    site deflection    |"
              " paired max mV      | last-node peak mV")
        rows = []
        for ph in PHASES:
            P = [(d["phases"].get(ph) or {}) for d in docs]
            C = [((d["cond"].get("phases") or {}).get(ph) or {}) for d in docs]
            S = [(((d["post"].get("soma") or {}).get("phases") or {}).get(ph) or {}) for d in docs]
            Y = [(((d["post"].get("synapse_site") or {}).get("phases") or {}).get(ph) or {}) for d in docs]
            if not any(P) and not any(C):
                continue
            wraps = sorted(set(x for x in ([p.get("layers") for p in P] + [c.get("layers_at_stim") for c in C])
                               if isinstance(x, (int, float))))
            rel = [p.get("synaptic_transmission_success") for p in P]
            rel_n = sum(1 for x in rel if x is True)
            rel_known = sum(1 for x in rel if x is not None)
            reach = [c.get("reaches_last_node") for c in C]
            reach_known = sum(1 for x in reach if x is not None)
            cv = [c.get("velocity_m_s") for c in C]
            cv_n = sum(1 for x in cv if isinstance(x, (int, float)))
            psp = [p.get("psp_amplitude_mV") for p in P]
            so = [s.get("single_stim_extreme_deviation_mV") for s in S]
            si = [y.get("single_stim_extreme_deviation_mV") for y in Y]
            if not any(isinstance(x, (int, float)) for x in so + si):
                # harness summary of a tree without the revision diagnostics: deflection of the metrics trace
                so = [p.get("post_extreme_deviation_mV") for p in P]
            pm = [p.get("paired_max_amplitude_mV") for p in P]
            last = [c.get("peak_last_node_mV") for c in C]
            if not any(isinstance(x, (int, float)) for x in last):
                last = [p.get("terminal_ap_peak_mV") for p in P]
            print(f"   {ph:12s} {str(wraps):>5s} | {rel_n:3d}/{rel_known:<2d}  "
                  f"{('%3d/%-2d' % (sum(1 for x in reach if x is True), reach_known)) if reach_known else '   -  '} | "
                  f"{ms(cv, 3)} ({cv_n}) | {ms(psp, 3)} | {ms(so, 3)} {ms(si, 3)} | {ms(pm, 3)} | {ms(last, 1)}")
            rows.append(dict(phase=ph, wraps=wraps, release=rel, reaches_last_node=reach, velocity_m_s=cv,
                             psp_amplitude_mV=psp, soma_deflection_mV=so, site_deflection_mV=si,
                             paired_max_amplitude_mV=pm, last_node_peak_mV=last))
        out.append(dict(batch=batch, conn=conn, n=n, repeats=[d.get("repeat") for d in docs], phases=rows,
                        noise=docs[0].get("noise"), environment=docs[0].get("env"),
                        pre_chain=dict(nodes=[p.get("chain_n_nodes") for p in pre],
                                       internode_um=[p.get("chain_internode_um") for p in pre],
                                       length_um=[p.get("chain_length_um") for p in pre],
                                       diam_um=[p.get("chain_diam_um") for p in pre]),
                        wall_s=[d.get("wall") for d in docs], peak_rss_mb=[d.get("rss") for d in docs],
                        pre_soma_spikes=[d.get("n_pre_spikes") for d in docs],
                        post_trace_crossings_0mV=[d.get("n_post_up") for d in docs]))
    if not out:
        print("no runs found")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
