# -*- coding: utf-8 -*-
"""Calibrate the peak conductance of the single synapse of Section 3 / 4 for the 'basal' site.

    python run/calibrate_pair_weights.py --out-root DIR [--conns P-P P-I I-P I-I]

The Methods describe the weights (0.02 / 0.002 / 0.2 / 0.2 uS for P-P / P-I / I-P / I-I) as the compound,
spatially distributed synaptic conductance seen at the soma, chosen so that single-synapse somatic PSPs are
reliably measurable.  With the synapse on a basal dendrite the same numbers give another somatic PSP; the factor
on the weight (NIMG_REV_PAIR_SYN_WEIGHT_SCALE) is set here so that the somatic PSP at maximal myelination
(16 wraps for a pyramidal, 8 wraps for an interneuron presynaptic cell; no parameter variation; repeat 0)
equals the amplitude that the original Fig. 3 reports (TARGET_MV).

The PSP of a connection does not depend on the axon option as long as the spike reaches the release site, so
Option R and the integrator of Section 3 (CVode) are used. Bracketed iteration on the factor; every evaluation
is one run of run/run_s3_connection.py.  Result: <out-root>/calibration_basal.json and a printed dict
for revcore.flags.CALIBRATED_BASAL_WEIGHT_SCALE.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

TARGET_MV = {"P-P": 4.69, "P-I": 4.02, "I-P": 4.89, "I-I": 6.68}
REF_LAYERS = {"P-P": 16, "P-I": 16, "I-P": 8, "I-I": 8}
with open(os.path.join(REPO, "configs", "static.json"), encoding="utf-8") as f:
    BASE = json.load(f)["common"]
OPT_R = [arg for k, v in BASE.items() if k != "NIMG_REV_PAIR_SYN_WEIGHT_SCALE" for arg in ("--env", f"{k}={v}")]


def evaluate(conn: str, scale: float, out_root: str, tag: str, extra_env) -> dict:
    out_json = os.path.join(out_root, tag, "connection_summary.json")
    if not os.path.exists(out_json):
        cmd = [sys.executable, "-u", os.path.join(HERE, "run_s3_connection.py"), "--conn", conn,
               "--layers", str(REF_LAYERS[conn]), "--repeat", "0", "--noise", "0", "--tag", tag,
               "--out-root", out_root, "--env", f"NIMG_REV_PAIR_SYN_WEIGHT_SCALE={conn}:{scale:.6f}", *OPT_R]
        for kv in extra_env:
            cmd += ["--env", kv]
        subprocess.run(cmd, cwd=REPO, check=True, stdout=subprocess.DEVNULL)
    with open(out_json, encoding="utf-8") as fh:
        d = json.load(fh)
    psp = (d.get("psp") or {}).get("amplitude")
    post = d.get("rev_post") or {}
    syn = d.get("rev_synapse") or {}
    if d["status"] != "ok" or syn["netcon_threshold_mV"] != 0 or not d["synaptic_transmission_success"]:
        raise RuntimeError(f"No valid full-myelin transmission: {out_json}")
    return dict(scale=scale, psp_mV=None if psp is None else float(psp),
                soma_dev_mV=post.get("soma_first_stim_extreme_deviation_mV", post.get("first_stim_extreme_deviation_mV")),
                site_dev_mV=d.get("post_syn_site_extreme_dev_first_stim_mV"),
                post_aps=d.get("post_ap_count"), release=d.get("synaptic_transmission_success"),
                weight_uS=syn.get("weight_uS"), site=syn.get("section"), site_info=syn.get("site_info"),
                e_rev_mV=syn.get("e_rev_mV"), tag=tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--conns", nargs="+", default=["P-P", "P-I", "I-P", "I-I"])
    ap.add_argument("--tol", type=float, default=0.005, help="relative tolerance on the somatic PSP")
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--env", action="append", default=[], help="extra K=V passed to every run")
    args = ap.parse_args()
    args.out_root = os.path.abspath(args.out_root)
    os.makedirs(args.out_root, exist_ok=False)
    result = {}
    for conn in args.conns:
        target = TARGET_MV[conn]
        hist = []
        low, high = 0.0, None
        s = 1.0
        for it in range(args.max_iter):
            r = evaluate(conn, s, args.out_root, f"cal_{conn}_it{it}", args.env)
            hist.append(r)
            print(f"{conn} it{it}: scale {s:.5f} -> PSP {r['psp_mV']} mV (target {target}); site {r['site']}, local {r['site_dev_mV']}, "
                  f"post APs {r['post_aps']}, release {r['release']}", flush=True)
            if r["post_aps"] is None or r["psp_mV"] is None:
                raise RuntimeError(f"Missing postsynaptic diagnostics for {conn}")
            if r["post_aps"] > 0 or r["psp_mV"] > target * (1 + args.tol):
                # A postsynaptic spike is not a high-amplitude PSP and must
                # never enter a secant fit or the final calibration.
                high = s
                s = (low + high) / 2
                continue
            if abs(r["psp_mV"] - target) <= args.tol * target:
                break
            low = s
            s = s * 2 if high is None else (low + high) / 2
        final = hist[-1]
        result[conn] = dict(target_mV=target, reference_wraps=REF_LAYERS[conn], scale=final["scale"],
                            psp_mV=final["psp_mV"], converged=bool(final["post_aps"] == 0 and abs(final["psp_mV"] - target) <= args.tol * target),
                            history=hist)
    doc = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), tolerance=args.tol, result=result,
               flags_dict={k: round(v["scale"], 6) for k, v in result.items() if v["converged"]})
    with open(os.path.join(args.out_root, "calibration_basal.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False, default=str)
    print("CALIBRATED_BASAL_WEIGHT_SCALE =", json.dumps(doc["flags_dict"]))
    return 0 if len(doc["flags_dict"]) == len(result) else 1


if __name__ == "__main__":
    sys.exit(main())
