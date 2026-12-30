"""s3_sens_table.py BASELINE_ROOT ARM_ROOT [ARM_ROOT ...] : S3 sensitivity arms against the final S3 batch (roots relative to runs/).
Per arm and connection: thr50 / thr100 (smallest wrap count from which at least half / all of the repeats transmit) and the mean single PSP
(mV, all repeats; 0 where transmission fails) at chosen wrap counts; the baseline is restricted to the repeats each arm has.
"""
import glob
import json
import os
from pathlib import Path
import pickle
import re
import sys
from statistics import mean

RUNS = os.environ.get("RESULTS", "results")
SHOW = {"P-P": (4, 5, 6, 16), "P-I": (4, 5, 6, 16), "I-P": (2, 3, 4, 8), "I-I": (2, 4, 8)}


def read_trial(path):
    path = Path(path)
    marker = json.loads((path.parents[3] / "verified.json").read_text())
    record = json.loads(path.with_name("rev_manifest.json").read_text())
    if (marker["kind"] != "production" or marker["protocol"] != record["switches"]["protocol"]
            or marker["code"] != record["environment"]["NIMG_REV_CODE_DIGEST"]
            or marker["geometry"] != record["environment"]["NIMG_REV_GEOMETRY_DIGEST"]):
        raise ValueError(f"Unverified trial: {path}")
    with path.open("rb") as f:
        d = pickle.load(f)
    ok = record["synaptic_transmission_success"]
    if not isinstance(ok, bool) or d["synaptic_transmission_success"] != ok:
        raise ValueError(f"Inconsistent success flag: {path}")
    return ok, float(d["single_psp_amplitude"]) if ok else 0.0, record["conduction"]["peak_last_node_mV"]


def collect(root):
    tab = {}
    for f in glob.glob(os.path.join(RUNS, root, "*", "myelin_wraps_gradient", "layer_*", "repeat_*", "metrics.pkl")):
        m = re.search(r"layer_(\d+)_([a-z])_([a-z]).*repeat_(\d+)", f)
        if not m:
            continue
        ok, psp, _ = read_trial(f)
        group = tab.setdefault((f"{m.group(2).upper()}-{m.group(3).upper()}", int(m.group(1))), {})
        key = int(m.group(4))
        if key in group:
            raise ValueError(f"Duplicate repeat {key}: {f}")
        group[key] = (ok, psp)
    if not tab or any(set(v) != set(range(1, 9)) for v in tab.values()):
        raise ValueError(f"Expected 8 verified repeats in every condition of {root}")
    return tab


def thr(tab, conn, reps, frac):
    out = None
    for w in sorted({w for (c, w) in tab if c == conn}, reverse=True):
        v = [x for r, x in tab[(conn, w)].items() if r in reps]
        if not v:
            continue
        if sum(1 for x in v if x[0]) / len(v) >= frac:
            out = w
        else:
            break
    return out


def psp(tab, conn, w, reps):
    v = [x[1] for r, x in tab.get((conn, w), {}).items() if r in reps and x[1] is not None]
    return f"{mean(v):5.2f}" if v else "  -  "


def line(name, tab, reps):
    cells = []
    for conn, ws in SHOW.items():
        a, b = thr(tab, conn, reps, 0.5), thr(tab, conn, reps, 1.0)
        cells.append(f"{conn} {'-' if a is None else a}/{'-' if b is None else b} " + " ".join(psp(tab, conn, w, reps) for w in ws))
    n = len({r for v in tab.values() for r in v if r in reps})
    print(f"{name:28s} n={n} | " + " | ".join(cells))


def main():
    base = sys.argv[1]
    base_tab = collect(base)
    print("columns: thr50/thr100, then PSP (mV) at " + "; ".join(f"{c} {ws}" for c, ws in SHOW.items()))
    all_reps = {r for v in base_tab.values() for r in v}
    line("BASELINE (all repeats)", base_tab, all_reps)
    for a in sys.argv[2:]:
        t = collect(a)
        reps = {r for v in t.values() for r in v}
        if not reps:
            print(f"{a}: no results")
            continue
        if reps != all_reps:
            line(f"  baseline, repeats {min(reps)}-{max(reps)}", base_tab, reps)
        line(a.split("/")[-1] if "/" in a else a, t, reps)


if __name__ == "__main__":
    main()
