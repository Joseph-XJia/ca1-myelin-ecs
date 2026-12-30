"""Read-only: continuous-wrap S6 initial phase against the same-block S5 G2-high run.

Usage:
  python s6_identity_check.py S6_ROOT S5_ROOT OUT_JSON

S6_ROOT contains r1..r8/sim_run_<r>_csds. S5_ROOT contains csds_high_r<r>/sim_run_<r>_csds.
Compares structure hashes and every spike in [0, 5000) ms. Does not start or stop simulations.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

WINDOW_MS = 5000.0


def run_dir(root, repeat, s6):
    root = Path(root)
    if s6:
        return root / f"r{repeat}" / f"sim_run_{repeat}_csds"
    return root / f"csds_high_r{repeat}" / f"sim_run_{repeat}_csds"


def manifest(run):
    return json.loads((run / "run_manifest.json").read_text())


def spikes(run):
    mat = loadmat(run / "data" / "spikes_by_type_csds.mat", squeeze_me=True)
    out = {}
    for kind in ("pyramidal", "interneuron"):
        n = int(np.ravel(mat[f"n_cells_{kind}"])[0])
        trains = []
        for i in range(n):
            key = f"spikes_percell_{kind}_{i}_ms"
            st = np.sort(np.asarray(mat[key], float).ravel()).round(6)
            trains.append(st[(st >= 0) & (st < WINDOW_MS)])
        out[kind] = trains
    return out


def compare_repeat(s6_root, s5_root, repeat):
    a = run_dir(s6_root, repeat, True)
    b = run_dir(s5_root, repeat, False)
    row = {"repeat": repeat, "s6": str(a), "s5": str(b), "ok": False}
    done = a / "run_done.json"
    if not done.is_file():
        row["error"] = "S6 run_done.json missing"
        return row
    status = json.loads(done.read_text()).get("status")
    row["s6_status"] = status
    if status != "completed":
        row["error"] = f"S6 status {status}"
        return row
    ma, mb = manifest(a), manifest(b)
    for run, m in ((a, ma), (b, mb)):
        proof = json.loads((run.parent / "verified.json").read_text(encoding="utf-8"))
        if (m["status"] != "completed" or m["repeat"] != repeat or proof["kind"] != "production"
                or m["event_detection"]["soma_threshold_mV"] != -20 or m["event_detection"]["axon_threshold_mV"] != 0
                or proof["geometry"] != ma["environment"]["NIMG_REV_GEOMETRY_DIGEST"]
                or proof["code"] != ma["environment"]["NIMG_REV_CODE_DIGEST"]):
            raise ValueError(f"Incompatible production data: {run}")
    if (ma["environment"]["NIMG_REV_ARM"], mb["environment"]["NIMG_REV_ARM"]) != ("dynamic", "G2_high"):
        raise ValueError("Expected dynamic versus G2-High")
    row["structure_sha1_s6"] = ma["network"]["structure_sha1"]
    row["structure_sha1_s5"] = mb["network"]["structure_sha1"]
    row["weights_sha1_s6"] = ma["network"]["weights_delays_sha1"]
    row["weights_sha1_s5"] = mb["network"]["weights_delays_sha1"]
    row["hash_same"] = (
        row["structure_sha1_s6"] == row["structure_sha1_s5"]
        and row["weights_sha1_s6"] == row["weights_sha1_s5"]
    )
    sa, sb = spikes(a), spikes(b)
    cells = {}
    all_same = True
    for kind in ("pyramidal", "interneuron"):
        n_a, n_b = len(sa[kind]), len(sb[kind])
        same = 0
        spikes_a = spikes_b = 0
        maxdiff = 0.0
        for ta, tb in zip(sa[kind], sb[kind]):
            spikes_a += int(ta.size)
            spikes_b += int(tb.size)
            if ta.shape == tb.shape and np.array_equal(ta, tb):
                same += 1
            elif ta.shape == tb.shape and ta.size:
                maxdiff = max(maxdiff, float(np.max(np.abs(ta - tb))))
            else:
                all_same = False
        if same != n_a or n_a != n_b:
            all_same = False
        cells[kind] = {
            "cells_s6": n_a,
            "cells_s5": n_b,
            "identical_trains": same,
            "spikes_s6": spikes_a,
            "spikes_s5": spikes_b,
            "max_time_diff_ms": maxdiff,
        }
    row["cells"] = cells
    row["spikes_same"] = all_same
    row["ok"] = bool(row["hash_same"] and row["spikes_same"])
    return row


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: s6c_identity_check.py S6_ROOT S5_ROOT OUT_JSON")
    s6_root, s5_root, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    rows = [compare_repeat(s6_root, s5_root, r) for r in range(1, 9)]
    report = {
        "s6_root": s6_root,
        "s5_root": s5_root,
        "window_ms": [0, WINDOW_MS],
        "n_ok": sum(1 for row in rows if row["ok"]),
        "repeats": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"identity {report['n_ok']}/8", flush=True)
    for row in rows:
        mark = "OK" if row["ok"] else "FAIL"
        print(f"  r{row['repeat']} {mark} hash={row.get('hash_same')} spikes={row.get('spikes_same')} {row.get('error', '')}", flush=True)
    raise SystemExit(0 if report["n_ok"] == 8 else 1)


if __name__ == "__main__":
    main()
