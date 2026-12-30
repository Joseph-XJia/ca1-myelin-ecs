"""Short, isolated NEURON checks. Run on a compute host, never on the laptop."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.io import loadmat

from preflight import ROOT, check_sources, check_design, check_inputs, require
from revcore.protocol import BILATERAL_PROTOCOL, FULL_WRAPS, PROTOCOL
from verify_outputs import check_static_endpoint


CASES = {
    "network_trajectory": "network dynamic --cells 40 --ms 500",
    "pair_trajectory": "changing baseline",
    "bilateral_p": "static baseline --bilateral --conn P-P,P-I --wraps 2,4,5,6,16",
    "bilateral_i": "static baseline --bilateral --conn I-P,I-I --wraps 2,5,8",
    "excitatory": "static baseline --conn P-P,P-I --wraps 4,5,6,16",
    "inhibitory": "static baseline --conn I-P,I-I --wraps 2,8",
    "threshold_control": "static threshold_-20_-20 --conn P-P --wraps 4,6",
    "pair_r8": "changing baseline --conn P-P --repeat 8",
    "matched_initial": "network G2_high --cells 40 --ms 100",
    "matched_sites": "network schaffer_sites_4 --cells 40 --ms 100",
    "site_reference": "network G1_high --cells 40 --ms 100",
    "wide_geometry": "static gap_38nm --conn P-I --wraps 16",
    "short_phase": "changing phase_duration_L1 --conn P-P",
    "paired_delay": "changing netcon_delay_ra_L5 --conn I-P",
    "map_off": "network mapping_off_5_3 --cells 40 --ms 100",
    # The endpoint is physically identical for the two designs. Replay just
    # that state, with no lower-wrap history, as a matched control per seed.
    **{f"full_{prefix}_r{rep}": f"static baseline --conn {connections} --wraps {hi} --repeat {rep}"
       for prefix, connections, hi in (("p", "P-P,P-I", 16), ("i", "I-P,I-I", 8))
       for rep in range(1, 9)},
}


def check_case(out, key):
    result = out / key
    cmd = [sys.executable, "-B", "run/launch.py", *CASES[key].split(), "--out", str(result), "--smoke"]
    with (out / f"{key}.log").open("x") as f:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    success = rc == 0 and len(list(result.rglob("verified.json"))) == 1
    print(("PASS" if success else "FAIL"), key, flush=True)
    return success


def bilateral_checks(out):
    def records(key):
        result = {}
        for path in (out / key).rglob("rev_manifest.json"):
            row = json.loads(path.read_text())
            result[row["connection_type"], row["myelin_layers"]] = (path, row)
        return result

    for original, bilateral in (("excitatory", "bilateral_p"), ("inhibitory", "bilateral_i")):
        before, after = records(original), records(bilateral)
        require(before and before.keys() <= after.keys(), "Missing matched static tests")
        for (conn, n), (ref_path, ref) in before.items():
            pre, post = conn.split("_to_")
            path, trial = after[conn, n]
            require(ref["switches"]["protocol"] == PROTOCOL and
                    trial["switches"]["protocol"] == BILATERAL_PROTOCOL, "Mixed protocols")
            require(ref["seeds"] == trial["seeds"] and ref["cells"]["pre"] == trial["cells"]["pre"],
                    (conn, n, "changed presynaptic model"))
            if n == FULL_WRAPS[pre]:
                endpoint, _ = records(f"full_{pre[0]}_r1")[conn, n]
                check_static_endpoint(path, ref_path)
                check_static_endpoint(path, endpoint)
            else:
                cell = trial["cells"]["post"]
                require(cell["myelin_layers"] < FULL_WRAPS[post] and
                        cell["internode_cm"] > ref["cells"]["post"]["internode_cm"],
                        (conn, n, "postsynaptic internodes did not change"))
    print("Matched unilateral/bilateral seeds, presynaptic cells, full-wrap PSPs and post capacitance")


def linked_checks(out):
    bilateral_checks(out)
    table = {}
    for key in ("excitatory", "threshold_control"):
        for f in (out / key).rglob("rev_manifest.json"):
            trial = json.loads(f.read_text())
            if trial["connection_type"] == "pyramidal_to_pyramidal":
                table[key, trial["myelin_layers"]] = trial
    # Same anatomical input, only the release detector varies in the sensitivity control.
    for n in (4, 6):
        a, b = table["excitatory", n], table["threshold_control", n]
        require(a["cells"] == b["cells"] and a["seeds"] == b["seeds"], f"Unpaired threshold control at {n}")
        require((a["netcon_release_threshold_mV"], b["netcon_release_threshold_mV"]) == (0, -20), "Threshold mix")
    for f in (out / "pair_trajectory").rglob("rev_manifest.json"):
        record = json.loads(f.read_text())
        for phase, p in record["phases"].items():
            require(p["stim_ms"] - p["applied_update_ms"] == 10, (phase, "wrong held tick"))
            d = record["cells"]["pre"]["chain_diam_um"]
            require(np.isclose(p["g_ratio"], d / (d + 2 * 0.015 * p["layers"])), (phase, "g-ratio"))

    def network(key):
        path, = (out / key).rglob("run_manifest.json")
        return path.parent, json.loads(path.read_text())

    for a, b in (("network_trajectory", "matched_initial"), ("matched_sites", "site_reference")):
        pa, ma = network(a)
        pb, mb = network(b)
        for k in ("structure_sha1", "weights_delays_sha1", "morphologies_by_cell"):
            require(ma["network"][k] == mb["network"][k], (a, b, k))
        if a == "matched_sites":
            require(ma["schaffer"]["syn_per_interneuron"] == mb["schaffer"]["syn_per_interneuron"] == 6,
                    "Interneuron Schaffer sites changed")
            require((ma["schaffer"]["syn_per_pyr"], mb["schaffer"]["syn_per_pyr"]) == (4, 6), "Pyramidal sites")
            continue
        u, v = [loadmat(p / "data/spikes_by_type_csds.mat") for p in (pa, pb)]
        n = 0
        for k in u:
            if k.startswith("spikes_percell_"):
                first, second = u[k].ravel().round(6), v[k].ravel().round(6)
                require(np.array_equal(first[first < 100], second[second < 100]), f"Spike mismatch {k}")
                n += int((first < 100).sum())
        require(n > 0, "Vacuous initial-phase match")
        print("Matched first phase:", n, "events")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 10), default=5)
    args = p.parse_args()
    check_design()
    version = check_sources()
    inputs = check_inputs(smoke=False)
    subprocess.run([sys.executable, "-B", "run/test_protocol.py"], cwd=ROOT, check=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = dict(zip(CASES, pool.map(lambda key: check_case(out, key), CASES)))
    require(all(results.values()), f"Do not start production: {results}")
    linked_checks(out)
    require(version == check_sources() and inputs == check_inputs(smoke=False), "Inputs changed during tests")
    summary = dict(protocol=PROTOCOL, bilateral_protocol=BILATERAL_PROTOCOL, code=version,
                   geometry=inputs, checks=results)
    (out / "passed.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
