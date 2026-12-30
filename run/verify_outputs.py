"""Only a validated run, not a subprocess exit or a run_done marker alone, may enter analysis."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from preflight import CONNECTIONS, require
from revcore import manifest, protocol


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def metadata(path, requested, rep):
    m = read(path)
    done = read(path.parent / "run_done.json")
    require(m["status"] == done["status"] == "completed" and m["repeat"] == rep, path)
    for k, v in requested.items():
        require(m["environment"].get(k) == v, f"{path}: {k} was not applied")
    sw = m["switches"]
    require(sw["protocol"] == protocol.output_protocol(requested) == protocol.output_protocol(m["environment"])
            and sw["soma_threshold_mV"] == -20
            and sw["axon_threshold_mV"] == 0 and m["integrator"]["h_celsius"] == 15, path)
    return m


def check_node(c, release, label):
    require(c["soma_level_mV"] == -20 and c["level_mV"] == 0 and c["release_threshold_mV"] == release, label)
    require(c["reaches_last_node"] == (c["t_cross_last_node_ms"] is not None), label)
    require(c["last_node_reaches_release_threshold"] == bool(c["source_events_ms"]), label)
    if release == 0:
        require(c["reaches_last_node"] == bool(c["source_events_ms"]), label)
    if not c["reaches_last_node"]:
        require(c["velocity_m_s"] is None, label)
    require(math.isfinite(c["peak_last_node_mV"]), label)


def check_pair(m, name):
    pre, post = m["connection_type"].split("_to_")
    expected = protocol.pair_files(protocol.PAIR, pre, post,
                                   presynaptic=m["environment"].get("NIMG_REV_PAIR_PYRAMIDAL_PRE"))
    cells = m["cells"]
    for k, swc in zip(("pre", "post"), expected):
        require(cells[k]["morphology"] == swc and
                cells[k]["morphology_sha256"] == protocol.catalog()[swc]["sha256"], (name, k, swc))
    syn = m["synapse"]
    threshold = m["switches"]["NIMG_REV_PAIR_RELEASE_THRESHOLD_MV"][int(pre == "interneuron")]
    require(syn["netcon_threshold_mV"] == threshold and syn["site_mode"] == "basal", (name, syn))
    require(m["post"]["psp_recorded_at"] == "soma", name)
    soma = m["post"]["soma"]
    require(soma["peak_mV"] < protocol.SOMA_MV,
            f"{name}: postsynaptic action potential ({soma['peak_mV']:.3f} mV); cannot report a subthreshold PSP")
    if m["section"] == "Section_3":
        require(math.isfinite(soma["baseline_mV"]) and math.isfinite(m["post"]["synapse_site"]["baseline_mV"])
                and math.isclose(m["psp"]["baseline"], soma["baseline_mV"], abs_tol=1e-8),
                (name, "CVODE baseline"))
        post_layers = protocol.static_post_layers(pre, post, m["myelin_layers"], m["environment"])
        require(cells["pre"]["myelin_layers"] == m["myelin_layers"] and
                cells["post"]["myelin_layers"] == post_layers, (name, "pre/post wrap mismatch"))
        c = m["conduction"]
        check_node(c, threshold, name)
        require(c["window_ms"] == [50, 150] and c["peak_last_node_mV"] == m["terminal_ap_peak_mV"]
                and m["synaptic_transmission_success"] == bool(c["source_events_ms"]), name)
    else:
        require(set(m["phases"]) == {"initial", "degradation", "minimum", "recovery", "final"}, name)
        for phase, p in m["phases"].items():
            c = m["conduction"]["phases"][phase]
            check_node(c, threshold, (name, phase))
            require(p["terminal_ap_peak_mV"] == c["peak_last_node_mV"] and
                    p["synaptic_transmission_success"] == bool(c["source_events_ms"]), (name, phase))
            require(c["layers_at_stim"] == p["layers"] and c["applied_update_ms"] < p["stim_ms"]
                    and 2 <= p["layers"] <= protocol.FULL_WRAPS[pre]
                    and 2 <= c["post_layers_at_stim"] <= protocol.FULL_WRAPS[post], (name, phase))
            if p["psp_time_to_peak_ms"] is not None:
                require(math.isclose(p["psp_time_to_peak_ms"], p["psp_peak_time_ms"] - c["t_cross_soma_ms"]),
                        (name, phase, "PSP latency"))
            if "paired_layers" in p:
                signed = p["paired_signed_extremum_mV"]
                require(p["paired_layers"] == p["layers"] and p["paired_baseline_mV"] == p["psp_baseline_mV"]
                        and math.isclose(p["paired_max_amplitude_mV"], max(0, signed if pre == "pyramidal" else -signed)),
                        (name, phase, "paired reference or polarity"))


def check_static_endpoint(path, reference):
    """Same-build, same-seed controls: compare through the first stimulus, including baseline.

    CVODE may store a different last point near 500 ms. The test window ends
    before the pair at 150 ms, exactly as for the reported single response.
    """
    trial, ref = read(path), read(reference)
    require(trial["switches"]["protocol"] == protocol.BILATERAL_PROTOCOL and
            ref["switches"]["protocol"] == protocol.PROTOCOL and
            trial["environment"]["NIMG_REV_CODE_DIGEST"] == ref["environment"]["NIMG_REV_CODE_DIGEST"],
            (path, "unmatched reference version"))
    require(all(trial[k] == ref[k] for k in ("connection_type", "repeat", "cells", "seeds", "conduction"))
            and math.isclose(trial["psp"]["amplitude"], ref["psp"]["amplitude"], rel_tol=0, abs_tol=1e-8),
            (path, "different full-wrap response"))
    with np.load(path.with_name("signals_minimal.npz"), allow_pickle=False) as x, \
            np.load(reference.with_name("signals_minimal.npz"), allow_pickle=False) as y:
        a, b = x["t"] < 150, y["t"] < 150
        require(np.any(a) and np.any(~a) and np.any(~b) and
                all(np.array_equal(x[key][a], y[key][b]) for key in ("t", "v_pre", "v_post")),
                (path, "full-wrap baseline or first-pulse trace depends on sweep history"))


def check_network(path, m, rep, cells, duration):
    group = m["group"]
    network = m["network"]
    require(m["network_seed"] == manifest.network_seed_for_repeat(rep) and
            m["schaffer_seed"] == manifest.schaffer_seed_for_repeat(rep), path)
    require(m["num_cells"] == network["n_cells"] == cells and m["total_time_ms"] == duration
            and m["resumed_from_ms"] in (None, 0) and m["switches"]["NIMG_REV_NET_RELEASE_THRESHOLD_MV"] == 0, path)
    kinds, files = network["cell_types_by_cell"], network["morphologies_by_cell"]
    require(len(kinds) == len(files) == cells and all(f in protocol.NETWORK[k] for f, k in zip(files, kinds)), path)
    data = path.parent / "data"
    simulated = loadmat(data / f"sim_spike_trains_{group}.mat")
    counted = loadmat(data / f"spikes_by_type_{group}.mat")
    ids = np.array([i for i, k in enumerate(kinds) if k in protocol.FULL_WRAPS])
    with np.load(data / f"rev_wrap_counts_{group}.npz", allow_pickle=False) as w:
        require(np.array_equal(w["cell_index"], ids) and np.array_equal(w["cell_type"], np.array(kinds)[ids]), path)
        require(np.allclose(w["time_ms"], np.arange(0, duration, 100), rtol=0, atol=1e-6) and
                np.array_equal(w["layers"], w["mech1_layers"]), "Incomplete or inconsistent wrap logs")
        for kind, hi in protocol.FULL_WRAPS.items():
            selected = w["layers"][:, w["cell_type"] == kind]
            require(np.all((selected >= 2) & (selected <= hi)), f"{kind} wraps")
    with np.load(data / f"rev_raw_crossings_{group}.npz", allow_pickle=False) as raw:
        require(np.array_equal(raw["cell_index"], ids) and np.all(raw["soma_n"] >= 0), path)
        require(np.all(raw["axon_n"][raw["cell_type"] == "pyramidal"] >= 0), "Missing terminal trace")
        for key, val in protocol.event_metadata().items():
            for payload in (raw, simulated, counted, m["event_detection"]):
                require(float(np.asarray(payload[key]).item()) == val, f"{path}: {key}")
        require(float(raw["hard_refractory_ms"]) == 0, "Raw crossings must be unmerged")
    for kind, site in (("pyramidal", "axon"), ("interneuron", "soma")):
        vectors = simulated[f"spike_times_{kind}_ms"].ravel()
        require(simulated[f"source_used_{kind}"].item() == site and len(vectors) ==
                counted[f"n_cells_{kind}"].item() == kinds.count(kind), f"{path}: {kind}")
        for i, v in enumerate(vectors):
            times = v.ravel()
            require(np.array_equal(times, counted[f"spikes_percell_{kind}_{i}_ms"].ravel()) and
                    np.isfinite(times).all() and (np.diff(times) >= 0).all(), (path, kind, i))
    lfp = loadmat(data / f"lfp_signals_{group}.mat", variable_names=["time", "raw_lfp"])
    require(lfp["raw_lfp"].shape == (4, duration * 40 + 1) and np.isfinite(lfp["raw_lfp"]).all() and
            np.allclose(lfp["time"].ravel(), np.arange(duration * 40 + 1)/40, rtol=0, atol=1e-5), path)


def verify(folder, program, rep, arm, conn, wraps, cells, ms):
    folder = Path(folder)
    requested = read(folder / "requested.json")
    version = protocol.output_protocol(requested)
    require(folder.parents[3].name == version and folder.parents[1].name == program and
            (version == protocol.PROTOCOL or program == "static"), "Unexpected result namespace")
    if program == "network":
        path, = folder.glob("sim_run_*/run_manifest.json")
        m = metadata(path, requested, rep)
        check_network(path, m, rep, cells, ms or arm["ms"])
        n = 1
    else:
        selection = conn or arm["conn"]
        connections = CONNECTIONS if selection == "ALL" else selection.split(",")
        expected = set()
        for c in connections:
            key = "pyramidal_wraps" if c[0] == "P" else "interneuron_wraps"
            levels = map(int, (wraps or arm[key]).split(",")) if program == "static" else [None]
            expected.update((c, w) for w in levels)
        seen = set()
        for path in folder.rglob("rev_manifest.json"):
            m = metadata(path, requested, rep)
            check_pair(m, path)
            c = "-".join(x[0].upper() for x in m["connection_type"].split("_to_"))
            key = (c, m.get("myelin_layers"))
            require(key not in seen, f"Duplicate record: {path}")
            seen.add(key)
        require(seen == expected, f"Incomplete {program} output: missing={expected-seen}, extra={seen-expected}")
        n = len(seen)
    with (folder / "verified.json").open("x", encoding="utf-8") as f:
        json.dump(dict(protocol=version, kind=requested["NIMG_REV_RUN_KIND"], repeat=rep,
                       records=n, code=requested["NIMG_REV_CODE_DIGEST"],
                       geometry=requested["NIMG_REV_GEOMETRY_DIGEST"]), f, indent=2)
    print(f"Validated {n} {program} record(s): {folder}")
