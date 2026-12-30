"""Shared single-stimulus records for Fig 4g and Supp Fig 7d/f (the five-phase production runs)."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


FOLDERS = {"pyramidal_to_pyramidal": "P-P", "pyramidal_to_interneuron": "P-I",
           "interneuron_to_pyramidal": "I-P", "interneuron_to_interneuron": "I-I"}
PHASES = ["initial", "degradation", "minimum", "recovery", "final"]
REPEATS = range(1, 9)
KEYS = ["conn", "repeat", "phase"]
SKIP = "NIMG_REV_S4_SKIP_MYELIN_IN_PSP_WINDOW"


def check_grid(df):
    """Require one observation per connection × one-based repeat × phase, not merely 160 rows."""
    expected = pd.MultiIndex.from_product([list(FOLDERS.values()), REPEATS, PHASES], names=KEYS)
    actual = pd.MultiIndex.from_frame(df[KEYS])
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Invalid S4 grid: missing={expected.difference(actual).tolist()}, "
                         f"extra={actual.difference(expected).tolist()}, duplicate={actual[actual.duplicated()].tolist()}")


def _unique_keys(pairs):
    # The default JSON decoder silently overwrites repeated phase keys.
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("Duplicate key in S4 manifest")
    return d


def _held_states(directory, manifest):
    """Read the presynaptic update history, not the index evaluated post hoc at stimulus time."""
    with (directory / "continuous_dynamics.pkl").open("rb") as f:
        cd = pickle.load(f)
    pre, post = manifest["connection_type"].split("_to_")
    if ((cd["pre_type"], cd["post_type"]) != (pre, post) or cd["connection_type"] != manifest["connection_type"]
            or cd["rev_seeds"] != manifest["seeds"] or cd["phase_names"] != PHASES):
        raise ValueError(f"{directory}: trace and manifest disagree on connection, seeds or phases")
    history = cd["myelin_dynamics"][pre]
    times, indices, layers = (np.asarray(history[k], float) for k in ("time", "myelin_index", "num_layers"))
    if (not len(times) or times.shape != indices.shape or times.shape != layers.shape
            or not np.isfinite([times, indices, layers]).all() or not (np.diff(times) > 0).all()):
        raise ValueError(f"{directory}: invalid presynaptic myelin update history")
    states = {}
    for ph, p in manifest["phases"].items():
        stim = float(p["stim_ms"])
        recorded = [s["time"] for s in cd["stim_info"] if s["phase"] == ph and s["type"] == "single"]
        # Updates are tracked every 10 ms outside the hold. A missing tick must not be
        # silently replaced by a still earlier state, or by the nominal +100 ms value.
        j = int(np.searchsorted(times, stim, side="left"))
        if (recorded != [stim] or not 0 < j < len(times) or not np.isclose(stim - times[j - 1], 10.0)
                or times[j] < stim + 150.0):
            raise ValueError(f"{directory}/{ph}: cannot verify held state across the single-stimulus window")
        states[ph] = (indices[j - 1], layers[j - 1], times[j - 1], times[j])
    return states


def load_phase_records(root, *, held_only=False):
    """Legacy non-skip runs use their nominal indices. Never mix sources within a batch."""
    root = Path(root)
    manifests = {p.parent: json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
                 for p in root.glob("*_to_*/repeat_*/rev_manifest.json")}
    flags = {m.get("switches", {}).get(SKIP, False) for m in manifests.values()}
    if held_only and True not in flags:
        return None
    expected = {root / folder / f"repeat_{r}": (folder, r) for folder in FOLDERS for r in REPEATS}
    if manifests.keys() != expected.keys() or set(root.glob("*_to_*/repeat_*")) != expected.keys():
        raise ValueError(f"{root}: expected four S4 connections, each with repeat_1 through repeat_8 and manifests")
    if flags != {True}:
        raise ValueError(f"{root}: every baseline run requires the hold")
    rows = []
    for directory, (folder, r) in expected.items():
        m = manifests[directory]
        if (m["connection_type"] != folder or m["repeat"] != r or m["status"] != "completed"
                or set(m["phases"]) != set(PHASES)):
            raise ValueError(f"{directory}: inconsistent connection, repeat, completion status or phases")
        held = _held_states(directory, m) if True in flags else None
        for ph in PHASES:
            p = m["phases"][ph]
            nominal, wraps = float(p["nominal_index"]), float(p["nominal_layers"])
            x, layers, last, following = held[ph]
            if (not np.isclose(p["myelin_index"], x) or p["layers"] != layers or p["paired_layers"] != layers
                    or p["applied_update_ms"] != last or p["netcon_release_threshold_mV"] != 0):
                raise ValueError(f"Trace and held state differ at {directory}/{ph}")
            amp, success = float(p["psp_amplitude_mV"]), p["synaptic_transmission_success"]
            if not isinstance(success, bool) or not np.isfinite([x, layers, nominal, wraps, amp]).all():
                raise ValueError(f"{directory}/{ph}: invalid index, layer count, amplitude or success")
            rows.append(dict(conn=FOLDERS[folder], repeat=r, phase=ph, x=x, layers=layers, amp=amp,
                             success=100.0 * success, index_source="held" if held else "nominal",
                             stim_ms=p["stim_ms"], update_ms=last, next_update_ms=following,
                             nominal_x=nominal, nominal_layers=wraps))
    df = pd.DataFrame(rows)
    check_grid(df)
    return df
