"""Read-only S5 input index. Group and repeat, never glob order, identify a run."""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from revcore import protocol

BATCH = protocol.STATIC_BATCH
GROUPS = ("normal_low", "csds_low", "normal_high", "csds_high")
REPEATS = tuple(range(1, 9))
# The two prefixes are storage keys for glial composition, not diagnoses.
XTICK_SHORT = dict(zip(GROUPS, ("G1-Low", "G2-Low", "G1-High", "G2-High")))
TEST_MARKER = ".s5-test-data"
RECORD_MS, DISCARD_MS, MERGE_MS = 5000.0, 200.0, 3.0
ANALYSED_MS = RECORD_MS - DISCARD_MS


def repeat_id(value):
    if not re.fullmatch(r"\d+(?:\.0+)?", str(value)):
        raise ValueError(f"Invalid repeat: {value!r}")
    rid = int(str(value).split(".")[0])
    if rid not in REPEATS:
        raise ValueError(f"Unexpected repeat: {rid}")
    return rid


def aligned_repeats(store, expected=None):
    """Require identical keys, even if an individual metric at a key is undefined."""
    if set(store) != set(GROUPS):
        raise ValueError(f"Expected groups {GROUPS}; got {list(store)}")
    ids = sorted(store[GROUPS[0]]) if expected is None else sorted(expected)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError(f"Need at least two distinct repeats, got {ids}")
    for g in GROUPS:
        if sorted(store[g]) != ids:
            raise ValueError(f"{g}: expected repeats {ids}, got {sorted(store[g])}")
    return ids


def input_root(root=None):
    root = root or os.environ.get("S5_INPUT_ROOT")
    if not root:
        raise ValueError("Supply --root or S5_INPUT_ROOT; no legacy data fallback")
    path = Path(root).expanduser().resolve(strict=True)
    if not path.is_dir() or "s5_static_u2_inputs" in str(path).lower():
        raise ValueError(f"Not a final S5 input directory: {path}")
    return path


def output_dir(root, output=None):
    output = output or os.environ.get("FIG_OUT_DIR")
    if not output:
        raise ValueError("Supply --out-dir or FIG_OUT_DIR")
    out = Path(output).expanduser().resolve()
    src = input_root(root)
    if src == out or src in out.parents or out in src.parents:
        raise ValueError(f"Input and output trees must be disjoint: {src}, {out}")
    return out


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def _check_source(text, group, rid):
    # Accept the build script's "<group>_r<N> <- <batch>" or a full source path.
    text = text.replace("\\", "/")
    batches = set(re.findall(r"(?<![\w-])s5u\w+_n\d+(?![\w-])", text))
    keys = re.findall(r"(?<!\w)((?:normal|csds)_(?:low|high))_r(\d+)(?!\w)", text)
    if batches != {BATCH} or {(g, int(r)) for g, r in keys} != {(group, rid)}:
        raise ValueError(f"Wrong S5 source for {group} r{rid}: {text!r}")
    for r, census in re.findall(r"/sim_run_(\d+)_(normal|csds)(?:/|$)", text):
        if int(r) != rid or census != group.split("_")[0]:
            raise ValueError(f"Wrong source run: {text!r}")


def _check_metadata(data, group, rid, test):
    census = group.split("_")[0]
    proof = False
    for source in (data / "SOURCE.txt", data.parent / "SOURCE.txt"):
        if source.exists():
            _check_source(source.read_text(encoding="utf-8-sig").strip(), group, rid)
            proof = True
    meta = data / "run_metadata.json"
    if meta.exists():
        doc = read_json(meta)
        if (repeat_id(doc["run_index"]) != rid or
                doc["simulation_state"] not in (group, census)):
            raise ValueError(f"Group/repeat mismatch: {meta}")
        if not test and doc.get("parameters", {}).get("num_neurons", 500) != 500:
            raise ValueError(f"Expected 500 cells: {meta}")
        save_dir = doc.get("save_directory", "")
        if save_dir and ("s5u" in save_dir or not proof):
            _check_source(save_dir, group, rid)
            proof = True
    if not test and not proof:
        raise ValueError(f"Missing final run provenance (SOURCE.txt or run_metadata.json): {data}")
    conv = data / "metrics_convention.json"
    if conv.exists():
        doc = read_json(conv)
        for key, target in (("record_ms", RECORD_MS), ("discard_ms", DISCARD_MS),
                            ("time_shift_ms", DISCARD_MS), ("merge_ms", MERGE_MS),
                            ("analysed_ms", ANALYSED_MS)):
            if key in doc and not math.isclose(float(doc[key]), target, abs_tol=1e-4):
                raise ValueError(f"{conv}: {key}={doc[key]}, expected {target}")
    manifests = [p for p in (data.parent / "run_manifest.json", data / "run_manifest.json") if p.exists()]
    if not manifests:
        if test:
            return None
        raise ValueError(f"No seed manifest for {group} r{rid}: {data}")
    if len(manifests) > 1:
        raise ValueError(f"Ambiguous run manifests: {manifests}")
    doc = read_json(manifests[0])
    if (doc["status"] != "completed" or repeat_id(doc["repeat"]) != rid or
            doc["group"] not in (group, census) or
            (not test and doc["num_cells"] != 500)):
        raise ValueError(f"Inconsistent or incomplete run: {manifests[0]}")
    if not test:
        flags = doc["switches"]
        expected_phase = "initial" if group.endswith("_high") else "minimum"
        if (flags["protocol"] != protocol.PROTOCOL or flags["soma_threshold_mV"] != -20
                or flags["NIMG_REV_NET_RELEASE_THRESHOLD_MV"] != 0
                or doc["environment"]["NIMG_REV_RUN_KIND"] != "production"
                or flags["NIMG_REV_MYELIN_HOLD"] != ["phase", expected_phase]
                or flags["NIMG_REV_S6_CENSUS"] != census
                or flags["NIMG_REV_ECS_DATA_DIR"] != "data/periodic_x_v2/gap_20nm"
                or flags["NIMG_REV_MECH1_OVERRIDES"]["ECS_ABSOLUTE_MAX_DILUTION"] != 0.6
                or doc["total_time_ms"] != RECORD_MS or doc["integrator"]["h_celsius"] != 15
                or doc["integrator"]["h_dt_ms"] != 0.00625):
            raise ValueError(f"Unexpected S5 condition or production settings: {manifests[0]}")
    return int(doc["network_seed"]), int(doc["schaffer_seed"])


def group_files(data, group, rid, stem, ext):
    """Exactly one file, from this repeat. Never let a later glob match overwrite a value."""
    matches = sorted(data.glob(f"{stem}_*.{ext}"))
    allowed = {f"{stem}_{tag}.{ext}" for tag in (group, group.split("_")[0])}
    if len(matches) != 1 or matches[0].name not in allowed or not matches[0].is_file():
        raise ValueError(f"{group} r{rid}: expected one {stem} for this group in {data}, got {matches}")
    file = matches[0]
    if file.resolve() != file.absolute():
        _check_source(str(file.resolve()), group, rid)
    return file


class RunIndex:
    """Validate the whole design before a panel reads its first value.

    Native <batch>/<group>_rN/sim_run_N_<census>/data and the figure builder's
    experimental_group_<group>/run_NN/data layout are supported. No mixing.
    """

    def __init__(self, root=None, *, test=None):
        self.root = input_root(root)
        self.test = (os.environ.get("S5_TEST_DATA") == "1") if test is None else test
        marked = (self.root / TEST_MARKER).is_file()
        if marked != self.test or (self.test and BATCH in self.root.parts):
            raise ValueError(f"Synthetic tests require both --test-data and {TEST_MARKER}; never use on a final batch")
        self.data = {g: {} for g in GROUPS}
        native = sorted(p for p in self.root.glob("*_r[0-9]*") if p.is_dir())
        normalized = sorted(self.root.glob("experimental_group_*"))
        if native and normalized:
            raise ValueError(f"Mixed native and figure input trees: {self.root}")
        if native:
            if not self.test and self.root.name != BATCH:
                raise ValueError(f"Expected native batch {BATCH}")
            for path in native:
                group, _, number = path.name.rpartition("_r")
                runs = list(path.glob("sim_run_*"))
                rid = repeat_id(number)
                if len(runs) != 1 or runs[0].name != f"sim_run_{rid}_{group.split('_')[0]}":
                    raise ValueError(f"Ambiguous or wrong run below {path}: {runs}")
                if not self.test:
                    verified = read_json(path / "verified.json")
                    env = read_json(runs[0] / "run_manifest.json")["environment"]
                    if (verified["kind"] != "production" or verified["protocol"] != protocol.PROTOCOL
                            or verified["code"] != env["NIMG_REV_CODE_DIGEST"]
                            or verified["geometry"] != env["NIMG_REV_GEOMETRY_DIGEST"]):
                        raise ValueError(f"Missing verification or mixed input versions: {path}")
                    marker = read_json(runs[0] / "run_done.json")
                    if (marker.get("status") != "completed" or repeat_id(marker["run_index"]) != rid
                            or marker.get("simulation_state") != group.split("_")[0]):
                        raise ValueError(f"Invalid completion marker: {runs[0]}")
                self._add(group, rid, runs[0] / "data")
        else:
            for path in normalized:
                group = path.name.removeprefix("experimental_group_")
                if group not in GROUPS:
                    raise ValueError(f"Unexpected group: {path}")
                for run in path.glob("run_*"):
                    self._add(group, repeat_id(run.name.removeprefix("run_")), run / "data")
        self.blocks = aligned_repeats(self.data, None if self.test else REPEATS)
        seeds = {}
        for g in GROUPS:
            for rid in self.blocks:
                seeds[g, rid] = _check_metadata(self.data[g][rid], g, rid, self.test)
        self.seeds = {}
        if any(v is not None for v in seeds.values()):
            for rid in self.blocks:
                values = {seeds[g, rid] for g in GROUPS}
                if None in values or len(values) != 1:
                    raise ValueError(f"Missing or inconsistent seeds within repeat {rid}")
                self.seeds[rid] = values.pop()
            if any(len(set(col)) != len(self.blocks) for col in zip(*self.seeds.values())):
                raise ValueError("Seeds reused across repeats")

    def _add(self, group, rid, data):
        if group not in GROUPS or rid in self.data[group] or not data.is_dir():
            raise ValueError(f"Unexpected, duplicate or incomplete run: {data}")
        if data.resolve() != data.absolute():
            _check_source(str(data.resolve()), group, rid)
        self.data[group][rid] = data

    def files(self, stem, ext):
        return [(g, r, group_files(self.data[g][r], g, r, stem, ext))
                for g in GROUPS for r in self.blocks]

    def metrics_files(self):
        # Accept a complete compact set or a complete full set. Never combine
        # storage variants per run; partial compact trees are build errors.
        compact = any(any(d.glob("compact_metrics_*.npz"))
                      for group in self.data.values() for d in group.values())
        return self.files("compact_metrics" if compact else "spikelfp_metrics", "npz")

    def illustration_files(self, group, network=False):
        """Illustrations are from repeat 1 only; never mix two download roots."""
        if 1 not in self.blocks:
            raise ValueError("Spatial illustrations require repeat 1")
        data = self.data[group][1]
        mat = group_files(data, group, 1, "spatial_distribution_data", "mat")
        results = data.parent / "simulation_results.pkl"
        if network and (not results.is_file() or results.resolve().parent != data.parent.resolve()):
            raise ValueError(f"Missing co-located network results: {results}")
        return mat, results

    def check_auxiliary(self, path, source_batch):
        path = Path(path).expanduser().resolve(strict=True)
        if ("s5_static_u2_inputs" in str(path).lower()
                or (self.test and self.root not in path.parents)
                or (not self.test and source_batch != BATCH)):
            raise ValueError(f"Unverified auxiliary input: {path}; require source_batch={BATCH}")

    def summaries(self):
        for g, r, path in self.files("spikelfp_summary", "json"):
            doc = read_json(path)
            if doc.get("state", g) not in (g, g.split("_")[0]):
                raise ValueError(f"Inconsistent summary group: {path}")
            if "repeat" in doc and repeat_id(doc["repeat"]) != r:
                raise ValueError(f"Inconsistent summary repeat: {path}")
            if "group" in doc and doc["group"] != g:
                raise ValueError(f"Inconsistent summary condition: {path}")
            if not self.test and "duration_ms" not in doc:
                raise ValueError(f"Missing analysis duration: {path}")
            if "duration_ms" in doc and not math.isclose(float(doc["duration_ms"]), ANALYSED_MS, abs_tol=1e-4):
                raise ValueError(f"Unexpected analysis duration: {path}")
            yield g, r, doc
