"""Read-only preflight for the CA1 candidate. Never start a batch from this file."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "Section_1")]
from revcore import flags, manifest, protocol
from s1.l0_axiom.ecs_contract import LAYER_FOLDER_BY_SHORT
from s1.l3_facade.ecs_paths_api import load_mech1_pair_from_single_run, ecs_volume_json_path

PARTS = {"static": 3, "changing": 4, "network": 6}
SOURCES = ("Section_1", "Section_2", "Section_3", "Section_4", "Section_6", "analysis", "figures",
           "run", "revcore", "configs", "data/morphologies", "mod")
CONNECTIONS = {"P-P", "P-I", "I-P", "I-I"}
ARM_THRESHOLDS = {"threshold_-38_-32": "-38,-32", "threshold_-34_-28": "-34,-28",
                  "threshold_-30_-24": "-30,-24", "threshold_-20_-20": "-20,-20",
                  "threshold_-10_-10": "-10,-10"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def unique(pairs):
    obj = {}
    for k, v in pairs:
        require(k not in obj, f"Duplicate config key: {k}")
        obj[k] = v
    return obj


def configs():
    return {key: json.loads((ROOT / "configs" / f"{key}.json").read_text(encoding="utf-8"),
                            object_pairs_hook=unique) for key in PARTS}


def check_sources():
    """All shipped scripts, including analysis and plotting, not just the launchers."""
    signature = hashlib.sha256()
    n = 0
    for folder in SOURCES:
        for p in sorted((ROOT / folder).rglob("*")):
            if p.suffix not in (".py", ".mod", ".json", ".csv") or not p.is_file():
                continue
            if p.suffix == ".json" and folder != "configs":
                continue
            if p.suffix == ".csv" and p.name != "morphologies.csv":
                continue
            data = p.read_bytes()
            signature.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + data)
            if p.suffix != ".py":
                continue
            tree = ast.parse(data, filename=str(p), feature_version=(3, 10))
            compile(tree, str(p), "exec")
            for namespace in [tree, *(x for x in ast.walk(tree) if isinstance(x, ast.ClassDef))]:
                names = [x.name for x in namespace.body if isinstance(x, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
                require(len(names) == len(set(names)), f"Duplicate definition in {p}")
            n += 1
    ruff = shutil.which("ruff") or str(Path(sys.executable).parent / "ruff")
    subprocess.run([ruff, "check", "--no-cache", "--target-version", "py310", "--select",
                    "F821,F822,F823,F405,F811,F601,F602,F631,F632,F634,F701,F702,F704,F706,E902",
                    *SOURCES], cwd=ROOT, check=True)
    print(f"Syntax, name and duplicate-definition checks: {n} Python sources")
    return signature.hexdigest()


def require_tests(path, version, inputs):
    proof = json.loads(Path(path).read_text(encoding="utf-8"))
    from test_end_to_end import CASES
    require(proof["protocol"] == protocol.PROTOCOL and proof["code"] == version
            and proof.get("bilateral_protocol") == protocol.BILATERAL_PROTOCOL
            and proof["geometry"] == {str(k): v for k, v in inputs.items()}
            and proof["checks"] == {name: True for name in CASES}, "Stale or incomplete end-to-end tests")


def require_request(folder, switches):
    """Do not let an archived job list call a low-level wrapper with outdated settings."""
    folder = Path(folder).resolve()
    record = folder / "requested.json"
    require(record.is_file(), "Use run/launch.py; this directory has no validated request")
    asked = json.loads(record.read_text(encoding="utf-8"), object_pairs_hook=unique)
    require(unique([kv.split("=", 1) for kv in switches]) == asked, f"Modified job settings: {folder}")
    require(asked["NIMG_REV_RUN_KIND"] in ("production", "checks") and len(folder.parents) >= 4
            and folder.parents[2].name == asked["NIMG_REV_RUN_KIND"]
            and folder.parents[3].name == protocol.output_protocol(asked)
            and (protocol.S3_POST_MODE not in asked or folder.parents[1].name == "static"),
            f"Wrong output tree: {folder}")
    require(not (folder / "verified.json").exists(), f"Refusing to overwrite {folder}")


def effective(program, name, config, *, bilateral=False):
    arm = config["arms"][name]
    env = {**config["common"], **arm["env"]}
    for key in arm.get("unset", []):
        del env[key]
    require(protocol.S3_POST_MODE not in env, "Select the bilateral protocol explicitly at launch")
    if bilateral:
        require(program == "static", "Bilateral wrap matching is specific to Part 3")
        env[protocol.S3_POST_MODE] = protocol.MATCHED_WRAPS
    require(all(isinstance(x, str) for x in env.values()), f"{name}: non-string switch")
    with patch.dict(os.environ, env, clear=True):
        sw = flags.snapshot()
        require(sw["NIMG_REV_FIXED_IMPORT"] and sw["NIMG_REV_FIXED_AXON"] and
                not sw["NIMG_REV_TIMESTEP_RESUME"] and sw["NIMG_REV_HH_CELSIUS"] == 15, name)
        require(sw["soma_threshold_mV"] == -20 and sw["axon_threshold_mV"] == 0, name)
        if program != "network":
            require(sw["NIMG_REV_PAIR_PYRAMIDAL_PRE"] == protocol.PAIR_PYRAMIDAL_PRE and
                    sw["NIMG_REV_PAIR_SYN_WEIGHT_SCALE"] == flags.CALIBRATED_BASAL_WEIGHT_SCALE,
                    f"{name}: inconsistent pair roles or reference conductances")
            expected = ARM_THRESHOLDS.get(name, "0,0") if program == "static" else "0,0"
            require(env["NIMG_REV_PAIR_RELEASE_THRESHOLD_MV"] == expected and
                    sw["NIMG_REV_PAIR_RELEASE_THRESHOLD_MV"] == tuple(map(float, expected.split(","))),
                    f"{name}: threshold override is not a declared control")
            require(sw["NIMG_REV_PAIR_OUTPUT_AT_LAST_NODE"] and sw["NIMG_REV_PAIR_MYELIN_FROM_MORPH"]
                    and sw["NIMG_REV_PAIR_PSP_AT_SOMA"] and sw["NIMG_REV_PAIR_SYN_SITE"] == "basal",
                    f"{name}: recording or synapse location")
            require(arm["conn"] == "ALL" or set(arm["conn"].split(",")) <= CONNECTIONS, name)
            if program == "static":
                for ct, maximum in protocol.FULL_WRAPS.items():
                    key = f"{ct}_wraps"
                    if key in arm:
                        levels = list(map(int, arm[key].split(",")))
                        require(levels == sorted(set(levels)) and 2 <= min(levels) <= max(levels) <= maximum, name)
            else:
                require(sw["NIMG_REV_S4_SKIP_MYELIN_IN_PSP_WINDOW"], f"No hold: {name}")
                if "S4_PHASE_DURATION_OVERRIDE" in env:
                    v = list(map(float, env["S4_PHASE_DURATION_OVERRIDE"].split(",")))
                    require(len(v) == 5 and min(v) > 0 and math.isclose(sum(v), 1), f"Invalid phases: {name}")
        else:
            require(env["NIMG_REV_NET_RELEASE_THRESHOLD_MV"] == "0" and
                    sw["NIMG_REV_NET_RELEASE_THRESHOLD_MV"] == 0 and
                    float(env["SECTION6_NETCON_HYSTERESIS_MV_OVERRIDE"]) == protocol.HYSTERESIS_MV, name)
            dynamic = name == "dynamic"
            require(dynamic == sw["NIMG_REV_S6_CONTINUOUS_WRAPS"] == (sw["NIMG_REV_MYELIN_HOLD"] is None),
                    f"Wrong state schedule: {name}")
            require(arm["ms"] == (25000 if dynamic else 5000), name)
            require(sw["NIMG_REV_S6_CENSUS"] == ("csds" if dynamic or name.startswith("G2") else "normal"), name)
            require(sw["NIMG_REV_SCHAFFER_TO_INT"] and sw["NIMG_REV_FIXED_REVERSAL"], name)
            require(float(env["SECTION6_NETCON_REFRAC_MS_OVERRIDE"]) == (3 if "refractory_3ms" in name else 2), name)
    return env


def check_design():
    data = configs()
    require(set(k for k in data["static"]["arms"] if k.startswith("threshold_")) == set(ARM_THRESHOLDS),
            "Unexpected threshold sensitivity design")
    input_dirs = set()
    for program, c in data.items():
        require((ROOT / "run" / c["script"]).is_file(), f"Missing {program} launcher")
        for name in c["arms"]:
            env = effective(program, name, c)
            input_dirs.add(env["NIMG_REV_ECS_DATA_DIR"])
            if program == "static":
                both = effective(program, name, c, bilateral=True)
                require(protocol.output_protocol(both) == protocol.BILATERAL_PROTOCOL
                        and both == {**env, protocol.S3_POST_MODE: protocol.MATCHED_WRAPS}, name)
            if program == "changing":
                require(env["NIMG_REV_PAIR_SYN_WEIGHT_SCALE"] == data["static"]["common"]["NIMG_REV_PAIR_SYN_WEIGHT_SCALE"],
                        f"Pair calibration mismatch: {name}")
        print(f"{program}: {len(c['arms'])} configurations")
    network = data["network"]["arms"]
    require(set(network) == set(protocol.NETWORK_TAGS) | {"dynamic"}, "Unknown or unrepresented network arm")
    require(len(set(protocol.NETWORK_TAGS.values())) == len(network)-1, "Overlapping output names")
    require(input_dirs == {f"data/periodic_x_v2/gap_{gap}nm" for gap in (20, 38)}, str(input_dirs))
    require(len({manifest.network_seed_for_repeat(i) for i in range(1, 9)}) == 8, "Repeated network seeds")
    require(len({manifest.schaffer_seed_for_repeat(i) for i in range(1, 9)}) == 8, "Repeated input seeds")


def check_geometry(folder, gap, *, smoke):
    """Input stages and checks use identical, provenance-checked geometry."""
    digest = hashlib.sha256()
    for layer in LAYER_FOLDER_BY_SHORT.values():
        values = []
        for rep in range(1, 9):
            f = Path(ecs_volume_json_path(str(folder), rep, layer))
            content = f.read_bytes()
            digest.update(content)
            x = json.loads(content)[layer]
            require(x["geometry"] == f"dense_gap{gap}nm", f"Wrong spacing: {f}")
            require(x.get("packing_version") == "periodic-x-v2", f"Pre-seam-fix geometry: {f}")
            require(x["ecs_fraction_bare"] == x["porosity_bare"], f"Wrong bare fraction: {f}")
            values.append(load_mech1_pair_from_single_run(str(folder), rep, layer, LAYER_FOLDER_BY_SHORT))
        require(math.isclose(sum(p for p, _ in values) / 8, 1, rel_tol=1e-10), f"Layer reference: {layer}")
    return digest.hexdigest()


def check_inputs(*, smoke):
    for section in PARTS.values():
        groups = protocol.morphology_paths(section)
        print(f"Section {section}: {sum(map(len, groups.values()))} active reconstructions verified")
    return {gap: check_geometry(ROOT / "data/periodic_x_v2" / f"gap_{gap}nm", gap, smoke=smoke)
            for gap in (20, 38)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Only check test inputs; cannot approve production")
    args = parser.parse_args()
    digest = check_sources()
    check_design()
    inputs = check_inputs(smoke=args.smoke)
    print("SMOKE INPUTS ONLY" if args.smoke else "Production inputs checked", digest, inputs)


if __name__ == "__main__":
    main()
