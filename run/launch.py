"""Start a production run with the settings stored in configs/ (see README.md).

    python run/launch.py --list
    python run/launch.py static   ARM --repeat 1 --smoke --conn P-P,I-P --wraps 4,16 --out DIR
    python run/launch.py static   ARM --repeat 1 --bilateral --smoke --conn P-I --wraps 2,6,16 --out DIR
    python run/launch.py changing ARM --repeat 1 --smoke --conn P-P --out DIR
    python run/launch.py network  ARM --repeat 1 --smoke --cells 40 --ms 500 --out DIR
    Production requires --production, new geometry and the full design.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import preflight
from revcore import manifest, protocol

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = preflight.configs()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("program", nargs="?", choices=list(CONFIG)); ap.add_argument("arm", nargs="?")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--production", action="store_true")
    ap.add_argument("--test-proof", type=Path, help="passed.json from the matching end-to-end checks")
    ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--out", default="results")
    ap.add_argument("--conn"); ap.add_argument("--wraps", help="wrap counts instead of those of the arm")
    ap.add_argument("--bilateral", action="store_true",
                    help="Part 3 only: match both axons by relative wrap count in a separate result tree")
    ap.add_argument("--cells", type=int, default=500); ap.add_argument("--ms", type=int)
    a = ap.parse_args()
    if a.list or not a.program:
        for p, c in CONFIG.items():
            print(f"\n{p}: {c['description']}")
            for name, arm in c["arms"].items():
                print(f"  {name:26s} {arm.get('note', '')}")
        return 0
    c = CONFIG[a.program]
    if a.arm not in c["arms"]:
        ap.error(f"unknown arm {a.arm!r}; see --list")
    if not 1 <= a.repeat <= 8:
        ap.error("repeats run from 1 to 8")
    if not (a.production or a.smoke or a.dry_run):
        ap.error("select --smoke, --production, or --dry-run")
    if a.production and not a.dry_run and not a.test_proof:
        ap.error("production is locked until run/test_end_to_end.py has passed (--test-proof)")
    if not a.smoke and (a.conn or a.wraps or a.cells != 500 or a.ms is not None):
        ap.error("partial runs must be isolated with --smoke")
    if a.smoke and a.program == "network" and not (1 <= a.cells <= 80 and 0 < (a.ms or 0) <= 1000):
        ap.error("network smoke: set --cells 1..80 and --ms 1..1000")
    if a.conn and not set(a.conn.split(",")) <= preflight.CONNECTIONS:
        ap.error("unknown connection")
    if a.wraps and a.program != "static":
        ap.error("--wraps only applies to static pairs")
    if a.bilateral and a.program != "static":
        ap.error("--bilateral only applies to static pairs")
    if a.wraps and (not a.conn or any(not 2 <= int(k) <= (8 if "I-" in a.conn else 16)
                                     for k in a.wraps.split(","))):
        ap.error("supply --conn and valid presynaptic wrap counts")
    arm = c["arms"][a.arm]
    env = preflight.effective(a.program, a.arm, c, bilateral=a.bilateral)
    mode_name = "checks" if a.smoke else "production"
    batch, tag = (protocol.network_location(a.arm, a.repeat) if a.program == "network"
                  else (a.arm, f"prod_r{a.repeat-1}"))
    out = Path(a.out).resolve() / protocol.output_protocol(env) / mode_name / a.program / batch
    cmd = [sys.executable, os.path.join(ROOT, "run", c["script"]), "--out-root", str(out)]
    if a.program == "network":
        if a.conn:
            ap.error("--conn is only valid for a pair")
        cmd += ["--repeat", str(a.repeat), "--cells", str(a.cells), "--ms", str(a.ms or arm["ms"]), "--tag", tag]
    else:
        cmd += ["--repeats", str(a.repeat - 1), "--tag", tag, "--conn", a.conn or arm["conn"]]
        if a.program == "static":
            for flag, key in (("--pyr-layers", "pyramidal_wraps"), ("--int-layers", "interneuron_wraps")):
                if a.wraps or arm.get(key):
                    cmd += [flag, a.wraps or arm[key]]
        else:
            cmd += ["--light"]
    if not a.dry_run:
        preflight.check_design()
        version = preflight.check_sources()
        hashes = preflight.check_inputs(smoke=a.smoke)
        if a.production:
            preflight.require_tests(a.test_proof, version, hashes)
        env["NIMG_REV_RUN_KIND"] = mode_name
        env["NIMG_REV_ARM"] = a.arm
        env["NIMG_REV_CODE_DIGEST"] = version
        env["NIMG_REV_GEOMETRY_DIGEST"] = hashes[38 if a.arm == "gap_38nm" else 20]
        # An old run_done marker is never proof for a new run.
        (out / tag).mkdir(parents=True, exist_ok=False)
        (out / tag / "requested.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    for k, v in sorted(env.items()):
        cmd += ["--env", f"{k}={v}"]
    print(" ".join(cmd), flush=True)
    if a.dry_run:
        return 0
    clean = {k: v for k, v in os.environ.items() if not k.startswith(manifest.ENV_PREFIXES)}
    clean.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    rc = subprocess.call(cmd, cwd=ROOT, env=clean)
    if rc:
        return rc
    from verify_outputs import verify
    verify(out / tag, a.program, a.repeat, arm, a.conn, a.wraps, a.cells, a.ms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
