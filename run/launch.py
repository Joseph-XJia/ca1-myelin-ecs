"""Start a production run with the settings stored in configs/ (see README.md).

    python run/launch.py --list
    python run/launch.py static   ARM --repeat 1-8 [--conn P-P,I-P] [--wraps 4,16] --out DIR
    python run/launch.py changing ARM --repeat 1-8 [--conn P-P] --out DIR
    python run/launch.py network  ARM --repeat 1-8 [--cells 500] [--ms 5000] --out DIR
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = {p: json.load(open(os.path.join(ROOT, "configs", f"{p}.json"), encoding="utf-8")) for p in ("static", "changing", "network")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("program", nargs="?", choices=list(CONFIG)); ap.add_argument("arm", nargs="?")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--out", default="results")
    ap.add_argument("--conn"); ap.add_argument("--wraps", help="wrap counts instead of those of the arm")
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
    arm = c["arms"][a.arm]; env = {k: v for k, v in {**c["common"], **arm.get("env", {})}.items() if k not in arm.get("unset", [])}; out = os.path.abspath(os.path.join(a.out, a.program, a.arm))
    cmd = [sys.executable, os.path.join(ROOT, "run", c["script"]), "--out-root", out]
    if a.program == "network":
        cmd += ["--repeat", str(a.repeat), "--cells", str(a.cells), "--ms", str(a.ms or arm["ms"]), "--tag", f"r{a.repeat}"]
    else:
        cmd += ["--repeats", str(a.repeat - 1), "--tag", f"r{a.repeat}", "--conn", a.conn or arm["conn"]]
        if a.program == "static":
            for flag, key in (("--pyr-layers", "pyramidal_wraps"), ("--int-layers", "interneuron_wraps")):
                if a.wraps or arm.get(key):
                    cmd += [flag, a.wraps or arm[key]]
        else:
            cmd += ["--light"]
    for k, v in sorted(env.items()):
        cmd += ["--env", f"{k}={v}"]
    print(" ".join(cmd), flush=True)
    if a.dry_run:
        return 0
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
