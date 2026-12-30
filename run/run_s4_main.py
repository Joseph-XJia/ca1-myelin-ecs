# -*- coding: utf-8 -*-
"""Run Section_4 through its own entry point (Section_4_Simulation.py: main -> run_single_simulation),
restricted to a few connection types / repeats.  This is the production path, with the figures, the
spatial heat map, the exports and the per-repeat manifest (``--light``: the section's light mode,
without membrane currents and figures).

    python run/run_s4_main.py --tag e2e --conn P-P,I-I --repeats 0

Results: <out-root>/<tag>/<pre>_to_<post>/repeat_<r>/ ; log <out-root>/<tag>/main.log.
Safe to call twice: one launch per tag at a time (lock file); finished repeats are skipped by the
section's own resume logic (run_done.json).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from preflight import require_request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--out-root", default=os.path.join(HERE, "out", "s4_main"))
ap.add_argument("--conn", default="ALL", help="ALL or comma separated P-P,P-I,I-P,I-I")
ap.add_argument("--repeats", default=None, help="comma separated 0-based repeat indices (default: all 8)")
ap.add_argument("--light", action="store_true", help="S4_LIGHTWEIGHT_SWEEP=1")
ap.add_argument("--env", action="append", default=[])
args = ap.parse_args()

root = os.path.join(os.path.abspath(args.out_root), args.tag)
require_request(root, args.env)
os.makedirs(root, exist_ok=True)
env = os.environ.copy()
env.update({"S4_RESUME_RESULTS_DIR": root, "S4_DEBUG_CONNECTION_OVERRIDE": args.conn,
            "S4_LIGHTWEIGHT_SWEEP": "1" if args.light else "0",
            "S4_DEBUG_LOG_PATH": os.path.join(root, "debug.log"),
            "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})
if args.repeats:
    env["S4_ONLY_REPEAT_INDICES_OVERRIDE"] = args.repeats
for kv in args.env:
    k, v = kv.split("=", 1)
    env[k] = v

lock = os.path.join(root, "launch.lock")
try:
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
except FileExistsError:
    stale = False
    if os.name == "posix":
        try:
            stale = not os.path.exists(f"/proc/{int(open(lock).read().split()[0])}")
        except Exception:
            stale = False
    if not stale:
        print(f"another launch holds {lock}; not starting a second one")
        sys.exit(3)
    os.remove(lock)
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
os.write(fd, f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
os.close(fd)

log = os.path.join(root, "main.log")
if os.path.exists(log):
    log = os.path.join(root, f"main_{time.strftime('%Y%m%d_%H%M%S')}.log")
t0 = time.time()
try:
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        ret = subprocess.call([sys.executable, "-u", os.path.join(REPO, "Section_4", "Section_4_Simulation.py")],
                              cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
finally:
    try:
        os.remove(lock)
    except OSError:
        pass
dt = time.time() - t0

done = sorted(glob.glob(os.path.join(root, "*_to_*", "repeat_*", "run_done.json")))
manifests = sorted(glob.glob(os.path.join(root, "*_to_*", "repeat_*", "rev_manifest.json")))
files = [(os.path.relpath(os.path.join(d, f), root), os.path.getsize(os.path.join(d, f)))
         for d, _, fs in os.walk(root) for f in fs]
errors = warnings = 0
try:
    with open(log, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            errors += " - ERROR - " in line
            warnings += " - WARNING - " in line
except OSError:
    errors = warnings = None
summary = dict(exit=ret, wall_s=round(dt, 1), repeats_done=len(done), manifests=len(manifests), files=len(files),
               size_mb=round(sum(s for _, s in files) / 1e6, 1),
               largest=[[f, round(s / 1e6, 1)] for f, s in sorted(files, key=lambda x: -x[1])[:8]],
               error_lines_in_log=errors, warning_lines_in_log=warnings, log=log, root=root)
with open(os.path.join(root, "launch_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=1)
print(json.dumps(summary))
sys.exit(0 if ret == 0 else 1)
