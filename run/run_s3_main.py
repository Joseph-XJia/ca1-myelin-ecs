# -*- coding: utf-8 -*-
"""Run Section_3 through its own entry point (Section_3_Simulation.py: main -> simulate_myelin_gradient),
restricted to a few connection types / wrap counts / repeats.  This is the production path, with the
figures, the membrane-current heat map, the exports and the per-repeat manifest.

    python run/run_s3_main.py --tag e2e --conn P-P,I-P --pyr-layers 4,16 --int-layers 4,8 --repeats 0

Results: <out-root>/<tag>/myelin_wraps_gradient/layer_<N>_<conn>/repeat_<r>/ ; log <out-root>/<tag>/main.log.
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
ap.add_argument("--out-root", default=os.path.join(HERE, "out", "s3_main"))
ap.add_argument("--conn", default="ALL", help="ALL or comma separated P-P,P-I,I-P,I-I")
ap.add_argument("--pyr-layers", default=None, help="comma separated wrap counts of pyramidal presynaptic cells")
ap.add_argument("--int-layers", default=None, help="comma separated wrap counts of interneuron presynaptic cells")
ap.add_argument("--repeats", default=None, help="comma separated 0-based repeat indices (default: all 8)")
ap.add_argument("--env", action="append", default=[])
args = ap.parse_args()

root = os.path.join(os.path.abspath(args.out_root), args.tag)
require_request(root, args.env)
os.makedirs(root, exist_ok=True)
env = os.environ.copy()
env.update({"S3_RESUME_RESULTS_DIR": root, "S3_DEBUG_CONNECTION_OVERRIDE": args.conn,
            "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})
if args.pyr_layers:
    env["S3_MYELIN_LAYERS_PYRAMIDAL_OVERRIDE"] = args.pyr_layers
if args.int_layers:
    env["S3_MYELIN_LAYERS_INTERNEURON_OVERRIDE"] = args.int_layers
if args.repeats:
    env["S3_ONLY_REPEAT_INDICES_OVERRIDE"] = args.repeats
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
        ret = subprocess.call([sys.executable, "-u", os.path.join(REPO, "Section_3", "Section_3_Simulation.py")],
                              cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
finally:
    try:
        os.remove(lock)
    except OSError:
        pass
dt = time.time() - t0

done = sorted(glob.glob(os.path.join(root, "myelin_wraps_gradient", "layer_*", "repeat_*", "run_done.json")))
manifests = sorted(glob.glob(os.path.join(root, "myelin_wraps_gradient", "layer_*", "repeat_*", "rev_manifest.json")))
n_files = sum(len(files) for _, _, files in os.walk(root))
size = sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(root) for f in files)
errors = 0
try:
    with open(os.path.join(root, "simulation_log.log"), encoding="utf-8", errors="replace") as fh:
        errors = sum(1 for line in fh if " - ERROR - " in line)
except OSError:
    errors = None
summary = dict(exit=ret, wall_s=round(dt, 1), repeats_done=len(done), manifests=len(manifests), files=n_files,
               size_mb=round(size / 1e6, 1), error_lines_in_simulation_log=errors, log=log, root=root)
with open(os.path.join(root, "launch_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=1)
print(json.dumps(summary))
sys.exit(0 if ret == 0 else 1)
