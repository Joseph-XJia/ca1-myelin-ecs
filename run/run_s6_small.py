# -*- coding: utf-8 -*-
"""Launch one repeat of Section_6 exactly as the production scheduler does
(_s6_tf35_lowpoisson_25s_formal_scheduler.py), optionally with a small network / short duration.

    python run/run_s6_small.py --repeat 1 --cells 40 --ms 1000 --tag s6smoke

Extra environment (switches) is passed with --env KEY=VALUE (repeatable).
Results: <out-root>/<tag>/sim_run_<r>_csds/ ; log next to it.  Idempotent: a finished repeat
(run_done.json) is skipped and a second launch of a running repeat is refused (lock file).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from preflight import require_request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--repeat", type=int, default=1)
ap.add_argument("--cells", type=int, default=200)
ap.add_argument("--ms", type=int, default=25000)
ap.add_argument("--tag", default="s6smoke")
ap.add_argument("--out-root", default=os.path.join(HERE, "out", "runs"))
ap.add_argument("--env", action="append", default=[])
args = ap.parse_args()

root = os.path.join(args.out_root, args.tag)
require_request(root, args.env)
os.makedirs(root, exist_ok=True)

env = os.environ.copy()
env.update({
    "SECTION6_TOTAL_TIME_OVERRIDE": str(args.ms),
    "SECTION6_NUM_NEURONS_OVERRIDE": str(args.cells),
    "SECTION6_NUM_REPEATS_OVERRIDE": "8",
    "SECTION6_ONLY_REPEAT_INDICES_OVERRIDE": str(args.repeat - 1),
    "S6_RESUME_RESULTS_DIR": root,
    "RECURRENT_SCALE_INT2PYR": "1.0",
    "SECTION6_NETCON_REFRAC_MS_OVERRIDE": "2.0",
    "S6_SKIP_METRICS": "1",
    "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg",
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
})
for kv in args.env:
    k, v = kv.split("=", 1)
    env[k] = v

# NIMG_REV_S6_CENSUS=normal (static networks of Section 5 run with this program) names the directory sim_run_<r>_normal
_census = (env.get("NIMG_REV_S6_CENSUS", "csds").strip().lower() or "csds")
run_dir = os.path.join(root, f"sim_run_{args.repeat}_{_census}")
if os.path.exists(os.path.join(run_dir, "run_done.json")):
    print(f"already completed: {run_dir}")
    sys.exit(0)

lock = os.path.join(root, f"repeat{args.repeat:02d}.lock")


def _take_lock():
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
    os.close(fd)


try:
    _take_lock()
except FileExistsError:
    stale = False
    if os.name == "posix":  # a lock left behind by a killed launch: its pid no longer exists
        try:
            pid = int(open(lock, "r").read().split()[0])
            stale = not os.path.exists(f"/proc/{pid}")
        except Exception:
            stale = False
    if not stale:
        print(f"another launch holds {lock}; not starting a second one")
        sys.exit(3)
    print(f"removing stale lock {lock}")
    os.remove(lock)
    try:
        _take_lock()
    except FileExistsError:
        print(f"another launch took {lock} first; not starting a second one")
        sys.exit(3)

log = os.path.join(root, f"repeat{args.repeat:02d}.log")
if os.path.exists(log):  # never overwrite the log of an earlier launch (a relaunch resumes)
    log = os.path.join(root, f"repeat{args.repeat:02d}_{time.strftime('%Y%m%d_%H%M%S')}.log")
t0 = time.time()
with open(log, "w", encoding="utf-8", errors="replace") as fh:
    ret = subprocess.call([sys.executable, "-u", os.path.join(REPO, "Section_6", "Section_6_Simulation.py")],
                          cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
dt = time.time() - t0
try:
    os.remove(lock)
except OSError:
    pass
done = os.path.exists(os.path.join(run_dir, "run_done.json"))
print(f"exit={ret} wall={dt:.1f}s completed={done} log={log}")
print(f"run_dir={run_dir}")
sys.exit(0 if (ret == 0 and done) else 1)
