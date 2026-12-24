# -*- coding: utf-8 -*-
"""Run manifest: everything needed to say which code, switches and seeds produced a run."""
from __future__ import annotations

import datetime
import json
import os
import platform
import socket
import subprocess
import sys
from typing import Any, Dict, Optional

from . import flags

# ENABLE_SCHAFFER_ and PYR2INT_ added: _schaffer_env_override of Sections 5 and 6 reads them
ENV_PREFIXES = ("SECTION3_", "SECTION4_", "SECTION5_", "SECTION6_", "S3_", "S4_", "S5_", "S6_",
                "NIMG_REV_", "RECURRENT_", "SCHAFFER_", "ENABLE_SCHAFFER_", "PYR2INT_", "BALL_STICK_", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

# seeds: repeat r (1-based) -> base + r, identical for the four experimental groups
NETWORK_SEED_BASE = 180900
SCHAFFER_SEED_BASE = 917300


def network_seed_for_repeat(repeat_1based: int) -> int:
    v = os.environ.get("SECTION5_RANDOM_SEED_OVERRIDE") or os.environ.get("SECTION6_RANDOM_SEED_OVERRIDE")
    if v is not None and str(v).strip() != "":
        return int(v)
    base = int(os.environ.get("NIMG_REV_NETWORK_SEED_BASE", NETWORK_SEED_BASE))
    return base + int(repeat_1based)


def schaffer_seed_for_repeat(repeat_1based: int) -> int:
    v = (os.environ.get("SECTION5_SCHAFFER_ECS_SEED_OVERRIDE")
         or os.environ.get("SECTION6_SCHAFFER_ECS_SEED_OVERRIDE"))
    if v is not None and str(v).strip() != "":
        return int(v)
    base = int(os.environ.get("NIMG_REV_SCHAFFER_SEED_BASE", SCHAFFER_SEED_BASE))
    return base + int(repeat_1based)


def git_state(repo_root: str) -> Dict[str, Any]:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", repo_root, *args], capture_output=True, text=True,
                                  timeout=20).stdout.strip()
        except Exception:
            return ""
    commit = run("rev-parse", "HEAD")
    if not commit:
        # deployed copy without .git: the deploy script writes the commit to a file
        f = os.path.join(repo_root, "DEPLOYED_COMMIT.txt")
        if os.path.exists(f):
            try:
                return dict(commit=open(f, "r", encoding="utf-8").read().strip(), dirty=None, source="DEPLOYED_COMMIT.txt")
            except Exception:
                pass
        return dict(commit=None, dirty=None, source=None)
    return dict(commit=commit, dirty=bool(run("status", "--porcelain")), source="git")


def versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"python": sys.version.split()[0]}
    for name in ("neuron", "numpy", "scipy", "LFPy", "lfpykit", "pandas", "matplotlib"):
        try:
            mod = __import__(name)
            out[name] = str(getattr(mod, "__version__", None))
        except Exception:
            out[name] = None
    return out


def environment_overrides() -> Dict[str, str]:
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)}


def peak_rss_mb() -> Optional[float]:
    """Peak resident memory of this process in MB (None if it cannot be read)."""
    try:
        import resource  # POSIX
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(r) / (1024.0 if sys.platform != "darwin" else 1024.0 * 1024.0)
    except Exception:
        pass
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return float(getattr(mi, "peak_wset", mi.rss)) / (1024.0 * 1024.0)
    except Exception:
        return None


def _jsonable(o):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    return str(o)


def integrator_state() -> Dict[str, Any]:
    """Integration step and integrator of the NEURON session at the time of writing."""
    try:
        from neuron import h
        return dict(h_dt_ms=float(h.dt), h_secondorder=int(h.secondorder), h_celsius=float(h.celsius),
                    cvode_active=bool(h.CVode().active()))
    except Exception:
        return dict(h_dt_ms=None, h_secondorder=None, h_celsius=None, cvode_active=None)


def _switches() -> Dict[str, Any]:
    """flags.snapshot; since the flag readers raise on values they cannot interpret, and a manifest written at the
    end of a long run must not be lost to one of them (a switch that the run never read): the error is recorded instead."""
    try:
        return flags.snapshot()
    except Exception as exc:  # noqa: BLE001
        return {"snapshot_error": f"{type(exc).__name__}: {exc}"}


def write(path: str, repo_root: str, **fields) -> Dict[str, Any]:
    doc: Dict[str, Any] = dict(
        written_at=datetime.datetime.now().isoformat(timespec="seconds"),
        host=socket.gethostname(), platform=platform.platform(),
        git=git_state(repo_root), versions=versions(),
        switches=_switches(), environment=environment_overrides(),
        integrator=integrator_state(),
        peak_rss_mb=peak_rss_mb(),
    )
    doc.update(fields)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, default=_jsonable, ensure_ascii=False)
    os.replace(tmp, path)
    return doc
