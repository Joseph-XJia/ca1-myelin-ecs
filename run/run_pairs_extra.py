"""Additional two-cell runs of Part 3: wrap counts next to the conduction boundary and other temperatures of the channel kinetics.

    python run/run_pairs_extra.py OUT_DIR [--workers N] [--kind check gaps warm]

check   baseline at 5, 6 and 16 wraps (P-P) and at 2 and 8 wraps (I-P): must give the values of the production runs
gaps    wrap counts next to the boundary that the production scan leaves out (7 wraps; 9-15 wraps with half the nodal sodium
        conductance; 2 wraps in the arms that conduct at 3)
warm    Hodgkin-Huxley rates at 10, 12, 18, 20, 22, 25, 30 and 37 degrees C, all wrap counts, P-P and I-P (Section 2.3, Appendix B.4)

Settings are those of `launch.py static --bilateral`; every condition runs in its own process, eight repeats each (1,376 runs in all, about
5 s per run on one core). Output: OUT_DIR/<name>/connection_summary.json and OUT_DIR/results.jsonl, one line per run with the transmission
success, the terminal peak, the potential at the soma and the half-width of the presynaptic action potential.
"""
import argparse
import json
import os
import subprocess as sp
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "run"), str(ROOT)]
import preflight as pf  # noqa: E402

CFG = pf.configs()["static"]
PP = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
IP = (2, 3, 4, 5, 6, 7, 8)


def tasks(kinds):
    t = [("check", "baseline", c, n, {}) for c, w in (("P-P", (5, 6, 16)), ("I-P", (2, 8))) for n in w]
    t += [("gaps", "baseline", c, 7, {}) for c in ("P-P", "P-I")]
    t += [("gaps", "axial_resistivity_100", c, 7, {}) for c in ("P-P", "P-I")]
    t += [("gaps", f"index_exponent_{e}", "P-P", 7, {}) for e in ("1.5", "2")]
    t += [("gaps", "sodium_x0.75", "P-P", 7, {})] + [("gaps", "sodium_x0.5", "P-P", n, {}) for n in (7, 9, 10, 11, 12, 13, 14, 15)]
    t += [("gaps", a, "P-P", 2, {}) for a in ("sodium_x1.25", "sodium_x1.5", "threshold_-38_-32", "threshold_-30_-24", "threshold_-20_-20", "threshold_-10_-10")]
    for c in (12, 18, 22, 10, 20, 25, 30, 37):
        t += [("warm", "baseline", k, n, {"NIMG_REV_HH_CELSIUS": str(c)}) for k, w in (("P-P", PP), ("I-P", IP)) for n in w]
    return [(*x, r) for x in t if x[0] in kinds for r in range(8)]


def half_width(folder):
    """Width of the first somatic action potential of the presynaptic cell at half of its height above the potential before the pulse."""
    import numpy as np
    with np.load(folder / "traces.npz") as z:
        t, v = z["t"], z["v_pre"]
    m = (t >= 50) & (t < 90)
    t, v, base = t[m], v[m], v[(t >= 45) & (t < 50)].mean()
    k = int(np.argmax(v))
    half = base + (v[k] - base) / 2
    i, j = k, k
    while i > 0 and v[i] > half:
        i -= 1
    while j < len(v) - 1 and v[j] > half:
        j += 1

    def cross(a, b):
        return t[a] + (half - v[a]) * (t[b] - t[a]) / (v[b] - v[a])
    return dict(peak=float(v[k]), base=float(base), half_width_ms=float(cross(j - 1, j) - cross(i, i + 1)) if 0 < i and j < len(v) - 1 else None)


def one(out, x):
    kind, arm, conn, n, extra, r = x
    env = {**pf.effective("static", arm, CFG, bilateral=True), **extra}
    name = "_".join([kind, arm, conn, f"L{n:02d}", f"r{r}"] + [f"T{v}" for v in extra.values()])
    folder = out / name
    f = folder / "connection_summary.json"
    t0 = time.time()
    if not f.exists():
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("NIMG_REV_", "S3_", "S4_", "SECTION"))}
        clean.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        cmd = [sys.executable, "run/run_s3_connection.py", "--conn", conn, "--layers", str(n), "--repeat", str(r), "--noise", "1", "--tag", name, "--out-root", str(out)]
        for k, v in sorted(env.items()):
            cmd += ["--env", f"{k}={v}"]
        p = sp.run(cmd, cwd=ROOT, env=clean, capture_output=True, text=True)
        if p.returncode or not f.exists():
            return dict(name=name, error=(p.stderr or p.stdout)[-600:])
    d = json.loads(f.read_text(encoding="utf-8"))
    w = folder / "spike.json"
    if not w.exists():
        w.write_text(json.dumps(half_width(folder)))
    s, sw = json.loads(w.read_text()), d["switches"]
    ok = d["status"] == "ok" and sw["NIMG_REV_HH_CELSIUS"] == float(env["NIMG_REV_HH_CELSIUS"]) and sw["soma_threshold_mV"] == -20 and sw["axon_threshold_mV"] == 0
    return dict(name=name, kind=kind, arm=arm, conn=conn, wraps=n, repeat=r + 1, celsius=float(env["NIMG_REV_HH_CELSIUS"]), ok=ok, success=d["synaptic_transmission_success"],
                terminal_mV=d["terminal_ap_peak"], amplitude=d["psp"]["amplitude"], velocity=d["conduction_velocity_m_s"], ap_peak=s["peak"], ap_half_width_ms=s["half_width_ms"],
                seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--kind", nargs="+", default=["check", "gaps", "warm"], choices=["check", "gaps", "warm"])
    ap.add_argument("--first", type=int, help="run only the first N conditions (test)")
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    todo = tasks(a.kind)[:a.first]
    print(len(todo), "runs,", a.workers, "at a time", flush=True)
    bad = 0
    with ThreadPoolExecutor(a.workers) as pool, (out / "results.jsonl").open("w") as log:
        for i, f in enumerate(as_completed([pool.submit(one, out, x) for x in todo]), 1):
            q = f.result()
            bad += "error" in q or not q.get("ok", False)
            log.write(json.dumps(q) + "\n")
            log.flush()
            if i % 50 == 0 or "error" in q:
                print(i, "done,", bad, "failed", q.get("error", ""), flush=True)
    print(len(todo), "runs,", bad, "failed")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
