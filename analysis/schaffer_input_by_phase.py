"""Schaffer input of the continuous networks (Part 6), regenerated from the seeds and counted by phase.

    python analysis/schaffer_input_by_phase.py RUNS PHASE_METRICS.csv OUT.csv

RUNS holds r1 ... r8, the eight 25 s runs; PHASE_METRICS.csv is written by figures/S6/s6c_compute.py. The input trains are not stored with a
run. They are NEURON NetStim generators driven by Random123 streams (seed 917300 + repeat, fibre index + 1), exactly as
install_schaffer_ecs_drive() in Section_6 creates them: one fibre per target, all pyramidal cells first, then the interneurons.

Output: one row per network and phase with the input rate per fibre (pyramidal cells, interneurons) and the distal pyramidal rate. The script
prints the comparison of the initial and final phases that Section 3.6 and Fig. 6i report: the difference in input, the difference in output
and the output per input spike.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from neuron import h
from scipy import stats

PHASES = {"initial": (200., 5000.), "degradation": (5000., 10000.), "minimum": (10000., 15000.), "recovery": (15000., 20000.), "final": (20000., 25000.)}
RATE_HZ, TOTAL_MS, START_MS = 5.0, 25000.0, 20.0


def trains(seed, n):
    """Spike times of n fibres (ms)."""
    keep, vec = [], []
    for i in range(n):
        ns = h.NetStim()
        ns.interval, ns.number, ns.start, ns.noise = 1000.0 / RATE_HZ, int(RATE_HZ * TOTAL_MS / 1000 * 3 + 50), START_MS, 1.0
        q = h.Random()
        q.Random123(seed, i + 1, 0)
        q.negexp(1)
        ns.noiseFromRandom(q)
        nc, v = h.NetCon(ns, None), h.Vector()
        nc.record(v)
        keep += [ns, q, nc]
        vec.append(v)
    h.finitialize(-65)
    h.CVode().solve(TOTAL_MS)
    return [np.array(v) for v in vec]


def rate(x, a, b):
    return sum(((y >= a) & (y < b)).sum() for y in x) / len(x) / (b - a) * 1000


def main(runs, metrics, out):
    h.load_file("stdrun.hoc")
    h.CVode().active(1)
    dummy = h.Section(name="empty")          # NEURON integrates only when a section exists  # noqa: F841
    pm = pd.read_csv(metrics).set_index(["repeat", "phase"])
    rows = []
    for r in range(1, 9):
        seed = 917300 + r
        manifest = next((Path(runs) / f"r{r}").glob("sim_run_*/run_manifest.json"))
        if str(seed) not in json.dumps(json.loads(manifest.read_text(encoding="utf-8"))):
            raise ValueError(f"{manifest}: input seed {seed} not found")
        n, k = (int(pm.loc[(r, "initial"), f"n_cells_{c}"]) for c in ("pyramidal", "interneuron"))
        t = trains(seed, n + k)
        rows += [dict(repeat=r, phase=p, input_pyramidal_hz=rate(t[:n], a, b), input_interneuron_hz=rate(t[n:], a, b), output_pyramidal_hz=pm.loc[(r, p), "rate_pyramidal"])
                 for p, (a, b) in PHASES.items()]
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    x = d.pivot(index="repeat", columns="phase")
    inp, res = x["input_pyramidal_hz"], x["output_pyramidal_hz"]
    di, do, g = inp["final"] - inp["initial"], res["final"] - res["initial"], res / inp
    print(f"final - initial, input  {di.mean():+.4f} Hz ({(di > 0).sum()}/8 higher)")
    print(f"final - initial, output {do.mean():+.4f} Hz ({(do > 0).sum()}/8 higher); correlation of the two differences r = {stats.pearsonr(di, do)[0]:.3f}")
    print(f"output per input spike: initial {g['initial'].mean():.4f}, final {g['final'].mean():.4f}, paired p = {stats.ttest_1samp(g['final'] - g['initial'], 0).pvalue:.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
