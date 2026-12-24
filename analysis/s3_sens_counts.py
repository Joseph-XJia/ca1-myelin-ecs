"""s3_sens_counts.py ROOT [ROOT ...] : per-wrap transmission counts (successes / repeats) and mean single PSP (mV, failures as 0)
for P-P, P-I, I-P and I-I in S3 roots (relative to runs/), plus the range of the terminal AP peak over repeats.  Read-only; same
metrics.pkl fields as s3_sens_table.py (Supplementary Table 2).
"""
import glob
import os
import pickle
import re
import sys

RUNS = os.environ.get("RESULTS", "results")
PEAK_KEYS = None


def collect(root):
    global PEAK_KEYS
    tab = {}
    for f in glob.glob(os.path.join(RUNS, root, "*", "myelin_wraps_gradient", "layer_*", "repeat_*", "metrics.pkl")):
        m = re.search(r"layer_(\d+)_([a-z])_([a-z]).*repeat_(\d+)", f)
        if not m:
            continue
        try:
            d = pickle.load(open(f, "rb"))
        except Exception:
            continue
        if PEAK_KEYS is None:
            PEAK_KEYS = [k for k in d if "peak" in k.lower() and ("terminal" in k.lower() or "term" in k.lower())]
            print("terminal-peak fields:", PEAK_KEYS)
        ok = str(d.get("synaptic_transmission_success")).lower() in ("true", "1", "1.0")
        psp = d.get("single_psp_amplitude")
        peak = d.get(PEAK_KEYS[0]) if PEAK_KEYS else None
        tab.setdefault((f"{m.group(2).upper()}-{m.group(3).upper()}", int(m.group(1))), {})[int(m.group(4))] = (ok, psp, peak)
    return tab


def main():
    for root in sys.argv[1:]:
        t = collect(root)
        print(f"== {root}")
        if not t:
            print("   no results")
            continue
        for conn in ("P-P", "P-I", "I-P", "I-I"):
            ws = sorted(w for (c, w) in t if c == conn)
            if not ws:
                continue
            cells = []
            for w in ws:
                v = t[(conn, w)]
                n_ok = sum(1 for x in v.values() if x[0])
                ps = [x[1] for x in v.values() if x[1] is not None]
                pk = [x[2] for x in v.values() if isinstance(x[2], (int, float))]
                s = f"{w}:{n_ok}/{len(v)} {sum(ps) / len(ps):.2f}" if ps else f"{w}:{n_ok}/{len(v)} -"
                if pk and conn in ("P-P", "I-P") and w <= 6:
                    s += f" [{min(pk):.1f},{max(pk):.1f}]"
                cells.append(s)
            print(f"   {conn}: " + " | ".join(cells))


if __name__ == "__main__":
    main()
