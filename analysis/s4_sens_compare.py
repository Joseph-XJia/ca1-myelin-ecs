"""s4_sens_compare.py ROOT [ROOT ...] : runs run/summarize_s4.py on each S4 result root (absolute paths) and averages, per root,
connection and phase, the batch means of the single PSP amplitude (failed release = 0), the paired maximum and the last-node peak, so that
the final batch and its numerical / geometric variants can be read side by side.
"""
import os
import re
import subprocess
import sys
from collections import defaultdict
from statistics import mean

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
PHASES = ["initial", "degradation", "minimum", "recovery", "final"]
ROW = re.compile(r"^\s+(initial|degradation|minimum|recovery|final)\s+\[([\d.]+)\]\s*\|\s*(\d+)/(\d+)\s+(\d+)/(\d+)\s*\|"
                 r"\s*([-\d.]+|-)\s*(?:\+-\s*[-\d.]+)?\s*\(\d+\)\s*\|\s*([-\d.]+)\+-\s*[-\d.]+\s*\|.*\|\s*([-\d.]+)\+-\s*[-\d.]+\s*\|"
                 r"\s*([-\d.]+)\+-")


def summarise(root):
    out = subprocess.run([PY, "run/summarize_s4.py", root], cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, check=True).stdout
    acc = defaultdict(lambda: defaultdict(list))
    conn = None
    for line in out.splitlines():
        m = re.match(r"^-- (P-P|P-I|I-P|I-I):", line)
        if m:
            conn = m.group(1)
            continue
        f = line.split("|")
        head = re.match(r"^\s+(initial|degradation|minimum|recovery|final)\s+\[([\d.]+)\]", f[0])
        if head and conn and len(f) >= 7:
            num = [re.search(r"-?\d+(\.\d+)?", x) for x in f]
            rel = re.match(r"\s*(\d+)/(\d+)", f[1])
            ph = head.group(1)
            acc[(conn, ph)]["wraps"].append(float(head.group(2)))
            acc[(conn, ph)]["psp"].append(float(num[3].group(0)))
            acc[(conn, ph)]["paired"].append(float(num[5].group(0)))
            acc[(conn, ph)]["node"].append(float(num[6].group(0)))
            acc[(conn, ph)]["release"].append(int(rel.group(1)) / max(1, int(rel.group(2))))
    if not acc:
        raise ValueError(f"No comparable S4 measurements under {root}")
    return acc


def main():
    for root in sys.argv[1:]:
        acc = summarise(root)
        nb = max((len(v["psp"]) for v in acc.values()), default=0)
        print(f"\n### {root.rstrip('/').split('/')[-1]}  ({nb} batches)")
        print("conn  " + " | ".join(f"{p:^27s}" for p in PHASES))
        for conn in ("P-P", "P-I", "I-P", "I-I"):
            cells = []
            for ph in PHASES:
                v = acc.get((conn, ph))
                if not v:
                    cells.append(" " * 27)
                    continue
                cells.append(f"{mean(v['wraps']):4.1f}w {mean(v['psp']):5.2f}/{mean(v['paired']):5.2f} {mean(v['node']):6.1f} "
                             f"{100 * mean(v['release']):3.0f}%")
            print(f"{conn}  " + " | ".join(cells))
    print("\ncell = wraps, single PSP / paired max (mV), last-node peak (mV), release")


if __name__ == "__main__":
    main()
