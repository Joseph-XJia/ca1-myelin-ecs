# -*- coding: utf-8 -*-
"""Dense-geometry S2 table with the channel widths measured along the medial axis of the pore space, replacing the
per-pixel widths of geometry_metrics in width_cv, width_p10_nm, width_p90_nm and constrictivity (= (P10/P90)^2); all other columns
unchanged. The medial-axis widths are produced by Section_2/s2_metrics32.py from the same trimmed masks.

    python figures/S2/apply_skel_widths.py 20      (or 38)
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

REV = Path(__file__).resolve().parents[2]
SKEL = Path(os.environ.get("S2_RESULTS", REV / "results/homogenisation"))

gap = int(sys.argv[1])
src = REV / "figures_data" / "s2_homog_dense" / f"homogenization_results_dense{gap}_full.csv"
dst = src.with_name(f"homogenization_results_dense{gap}_skel.csv")
t = pd.read_csv(src, encoding="utf-8-sig")
for i, row in t.iterrows():
    s = json.loads((SKEL / f"geom_dense{gap}_{int(row['repeat'])}_{row['sublayer']}.json").read_text())
    if (s["packing_version"], s["gap_nm"], s["repeat"], s["layer"]) != ("periodic-x-v2", gap, row["repeat"], row["sublayer"]):
        raise ValueError(f"Geometry key mismatch: {row['file']}")
    for tag, cond in (("myelin", "MYplus_medial"), ("bare", "MYminus_medial")):
        assert abs(s[cond]["alpha"] - row[f"alpha_{tag}"]) < 1e-9, (row["file"], tag, s[cond]["alpha"], row[f"alpha_{tag}"])
        t.loc[i, f"width_p10_nm_{tag}"] = s[cond]["p10_nm"]
        t.loc[i, f"width_p90_nm_{tag}"] = s[cond]["p90_nm"]
        t.loc[i, f"width_cv_{tag}"] = s[cond]["cv"]
        t.loc[i, f"constrictivity_{tag}"] = s[cond]["constrictivity"]
t.to_csv(dst, index=False, encoding="utf-8-sig")
print(f"wrote {dst} ({len(t)} rows)")
