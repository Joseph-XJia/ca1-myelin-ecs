"""s3_text_stats.py MERGED_CSV : the numbers the Section 3 text needs, from the merged S3 table of the final batch (15 C, dense 20 nm
geometry, dilution cap 0.6; 8 repeats per condition), in the conventions of the submitted figure scripts:
  - per connection and wrap count: transmission success (Wilson 95 % CI), AP propagation, conduction velocity, terminal AP peak, single PSP
    amplitude (all trials and successful trials), mean +- SEM;
  - Spearman rho of CV, terminal AP and PSP against wrap count (all trials);
  - MY- = the lowest wrap count with 100 % transmission in every repeat, MY+ = the highest wrap count tested.
    Use the same matched-repeat comparisons as the figure builder.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures" / "S3"))
from s3_paired_stats import compare, prepare_metrics

ABBR = {"pyramidal_to_pyramidal": "P-P", "pyramidal_to_interneuron": "P-I", "interneuron_to_pyramidal": "I-P",
        "interneuron_to_interneuron": "I-I"}
SUPP = ["psp_variability_index_gated", "psp_total_energy_gated", "rise_time_gated", "decay_time_gated",
        "max_dv_dt_gated", "half_width_gated", "psp_time_to_peak_gated"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def ms(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0:
        return "   --   "
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return f"{x.mean():7.3f} +- {se:5.3f} (n {len(x)})"


def main():
    d = prepare_metrics(pd.read_csv(sys.argv[1], low_memory=False))
    if len(d) != 272 or d.duplicated(["connection_type", "myelin_layers", "repeat"]).any():
        raise ValueError("Incomplete or duplicated S3 design")
    d["succ"] = d["synaptic_transmission_success"].astype(str).str.lower().isin(["true", "1", "1.0"])
    d["prop"] = d["ap_propagation_success"].astype(str).str.lower().isin(["true", "1", "1.0"])
    for conn in ABBR:
        g = d[d.connection_type == conn]
        print(f"\n===== {ABBR[conn]} =====")
        print("wraps  success  (Wilson 95% CI)   AP prop  CV (m/s)                   terminal AP peak (mV)      PSP all (mV)               PSP successful (mV)")
        for w, gw in g.groupby("myelin_layers"):
            k, n = int(gw.succ.sum()), len(gw)
            lo, hi = wilson(k, n)
            print(f"{w:5d}  {k}/{n} {100*k/n:5.1f}% ({100*lo:4.1f}-{100*hi:5.1f})  {int(gw.prop.sum())}/{n}  "
                  f"{ms(gw.conduction_velocity)}  {ms(gw.terminal_ap_peak)}  {ms(gw.single_psp_amplitude)}  "
                  f"{ms(gw.single_psp_amplitude[gw.succ])}")
        for col in ["conduction_velocity", "terminal_ap_peak", "single_psp_amplitude"]:
            x = pd.to_numeric(g[col], errors="coerce")
            ok = x.notna()
            rho, p = stats.spearmanr(g.myelin_layers[ok], x[ok])
            print(f"Spearman {col} vs wraps: rho {rho:.3f}, p {p:.2g}, n {ok.sum()}")
        full = g.groupby("myelin_layers").succ.all()
        lo_w = int(full[full].index.min()) if full.any() else None
        hi_w = int(g.myelin_layers.max())
        print(f"MY- = lowest wraps with 100 % success in all repeats: {lo_w}; MY+ = {hi_w}")
        if lo_w is None:
            continue
        for col in ["single_psp_amplitude", "conduction_velocity", "terminal_ap_peak"] + SUPP:
            result = compare(g, col)
            print(f"  {col:32s} MY- {result['mean_minus']:.4g} MY+ {result['mean_plus']:.4g} "
                  f"n={result['n_pairs']} {result['test_name']} p={result['p']:.3g}")


if __name__ == "__main__":
    main()
