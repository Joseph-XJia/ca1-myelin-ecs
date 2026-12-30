"""s4_text_stats.py : per connection and phase, mean +- SEM over the 8 repeats of every numeric column that figure4_build.load_all returns
(final S4 batch: 15 C, 8 ms pairs, dense 20 nm geometry, dilution cap 0.6), and the Initial -> Degradation fold change of the main metrics.
Run from figures/S4 with S4_BASE_DIR and FIG_OUT_DIR set as for the panel pipeline.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "S4"))
import figure4_build as fb  # noqa: E402

MAIN = ["amplitude", "energy", "paired_max_amplitude", "total_energy", "paired_total_energy", "terminal_ap_peak_mv", "auc"]


def main():
    data = fb.load_all()
    first = next(iter(data.values()))
    print("columns:", ", ".join(first.columns))
    num = [c for c in first.columns if pd.api.types.is_numeric_dtype(first[c]) and c not in ("repeat", "repeat_index")]
    for short, df in data.items():
        print(f"\n===== {short} (n repeats {df['repeat'].nunique() if 'repeat' in df else '?'}) =====")
        g = df.groupby("phase")
        rows = []
        for col in num:
            cells = []
            for ph in fb.PHASES:
                if ph not in g.groups:
                    cells.append("   --   ")
                    continue
                x = pd.to_numeric(g.get_group(ph)[col], errors="coerce").dropna()
                cells.append(f"{x.mean():9.4g}+-{x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0:<8.3g}" if len(x) else "   --   ")
            rows.append(f"  {col:28s} " + " | ".join(cells))
        print("  " + " " * 28 + " | ".join(f"{p:^19s}" for p in fb.PHASES))
        print("\n".join(rows))
        for col in MAIN:
            if col in df.columns:
                a = pd.to_numeric(df[df.phase == "initial"][col], errors="coerce").mean()
                b = pd.to_numeric(df[df.phase == "degradation"][col], errors="coerce").mean()
                c = pd.to_numeric(df[df.phase == "recovery"][col], errors="coerce").mean()
                e = pd.to_numeric(df[df.phase == "final"][col], errors="coerce").mean()
                print(f"  fold Initial/Degradation {col}: {a / b if b else np.nan:.3f};  Final/Recovery: {e / c if c else np.nan:.3f}")


if __name__ == "__main__":
    main()
