""" Supplementary Fig 8 panels at another width.  Placed in figures/S5 of a copy of the code.

    python supp8_panels.py ae RATES_CSV OUT_DIR       (S8_PANEL_WIDTH_IN: canvas width of the two-plot panels, default 4.1)
    python supp8_panels.py g  INPUT_ROOT OUT_DIR WIDTH

ae: panels a, b, d, e, f of the 211-run package (old letters) redrawn by static_sensitivity.draw from its inventory_rates.csv,
exactly as static_sensitivity.main draws them (no spike trains read).  g: the counting-window panel, drawn by
lfp_curve_group_panels.plot_r_threshold_robustness from the 32 main runs, in its own process so that the rcParams of the other
panels do not reach it.
"""
import sys
from pathlib import Path

mode = sys.argv[1]
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

if mode == "ae":
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import static_sensitivity as ss

    df = pd.read_csv(sys.argv[2])
    n = df.groupby(["arm", "cell_type"]).repeat.nunique()
    complete = sorted(k for k in df.arm.unique() if all(n[k, ct] == 8 for ct in ss.TYPES))
    wide = df.set_index(["arm", "cell_type", "repeat"]).sort_index()

    def value(arm, w=3):
        if arm not in complete:
            raise ValueError(f"incomplete arm {arm}")
        return np.vstack([wide.loc[(arm, ct), f"hz_{w}ms"].reindex(ss.REPEATS) for ct in ss.TYPES])

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 8,
                         "axes.labelweight": "bold", "axes.titleweight": "bold", "svg.fonttype": "none"})
    hz = "Rate (Hz/cell)"
    stack = lambda arms: np.stack([value(a) for a in arms], axis=-1)
    ss.draw(out, "SuppFig8a_refractory", stack([ss.RA, "sens_refrac3", *ss.MATCHED]),
            ["2 ms +", "3 ms +", "2 ms \u2212", "3 ms \u2212"], hz)
    parts = []
    for ref, var in ((ss.RA, "sens_refrac3"), tuple(ss.MATCHED)):
        parts.extend((value(ref, 3) - value(ref, 2), value(var, 3) - value(ref, 3)))
    ss.draw(out, "SuppFig8b_refractory_decomposition", np.stack(parts, axis=-1),
            ["Count +", "Trans. +", "Count \u2212", "Trans. \u2212"], "\u0394 rate (Hz/cell)", 0)
    ss.draw(out, "SuppFig8d_pyr_to_int", stack(["sens_p2ix0.25", "sens_p2ix0.5", "sens_p2ix0.75", ss.RA]),
            ["0.25\u00d7", "0.5\u00d7", "0.75\u00d7", "1\u00d7"], hz)
    ss.draw(out, "SuppFig8e_int_to_pyr", stack([ss.RA, "sens_i2p1p5", "pos_inhx2"]), ["1\u00d7", "1.5\u00d7", "2\u00d7"], hz)
    ss.draw(out, "SuppFig8f_full_morphology_dose", stack(["normal_low", *ss.DOSE, ss.RA]),
            ["Low", "3/2", "4/2", "5/3", "6/3", "High"], hz)
    print(f"ae: width {ss.PANEL_W_IN} in, {len(complete)} complete arms")
elif mode == "g":
    import lfp_curve_group_panels as lcp
    lcp.plot_r_threshold_robustness(sys.argv[2], str(out / "SuppFig8g_counting_window"), fig_w=float(sys.argv[4]))
    print(f"g: width {sys.argv[4]} in")
else:
    raise SystemExit("mode ae or g")
