# -*- coding: utf-8 -*-
"""Linear-radius versions of the Supplementary Fig 4 radar panels that generate_figure4_supplementary_panels.py draws on a log radius.
The submitted caption says 'All axes use a linear radial scale'; initial slope and kurtosis are linear in both versions and are not redrawn.
Same data, statistics and style; only log_scale=False.  Output: Figure4<out_tag>_linear.png/.svg/.tiff in OUT_DIR.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from figure4_build import load_all  # noqa: E402
from figure4_radar_grouped import plot_panel_radar_grouped  # noqa: E402
from generate_figure4_supplementary_panels import GROUP_A_COLS, METRICS, SIGNED_METRICS  # noqa: E402

SUPP4_LOG_METRICS = ("time_to_peak", "rise_time", "psp_rise_time_10_90", "auc", "paired_summation", "decay_time",
                     "total_auc", "symmetry_index")

if __name__ == "__main__":
    data = load_all()
    for metric_col, ylabel, title_prefix, out_tag, _ in METRICS:
        if metric_col not in SUPP4_LOG_METRICS or metric_col in SIGNED_METRICS:
            continue
        plot_panel_radar_grouped(data, metric_col, ylabel, f"{title_prefix} vs Phase (4 connection types)", out_tag + "_linear",
                                 figsize=(3.0, 3.0), log_scale=False,
                                 sig_phases=None if metric_col in GROUP_A_COLS else ("degradation", "final"),
                                 mask_phases=("minimum",) if metric_col == "rise_time" else None)
