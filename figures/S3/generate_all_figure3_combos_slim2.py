# -*- coding: utf-8 -*-

import os
import pandas as pd
import matplotlib.pyplot as plt
import _tiff_export_patch
import _fixed_height_patch  # noqa: F401

from figure3b_combo_epsp import plot_combo, CSV_PATH, METRIC_COL
from s3_paired_stats import METRICS

OUT_DIR = os.environ.get('FIG_OUT_DIR', 'figures_out')
# A tighter crop accommodates the external legend; the slightly wider axes
# retain the original final width at the fixed row height without scaling text.
FIGSIZE = (1.875, 2.5 * 5.0 / 6.0)
HEIGHT_RATIOS = (0.854, 1.48)
HSPACE = 0.60

EPSP_STYLE = {
    ('pyramidal', 'pyramidal'):   {'color': '#4472C4', 'label': 'P-P (EPSP)'},
    ('pyramidal', 'interneuron'): {'color': '#F39C12', 'label': 'P-I (EPSP)'},
}
IPSP_STYLE = {
    ('interneuron', 'pyramidal'):   {'color': '#9C27B0', 'label': 'I-P (IPSP)'},
    ('interneuron', 'interneuron'): {'color': '#E74C3C', 'label': 'I-I (IPSP)'},
}

# (panel_tag, metric_col, metric_label, file_tag)
PANEL_SPECS = [
    ('(b)',  METRIC_COL,                'Conduction Velocity (m/s)',               'b'),
    ('(c)',  'terminal_ap_peak',        'Terminal AP Peak (mV)',                  'c_terminal_ap_peak'),
    ('(d)',  'ap_safety_factor',        'AP Conduction Safety Factor',            'd_ap_safety_factor'),
    ('(f)',  'single_psp_amplitude',    'Single PSP Amplitude (mV)',              'f_single_psp_amplitude'),
    # Shape metrics require psp_present and |amplitude| > 0.1 mV. Release
    # alone does not imply a measurable response (notably the L2 IPSPs).
    ('(g1)', 'rise_time_gated',               'PSP Rise Time (ms)',                     'g1_rise_time'),
    ('(g2)', 'decay_time_gated',              'PSP Decay Time (ms)',                    'g2_decay_time'),
    ('(h)',  'phase_delay_gated',             'PSP Phase Delay (ms)',                   'h_phase_delay'),
    ('(i1)', 'psp_total_energy_gated',        'PSP Total Energy (mV\u00b2\u00b7ms)',    'i1_psp_total_energy'),
    ('(i2)', 'psp_area_under_curve_gated',    'PSP Area Under Curve (mV\u00b7ms)',      'i2_psp_area_under_curve'),
    # No temporal summation panels: the final 15 °C analysis uses the first pulse only.
    ('(k)',  'max_dv_dt_gated',               'Max Rise Rate (mV/ms)',                  'k_max_dv_dt'),
    ('(l)',  'psp_variability_index_gated',   'PSP Variability Index',                  'l_psp_variability_index'),
]


def main():
    df = pd.read_csv(CSV_PATH, float_precision='round_trip')

    for panel_tag, metric_col, metric_label, file_tag in PANEL_SPECS:
        if os.environ.get('FIG3_JOURNAL_ONLY') == '1' and not (metric_col in METRICS and METRICS[metric_col][1]):
            continue
        if metric_col not in df.columns:
            print(f'[skip] column not found: {metric_col}')
            continue

        for pre_type, conn_style, psp_name in [('pyramidal', EPSP_STYLE, 'EPSP'),
                                                  ('interneuron', IPSP_STYLE, 'IPSP')]:
            print(f'\n=== {panel_tag} {metric_col} [{psp_name}] (SLIM2) ===')
            try:
                fig, info = plot_combo(df, pre_type, conn_style, metric_col, metric_label, panel_tag,
                                        figsize=FIGSIZE, rho_p_in_legend=True,
                                        height_ratios=HEIGHT_RATIOS, hspace=HSPACE)
            except Exception as e:
                print(f'[FAILED] {panel_tag} {metric_col} [{psp_name}]: {e}')
                continue
            png_path = os.path.join(OUT_DIR, f'Figure3{file_tag}_combo_{psp_name}_SLIM2.png')
            svg_path = os.path.join(OUT_DIR, f'Figure3{file_tag}_combo_{psp_name}_SLIM2.svg')
            fig.savefig(png_path, dpi=400, bbox_inches='tight', pad_inches=0.02, facecolor='white')
            fig.savefig(svg_path, bbox_inches='tight', pad_inches=0.02, facecolor='white')
            plt.close(fig)
            print('Saved:', png_path)


if __name__ == '__main__':
    main()
