# -*- coding: utf-8 -*-

import os
import pandas as pd

from figure3b_combo_epsp import plot_combo, CSV_PATH

OUT_DIR = 'figures_out'

METRIC_COL = 'conduction_velocity'
METRIC_LABEL = 'Conduction Velocity (m/s)'
PANEL_TAG = '(b)'
PRE_TYPE = 'interneuron'  # IPSP

CONN_STYLE = {
    ('interneuron', 'pyramidal'):   {'color': '#9C27B0', 'label': 'I-P (IPSP)'},
    ('interneuron', 'interneuron'): {'color': '#E74C3C', 'label': 'I-I (IPSP)'},
}


if __name__ == '__main__':
    df = pd.read_csv(CSV_PATH)
    fig, info = plot_combo(df, PRE_TYPE, CONN_STYLE, METRIC_COL, METRIC_LABEL, PANEL_TAG)
    png_path = os.path.join(OUT_DIR, 'Figure3b_combo_IPSP.png')
    svg_path = os.path.join(OUT_DIR, 'Figure3b_combo_IPSP.svg')
    fig.savefig(png_path, dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(svg_path, bbox_inches='tight', facecolor='white')
    import matplotlib.pyplot as plt
    plt.close(fig)
    print('Saved:', png_path)
