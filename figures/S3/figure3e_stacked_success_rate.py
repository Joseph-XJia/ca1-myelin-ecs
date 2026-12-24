# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import _tiff_export_patch  # noqa: F401
import _fixed_height_patch  # noqa: F401
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['font.size'] = 7
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['hatch.linewidth'] = 1.2
mpl.rcParams['axes.labelweight'] = 'bold'

BASE_DIR = os.environ.get('S3_BASE_DIR', 'results/two_cell_static')
assert os.path.isdir(BASE_DIR), f'BASE_DIR not found: {BASE_DIR}'
CSV_PATH = os.path.join(BASE_DIR, 'neuron_specific_myelin_complete_summary.MERGED_final.csv')
assert os.path.exists(CSV_PATH), f'CSV_PATH not found (run _merge_figure3_summary_csvs.py first): {CSV_PATH}'
OUT_DIR = os.environ.get('FIG_OUT_DIR', 'figures_out')
FIGSIZE = (1.5, 2.25)
LW_SPINE = 1.0
LW_MINOR = 0.75
FAIL_COLOR = '#D9D9D9'
SYN_FAIL_COLOR = '#F4A69A'

CONN_STYLE = {
    ('pyramidal', 'pyramidal'):     {'color': '#4472C4', 'label': 'P-P'},
    ('pyramidal', 'interneuron'):   {'color': '#F39C12', 'label': 'P-I'},
    ('interneuron', 'pyramidal'):   {'color': '#9C27B0', 'label': 'I-P'},
    ('interneuron', 'interneuron'): {'color': '#E74C3C', 'label': 'I-I'},
}
EPSP_PAIRS = [('pyramidal', 'pyramidal'), ('pyramidal', 'interneuron')]
IPSP_PAIRS = [('interneuron', 'pyramidal'), ('interneuron', 'interneuron')]


def bold_ticks(ax):
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')


def compute_rate_table(df, pre, post):
    sub = df[(df.pre_type == pre) & (df.post_type == post)].copy()
    sub['myelin_layers'] = pd.to_numeric(sub['myelin_layers'], errors='coerce')
    ap = sub['ap_propagation_success'].fillna(False).astype(bool)
    syn = sub['synaptic_transmission_success'].fillna(False).astype(bool)
    sub['_full_success'] = (ap & syn).astype(float) * 100.0
    sub['_syn_fail'] = (ap & ~syn).astype(float) * 100.0
    sub['_ap_fail'] = (~ap).astype(float) * 100.0
    g = sub.groupby('myelin_layers')[['_full_success', '_syn_fail', '_ap_fail']].mean()
    return g.sort_index()


def draw_group(ax, df, pairs, psp_label):
    tables = {k: compute_rate_table(df, *k) for k in pairs}
    layers_all = sorted(set().union(*[t.index.tolist() for t in tables.values()]))
    n_layers = len(layers_all)
    n_bars = len(pairs)
    bar_w = 0.36
    x_base = np.arange(n_layers)

    for i, (pre, post) in enumerate(pairs):
        style = CONN_STYLE[(pre, post)]
        rate = tables[(pre, post)]
        offset = (i - (n_bars - 1) / 2.0) * bar_w
        xs = x_base + offset
        for x, layer in zip(xs, layers_all):
            if layer not in rate.index:
                continue
            full_s, syn_f, ap_f = rate.loc[layer, ['_full_success', '_syn_fail', '_ap_fail']]
            ax.bar(x, full_s, width=bar_w, color=style['color'], edgecolor='black',
                   linewidth=LW_MINOR, zorder=3)
            if syn_f > 0:
                ax.bar(x, syn_f, bottom=full_s, width=bar_w, color=SYN_FAIL_COLOR, edgecolor='black',
                       linewidth=LW_MINOR, zorder=3)
            ax.bar(x, ap_f, bottom=full_s + syn_f, width=bar_w, color=FAIL_COLOR, edgecolor='black',
                   linewidth=LW_MINOR, zorder=3)

    ax.set_xticks(x_base)
    rotate = n_layers > 4
    if rotate:
        ax.set_xticklabels([str(int(v)) for v in layers_all], fontsize=7, fontweight='bold',
                            rotation=90, ha='center', va='top')
    else:
        ax.set_xticklabels([str(int(v)) for v in layers_all], fontsize=7, fontweight='bold')
    ax.set_ylim(0, 100)
    for spine_name in ('top', 'bottom', 'left', 'right'):
        ax.spines[spine_name].set_color('black')
        ax.spines[spine_name].set_linewidth(LW_SPINE)
    ax.set_title(psp_label, fontsize=7, fontweight='bold', pad=3)
    bold_ticks(ax)
    return layers_all


def plot_stacked_success_rate(panel_tag='(e)'):
    df = pd.read_csv(CSV_PATH)

    # revision: the revised S3 has 10 EPSP and 7 IPSP wrap levels (submitted: 8 and 4); the width ratio follows the level counts and
    # the canvas grows with the number of bar groups, so that the bars keep the submitted width
    n_epsp = df.loc[df.pre_type == 'pyramidal', 'myelin_layers'].nunique()
    n_ipsp = df.loc[df.pre_type == 'interneuron', 'myelin_layers'].nunique()
    # FIG3G_WIDTH_IN sets the canvas width directly
    width = os.environ.get("FIG3G_WIDTH_IN")
    width = float(width) if width else FIGSIZE[0] * max(1.0, (n_epsp + n_ipsp) / 12.0)
    fig = plt.figure(figsize=(width, FIGSIZE[1]))
    gs = gridspec.GridSpec(1, 2, width_ratios=[n_epsp, n_ipsp], wspace=0.12)
    ax_epsp = fig.add_subplot(gs[0])
    ax_ipsp = fig.add_subplot(gs[1], sharey=ax_epsp)

    draw_group(ax_epsp, df, EPSP_PAIRS, 'EPSP')
    draw_group(ax_ipsp, df, IPSP_PAIRS, 'IPSP')

    plt.setp(ax_ipsp.get_yticklabels(), visible=False)
    ax_ipsp.tick_params(left=False)

    ax_epsp.set_ylabel('Success Rate (%)', fontsize=7, labelpad=2, fontweight='bold')
    fig.text(0.60, 0.185, 'Myelin Layers', fontsize=7, fontweight='bold', ha='center', va='center')

    legend_handles = [Patch(facecolor=CONN_STYLE[k]['color'], edgecolor='black', linewidth=LW_MINOR,
                             label=CONN_STYLE[k]['label']) for k in CONN_STYLE]
    legend_handles.append(Patch(facecolor=SYN_FAIL_COLOR, edgecolor='black', linewidth=LW_MINOR,
                                 label='Synaptic Fail'))
    legend_handles.append(Patch(facecolor=FAIL_COLOR, edgecolor='black', linewidth=LW_MINOR, label='AP Fail'))
    legend = fig.legend(handles=legend_handles, loc='lower center', ncol=3, fontsize=7.0,
                         frameon=True, edgecolor='black', framealpha=0.9, facecolor='white',
                         bbox_to_anchor=(0.58, 0.01), handlelength=0.6, columnspacing=0.35,
                         handletextpad=0.2, borderpad=0.2, labelspacing=0.25)
    for text in legend.get_texts():
        text.set_fontweight('bold')

    fig.subplots_adjust(bottom=0.34, top=0.90, left=0.16, right=0.97)
    return fig


if __name__ == '__main__':
    fig = plot_stacked_success_rate(panel_tag='(e)')
    png_path = os.path.join(OUT_DIR, 'Figure3e_stacked_success_rate.png')
    svg_path = os.path.join(OUT_DIR, 'Figure3e_stacked_success_rate.svg')
    fig.savefig(png_path, dpi=400, facecolor='white', bbox_inches='tight')
    fig.savefig(svg_path, facecolor='white', bbox_inches='tight')
    print('Saved:', png_path)
