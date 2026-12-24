# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import _tiff_export_patch  # noqa: F401
import _fixed_height_patch  # noqa: F401
import matplotlib.gridspec as gridspec

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['font.size'] = 7
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['axes.labelweight'] = 'bold'

BASE_DIR = os.environ.get('S3_BASE_DIR', 'results/two_cell_static')
assert os.path.isdir(BASE_DIR), f'BASE_DIR not found: {BASE_DIR}'
CSV_PATH = os.path.join(BASE_DIR, 'neuron_specific_myelin_complete_summary.MERGED_final.csv')
assert os.path.exists(CSV_PATH), f'CSV_PATH not found (run _merge_figure3_summary_csvs.py first): {CSV_PATH}'
OUT_DIR = os.environ.get('FIG_OUT_DIR', 'figures_out')
FIGSIZE = (0.75, 2.5)
LW_SPINE = 1.0
LW_MINOR = 0.75
N_REPEATS = 8

CONN_FOLDER_SUFFIX = {
    ('pyramidal', 'pyramidal'): 'p_p',
    ('pyramidal', 'interneuron'): 'p_i',
    ('interneuron', 'pyramidal'): 'i_p',
    ('interneuron', 'interneuron'): 'i_i',
}

WINDOW_MS = {
    'EPSP': (40.0, 150.0),
    'IPSP': (40.0, 150.0),
}


def bold_ticks(ax):
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')


def choose_myminus_layer_for_type(df_sub_type):
    layers = sorted(df_sub_type['myelin_layers'].dropna().unique())
    for layer in layers:
        s = df_sub_type[df_sub_type['myelin_layers'] == layer]
        if len(s) > 0 and s['synaptic_transmission_success'].mean() >= 1.0:
            return int(layer)
    return int(layers[-1]) if layers else None


def load_repeat_traces(pre_type, post_type, layer, t_lo, t_hi, dt=0.05):
    suffix = CONN_FOLDER_SUFFIX[(pre_type, post_type)]
    layer_dir = os.path.join(BASE_DIR, f'layer_{layer}_{suffix}')
    grid = np.arange(t_lo, t_hi, dt)
    pre_traces, post_traces = [], []
    for r in range(1, N_REPEATS + 1):
        npz_path = os.path.join(layer_dir, f'repeat_{r}', 'signals_minimal.npz')
        if not os.path.exists(npz_path):
            print(f'[warn] missing: {npz_path}')
            continue
        d = np.load(npz_path, allow_pickle=True)
        t, v_pre, v_post = d['t'], d['v_pre'], d['v_post']
        pre_traces.append(np.interp(grid, t, v_pre))
        post_traces.append(np.interp(grid, t, v_post))
    pre_arr = np.vstack(pre_traces)
    post_arr = np.vstack(post_traces)
    return grid, pre_arr, post_arr


def plot_waveform_example(pre_type, post_type, psp_type, conn_label, color, panel_tag='(l)'):
    df = pd.read_csv(CSV_PATH)
    sub_all = df[(df.pre_type == pre_type) & (df.post_type == post_type)].copy()
    sub_all['myelin_layers'] = pd.to_numeric(sub_all['myelin_layers'], errors='coerce')
    myminus_layer = choose_myminus_layer_for_type(sub_all)
    myplus_layer = int(sub_all['myelin_layers'].max())

    t_lo, t_hi = WINDOW_MS[psp_type]
    grid, pre_minus, post_minus = load_repeat_traces(pre_type, post_type, myminus_layer, t_lo, t_hi)
    _, pre_plus, post_plus = load_repeat_traces(pre_type, post_type, myplus_layer, t_lo, t_hi)

    fig = plt.figure(figsize=FIGSIZE)
    gs = gridspec.GridSpec(2, 1, height_ratios=[8, 2], hspace=0.08)
    ax_pre = fig.add_subplot(gs[0])
    ax_post = fig.add_subplot(gs[1], sharex=ax_pre)

    style = {
        'minus': dict(color='#7F8C8D', label=f'L{myminus_layer}'),
        'plus': dict(color=color, label=f'L{myplus_layer}'),
    }

    for ax, minus_arr, plus_arr in [(ax_pre, pre_minus, pre_plus), (ax_post, post_minus, post_plus)]:
        for arr, key in [(minus_arr, 'minus'), (plus_arr, 'plus')]:
            mean = arr.mean(axis=0)
            std = arr.std(axis=0, ddof=1)
            c = style[key]['color']
            ax.plot(grid, mean, '-', color=c, linewidth=LW_SPINE, label=style[key]['label'], zorder=3)
            ax.fill_between(grid, mean - std, mean + std, color=c, alpha=0.22, zorder=1, linewidth=0)
        for spine_name in ('top', 'bottom', 'left', 'right'):
            ax.spines[spine_name].set_color('black')
            ax.spines[spine_name].set_linewidth(LW_SPINE)
        bold_ticks(ax)

    ax_pre.set_ylabel('Presynaptic\n$V_m$ (mV)', fontsize=6.5, labelpad=2, fontweight='bold')
    ax_post.set_ylabel('Postsynaptic\n$V_m$ (mV)', fontsize=6.5, labelpad=2, fontweight='bold')
    ax_post.set_xlabel('Time (ms)', fontsize=7, labelpad=3, fontweight='bold')
    plt.setp(ax_pre.get_xticklabels(), visible=False)

    legend = ax_pre.legend(loc='upper right', fontsize=5.5, frameon=True, edgecolor='black',
                            framealpha=0.9, facecolor='white', handlelength=0.9, borderpad=0.25,
                            labelspacing=0.2, handletextpad=0.35)
    for text in legend.get_texts():
        text.set_fontweight('bold')

    ax_pre.set_title(f'{conn_label} ({psp_type})', fontsize=7.5, fontweight='bold')

    fig.align_ylabels([ax_pre, ax_post])
    plt.tight_layout()
    return fig, dict(myminus_layer=myminus_layer, myplus_layer=myplus_layer)


CONNECTIONS = [
    ('pyramidal', 'pyramidal', 'EPSP', 'P-P', '#4472C4', 'PP'),
    ('pyramidal', 'interneuron', 'EPSP', 'P-I', '#F39C12', 'PI'),
    ('interneuron', 'pyramidal', 'IPSP', 'I-P', '#9C27B0', 'IP'),
    ('interneuron', 'interneuron', 'IPSP', 'I-I', '#E74C3C', 'II'),
]

if __name__ == '__main__':
    for pre_type, post_type, psp_type, conn_label, color, file_suffix in CONNECTIONS:
        fig, info = plot_waveform_example(pre_type, post_type, psp_type, conn_label, color, panel_tag='(l)')
        png_path = os.path.join(OUT_DIR, f'Figure3l_waveform_example_{psp_type}_{file_suffix}.png')
        svg_path = os.path.join(OUT_DIR, f'Figure3l_waveform_example_{psp_type}_{file_suffix}.svg')
        fig.savefig(png_path, dpi=400, bbox_inches='tight', facecolor='white')
        fig.savefig(svg_path, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print('Saved:', png_path, info)
