# -*- coding: utf-8 -*-
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import _tiff_export_patch  # noqa: F401
import _fixed_height_patch  # noqa: F401
from matplotlib import gridspec

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['font.size'] = 7
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['axes.labelweight'] = 'bold'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Arial'
mpl.rcParams['mathtext.it'] = 'Arial:italic'
mpl.rcParams['mathtext.bf'] = 'Arial:bold'

from figure4_build import PHASE_COLORS, PHASE_LABELS, OUT_DIR  # noqa: E402

FIXED_PLOTDATA_DIR = os.environ.get('S4_HEATMAP_DIR', 'results/two_cell_dynamic_heatmaps')
FIXED_PLOTDATA_STEM = 'pyramidal_to_pyramidal_repeat_1_post'
PHASE_BOUNDARIES_MS = [500, 1000, 1500, 2000]


def _decimate_heatmap_for_display(tvec, data_2d, target_cols=2000):
    n_time = data_2d.shape[-1]
    if n_time <= target_cols:
        return tvec, data_2d
    bin_size = int(np.ceil(n_time / target_cols))
    n_bins = int(np.ceil(n_time / bin_size))
    pad = n_bins * bin_size - n_time
    if pad > 0:
        tvec_p = np.pad(np.asarray(tvec), (0, pad), mode='edge')
        data_p = np.pad(np.asarray(data_2d), ((0, 0), (0, pad)), mode='edge')
    else:
        tvec_p = np.asarray(tvec)
        data_p = np.asarray(data_2d)
    tvec_bins = tvec_p.reshape(n_bins, bin_size).mean(axis=1)
    data_bins3 = data_p.reshape(data_2d.shape[0], n_bins, bin_size)
    idx = np.argmax(np.abs(data_bins3), axis=2)
    data_bins = np.take_along_axis(data_bins3, idx[:, :, None], axis=2)[:, :, 0]
    return tvec_bins, data_bins


def plot_one_direction(direction, ylabel, out_tag, figsize=(3.68, 0.73), show_strip=True, show_title=True):
    plotdata_path = os.path.join(FIXED_PLOTDATA_DIR, f'{FIXED_PLOTDATA_STEM}_{direction}_thin_plotdata.npz')
    d = np.load(plotdata_path, allow_pickle=True)
    tvec_disp = d['t']
    positions = d['positions']
    lfp_disp = d['lfp_data']
    lfp_vmin, lfp_vmax = float(d['vmin']), float(d['vmax'])

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 0.28], width_ratios=[0.92, 0.08],
                            hspace=0.12, wspace=0.08)
    ax = fig.add_subplot(gs[0, 0])
    ax_strip = fig.add_subplot(gs[1, 0], sharex=ax)
    cax = fig.add_subplot(gs[0, 1])

    T, P = np.meshgrid(tvec_disp, positions)
    im = ax.pcolormesh(T, P, lfp_disp, shading='auto', cmap='plasma',
                        vmin=lfp_vmin, vmax=lfp_vmax, rasterized=True)
    for xb in PHASE_BOUNDARIES_MS:
        ax.axvline(xb, color='white', linestyle='--', linewidth=0.9, alpha=0.95, zorder=5)
    ax.set_ylabel(ylabel, fontsize=7, fontweight='bold')
    if show_title:
        ax.set_title('Continuous PSP-evoked Extracellular LFP (P-P, repeat 1)',
                      fontsize=7, fontweight='bold', pad=4)
    ax.tick_params(labelbottom=False, bottom=False, labelsize=7, width=1.0)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    edges = [0] + PHASE_BOUNDARIES_MS + [2500]
    ax_strip.set_ylim(0, 1)
    for i, ph in enumerate(['initial', 'degradation', 'minimum', 'recovery', 'final']):
        ax_strip.axvspan(edges[i], edges[i + 1], color=PHASE_COLORS[ph], alpha=0.85,
                          linewidth=0)
        ax_strip.text((edges[i] + edges[i + 1]) / 2, 0.5, PHASE_LABELS[i],
                       ha='center', va='center', fontsize=7, fontweight='bold',
                       color='black')
    for xb in PHASE_BOUNDARIES_MS:
        ax_strip.axvline(xb, color='white', linestyle='--', linewidth=0.9, zorder=5)
    ax_strip.set_xlim(0, 2500)
    ax_strip.set_yticks([])
    ax_strip.set_xlabel('Time (ms)', fontsize=7, fontweight='bold')
    ax_strip.tick_params(labelsize=7, width=1.0)
    for spine in ax_strip.spines.values():
        spine.set_linewidth(1.0)
    # revision: the X and Y rows sit above the Z row when the three are stacked, so they are drawn without the phase strip and the
    # time axis (bbox_inches='tight' then crops the empty space; the heat map keeps the height it has in the Z row)
    if not show_strip:
        ax_strip.set_visible(False)

    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label(r'LFP ($\mu$V)', fontsize=7, fontweight='bold')
    cbar.ax.tick_params(labelsize=6.5, width=1.0)
    for t in cbar.ax.get_yticklabels():
        t.set_fontweight('bold')
    _cpos = cax.get_position()
    cax.set_position([_cpos.x0, _cpos.y0, _cpos.width * 0.38, _cpos.height])

    fig.savefig(os.path.join(OUT_DIR, f'Figure4{out_tag}.png'), dpi=400,
                bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(OUT_DIR, f'Figure4{out_tag}.svg'), bbox_inches='tight',
                facecolor='white')
    plt.close(fig)
    print(f'Saved panel {out_tag}')


if __name__ == '__main__':
    # revision: the three rows are stacked X, Y, Z as one panel; the title stays on the top (X) row, the phase strip and time axis
    # on the bottom (Z) row
    plot_one_direction('z', 'Z ($\\mu$m)', 'b_lfp_heatmap_z', show_title=False)
    plot_one_direction('x', 'X ($\\mu$m)', 'supp_lfp_heatmap_x', show_strip=False)
    plot_one_direction('y', 'Y ($\\mu$m)', 'supp_lfp_heatmap_y', show_strip=False, show_title=False)
