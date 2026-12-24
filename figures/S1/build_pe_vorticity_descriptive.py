#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import postprocess_visualisation as ppv  # noqa: E402

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['font.size'] = 7
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['axes.linewidth'] = 0.8
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Arial'
mpl.rcParams['mathtext.it'] = 'Arial:bold:italic'   # \mathit symbols bold italic like the rest of the bold text
mpl.rcParams['mathtext.bf'] = 'Arial:bold'
mpl.rcParams['mathtext.default'] = 'bf'

S1_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", Path(__file__).resolve().parent))
SIM_DIR = S1_DIR / 'Simulation_1_stratum_oriens'
LX, LY = 2000, 2000
FIG_SIZE = (2.0, 1.9)


def _style(ax):
    ax.set_xlim([0, LX]); ax.set_ylim([0, LY])
    ax.set_xticks(np.arange(0, LX + 1, 500))
    ax.set_yticks(np.arange(0, LY + 1, 500))
    ax.tick_params(labelsize=7, width=0.8, length=3)
    for lb in ax.get_xticklabels() + ax.get_yticklabels():
        lb.set_fontfamily('Arial'); lb.set_fontweight('bold')
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)


def _save_panel(arr, cmap, norm_kwargs, title, cbar_label, out_stem, use_lognorm):
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    if use_lognorm:
        im = ax.imshow(arr.T, extent=[0, LX, 0, LY], origin='lower', cmap=cmap,
                        norm=LogNorm(**norm_kwargs), aspect='equal', interpolation='antialiased')
    else:
        im = ax.imshow(arr.T, extent=[0, LX, 0, LY], origin='lower', cmap=cmap,
                        aspect='equal', interpolation='antialiased', **norm_kwargs)
    _style(ax)
    # default mathtext here is bold upright, so the coordinates are set italic explicitly
    ax.set_xlabel(r'$\mathit{x}$ (lattice)', fontsize=7, fontweight='bold', fontfamily='Arial')
    ax.set_ylabel(r'$\mathit{y}$ (lattice)', fontsize=7, fontweight='bold', fontfamily='Arial')
    ax.set_title(title, fontsize=7, fontweight='bold', fontfamily='Arial')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.06)
    cb.set_label(cbar_label, fontsize=7, fontweight='bold', fontfamily='Arial')
    cb.ax.tick_params(labelsize=7)
    for lb in cb.ax.get_yticklabels():
        lb.set_fontfamily('Arial'); lb.set_fontweight('bold')

    out_png = OUT_DIR / f'{out_stem}.png'
    fig.savefig(out_png, dpi=1200, bbox_inches='tight', pad_inches=0.03, facecolor='white')
    fig.savefig(out_png.with_suffix('.svg'), dpi=1200, bbox_inches='tight', pad_inches=0.03, facecolor='white')
    plt.close(fig)
    print(f'Saved: {out_png}')


def main():
    data = ppv.load_data(SIM_DIR)
    if data is None:
        raise RuntimeError(f'No data loaded from {SIM_DIR}')

    pe_bare = ppv._build_peclet_reynolds_scaled(data, LX, LY, 'peclet', 'bare')
    pe_my = ppv._build_peclet_reynolds_scaled(data, LX, LY, 'peclet', 'myelin')

    obst_bare = np.asarray(data['obst_bare'], dtype=bool)
    obst_my = np.asarray(data['obst_myelin'], dtype=bool)
    ux_b, uy_b = np.asarray(data['ux_b']), np.asarray(data['uy_b'])
    ux_m, uy_m = np.asarray(data['ux_m']), np.asarray(data['uy_m'])

    def vort_field(ux, uy, obst):
        duy_dx, _ = np.gradient(uy)
        _, dux_dy = np.gradient(ux)
        v = duy_dx - dux_dy
        v[obst] = np.nan
        v[0, :] = np.nan
        return v

    vort_bare = vort_field(ux_b, uy_b, obst_bare)
    vort_my = vort_field(ux_m, uy_m, obst_my)

    pe_valid = np.concatenate([pe_bare[~np.isnan(pe_bare) & (pe_bare > 0)],
                                pe_my[~np.isnan(pe_my) & (pe_my > 0)]])
    pe_vmin = float(np.percentile(pe_valid, 1))
    pe_vmax = float(np.percentile(pe_valid, 99.5))
    if pe_vmin <= 0:
        pe_vmin = float(pe_valid[pe_valid > 0].min())

    vort_valid = np.concatenate([np.abs(vort_bare[~np.isnan(vort_bare)]),
                                  np.abs(vort_my[~np.isnan(vort_my)])])
    vort_absmax = float(np.percentile(vort_valid, 98))

    cmap_pe = plt.cm.plasma.copy()
    cmap_pe.set_bad('#3a3a3a')
    cmap_vort = plt.cm.RdBu_r.copy()
    cmap_vort.set_bad('#808080')

    _save_panel(pe_bare, cmap_pe, {'vmin': pe_vmin, 'vmax': pe_vmax},
                'P\u00e9clet Number \u2013 MY\u2212 (demyelinated)', 'Pe (log scale)',
                'SuppFig1g_peclet_heatmap_MYminus', use_lognorm=True)
    _save_panel(pe_my, cmap_pe, {'vmin': pe_vmin, 'vmax': pe_vmax},
                'P\u00e9clet Number \u2013 MY+ (myelinated)', 'Pe (log scale)',
                'SuppFig1g_peclet_heatmap_MYplus', use_lognorm=True)
    _save_panel(vort_bare, cmap_vort, {'vmin': -vort_absmax, 'vmax': vort_absmax},
                'Vorticity \u2013 MY\u2212 (demyelinated)', 'Vorticity (a.u.)',
                'SuppFig1g_vorticity_heatmap_MYminus', use_lognorm=False)
    _save_panel(vort_my, cmap_vort, {'vmin': -vort_absmax, 'vmax': vort_absmax},
                'Vorticity \u2013 MY+ (myelinated)', 'Vorticity (a.u.)',
                'SuppFig1g_vorticity_heatmap_MYplus', use_lognorm=False)

    print(f'Pe log-scale range used: [{pe_vmin:.3e}, {pe_vmax:.3e}]')
    print(f'Vorticity symmetric range used: [-{vort_absmax:.3e}, {vort_absmax:.3e}]')


if __name__ == '__main__':
    main()
