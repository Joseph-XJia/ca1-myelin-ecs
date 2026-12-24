#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import _tiff_export_patch  # noqa: F401
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['font.size'] = 7
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['axes.linewidth'] = 0.8
mpl.rcParams['svg.fonttype'] = 'none'
mpl.rcParams['mathtext.fontset'] = 'custom'
mpl.rcParams['mathtext.rm'] = 'Arial'
mpl.rcParams['mathtext.it'] = 'Arial:italic'
mpl.rcParams['mathtext.bf'] = 'Arial:bold'
mpl.rcParams['mathtext.default'] = 'bf'

S1_DIR = Path(os.environ.get("S1_RESULTS_DIR", Path(__file__).resolve().parent.parent))
OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", Path(__file__).resolve().parent))
FIG_SIZE = (1.8, 1.8)
TOL_RESID = 1e-6

LAYERS = [
    ('Simulation_1_stratum_oriens', 'SO'),
    ('Simulation_1_pyramidal_layer', 'SP'),
    ('Simulation_1_stratum_radiatum', 'SR'),
    ('Simulation_1_stratum_lacunosum', 'SLM'),
]

COL_MYMINUS, COL_MYPLUS = '#E31A1C', '#A0A0A4'


def _style(ax):
    ax.tick_params(labelsize=7, width=0.8, length=3)
    for lb in ax.get_xticklabels() + ax.get_yticklabels():
        lb.set_fontfamily('Arial'); lb.set_fontweight('bold')
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('white')
    ax.grid(False)


def plot_velocity_trace(steps, vel_bare, vel_my, layer_name, out_stem):
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.semilogx(steps, vel_bare, '-', color=COL_MYMINUS, linewidth=1.1, label='MY\u2212')
    ax.semilogx(steps, vel_my, '-', color=COL_MYPLUS, linewidth=1.1, label='MY+')
    ax.set_yscale('log')
    ax.set_xlabel('Iteration', fontsize=7, fontweight='bold', fontfamily='Arial')
    ax.set_ylabel('Mean velocity\n(lattice units)', fontsize=7, fontweight='bold', fontfamily='Arial')
    ax.set_title(f'{layer_name}: velocity settling', fontsize=7, fontweight='bold', fontfamily='Arial')
    leg = ax.legend(fontsize=6.5, frameon=False, loc='upper right', handlelength=1.4)
    for t in leg.get_texts():
        t.set_fontfamily('Arial'); t.set_fontweight('bold')
    _style(ax)
    fig.savefig(OUT_DIR / f'{out_stem}.png', dpi=600, bbox_inches='tight', pad_inches=0.03, facecolor='white')
    fig.savefig(OUT_DIR / f'{out_stem}.svg', bbox_inches='tight', pad_inches=0.03, facecolor='white')
    plt.close(fig)
    print(f'Saved: {OUT_DIR / f"{out_stem}.png"}')


def plot_residual_trace(steps, resid_bare, resid_my, layer_name, out_stem):
    resid_bare = np.asarray(resid_bare, dtype=float)
    resid_my = np.asarray(resid_my, dtype=float)
    steps = np.asarray(steps, dtype=float)
    valid_b = np.isfinite(resid_bare) & (resid_bare > 0)
    valid_m = np.isfinite(resid_my) & (resid_my > 0)

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.loglog(steps[valid_b], resid_bare[valid_b], '-', color=COL_MYMINUS, linewidth=1.1, label='MY\u2212')
    ax.loglog(steps[valid_m], resid_my[valid_m], '-', color=COL_MYPLUS, linewidth=1.1, label='MY+')
    ax.axhline(TOL_RESID, color='#808080', linestyle='--', linewidth=0.8)
    # (S1_TOL_LEFT=1): the label at the left end, below the line, where no curve passes
    left = os.environ.get('S1_TOL_LEFT') == '1'
    ax.text(np.nanmin(steps[valid_b]) * 1.35 if left else steps[valid_b][-1] if valid_b.any() else steps[-1], TOL_RESID / 1.5 if left else TOL_RESID * 1.6,
            r'Tolerance 10$^{-6}$' if left else f'tol={TOL_RESID:.0e}', fontsize=6, color='#808080', ha='left' if left else 'right', va='top' if left else 'bottom',
            fontfamily='Arial', fontweight='bold')
    ax.set_xlabel('Iteration', fontsize=7, fontweight='bold', fontfamily='Arial')
    ax.set_ylabel('Relative change\n(residual)', fontsize=7, fontweight='bold', fontfamily='Arial')
    ax.set_title(f'{layer_name}: convergence residual', fontsize=7, fontweight='bold', fontfamily='Arial')
    leg = ax.legend(fontsize=6.5, frameon=False, loc='upper right', handlelength=1.4)
    for t in leg.get_texts():
        t.set_fontfamily('Arial'); t.set_fontweight('bold')
    _style(ax)
    fig.savefig(OUT_DIR / f'{out_stem}.png', dpi=600, bbox_inches='tight', pad_inches=0.03, facecolor='white')
    fig.savefig(OUT_DIR / f'{out_stem}.svg', bbox_inches='tight', pad_inches=0.03, facecolor='white')
    plt.close(fig)
    print(f'Saved: {OUT_DIR / f"{out_stem}.png"}')


def plot_energy_spectrum_trace(k_spec, E_spec, p_spec, valid_fit, slope, layer_name, out_stem):
    k_spec = np.asarray(k_spec, dtype=float).ravel()
    E_spec = np.asarray(E_spec, dtype=float).ravel()

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.loglog(k_spec, E_spec, '-', color=COL_MYPLUS, linewidth=1.1, label='E(k)')

    k_ref = np.logspace(np.log10(k_spec.min()), np.log10(k_spec.max()), 100)
    E_ref = E_spec[0] * (k_ref / k_spec[0]) ** (-5.0 / 3.0)
    ax.loglog(k_ref, E_ref, '--', color='#808080', linewidth=0.9, label=r'$k^{-5/3}$')

    if p_spec is not None and valid_fit is not None:
        valid_fit = np.asarray(valid_fit, dtype=bool).ravel()
        if valid_fit.size == k_spec.size and valid_fit.sum() > 1:
            log_E_fit_full = np.polyval(p_spec, np.log10(k_ref))
            ax.loglog(k_ref, 10 ** log_E_fit_full, '-', color=COL_MYMINUS, linewidth=1.1,
                      label=f'Fit: \u03b1={float(np.asarray(slope).ravel()[0]):.2f}')

    ax.set_xlabel('Wavenumber $k$', fontsize=7, fontweight='bold', fontfamily='Arial')
    ax.set_ylabel('Energy spectrum\n$E(k)$ (a.u.)', fontsize=7, fontweight='bold', fontfamily='Arial')
    ax.set_title(f'{layer_name}: ECS energy spectrum\n(MY+)', fontsize=7, fontweight='bold', fontfamily='Arial')
    leg = ax.legend(fontsize=6, frameon=False, loc='lower left', handlelength=1.4)
    for t in leg.get_texts():
        t.set_fontfamily('Arial'); t.set_fontweight('bold')
    _style(ax)
    fig.savefig(OUT_DIR / f'{out_stem}.png', dpi=600, bbox_inches='tight', pad_inches=0.03, facecolor='white')
    fig.savefig(OUT_DIR / f'{out_stem}.svg', bbox_inches='tight', pad_inches=0.03, facecolor='white')
    plt.close(fig)
    print(f'Saved: {OUT_DIR / f"{out_stem}.png"}')


def main():
    for folder, short in LAYERS:
        npz_path = S1_DIR / folder / 'results.npz'
        if not npz_path.exists():
            print(f'[SKIP] {folder}: results.npz not found')
            continue
        d = np.load(npz_path, allow_pickle=True)
        steps = d['monitor_steps']
        if len(steps) == 0:
            print(f'[SKIP] {folder}: empty monitor history')
            continue
        plot_velocity_trace(steps, d['monitor_vel_bare'], d['monitor_vel_myelin'], short,
                             f'convergence_velocity_{short}')
        plot_residual_trace(steps, d['monitor_residual_bare'], d['monitor_residual_myelin'], short,
                             f'convergence_residual_{short}')
        print(f'  {short}: {len(steps)} monitor points, final residual MY-={d["monitor_residual_bare"][-1]:.3e}, '
              f'MY+={d["monitor_residual_myelin"][-1]:.3e}')

        k_spec = d['k_spectrum'] if 'k_spectrum' in d.files else None
        if k_spec is not None and np.asarray(k_spec).size > 1:
            plot_energy_spectrum_trace(
                d['k_spectrum'], d['E_spectrum'],
                d['p_spectrum'] if 'p_spectrum' in d.files else None,
                d['valid_fit'] if 'valid_fit' in d.files else None,
                d['spectrum_slope'] if 'spectrum_slope' in d.files else np.nan,
                short, f'energy_spectrum_{short}')
        else:
            print(f'  [SKIP spectrum] {short}: no k_spectrum in results.npz')


if __name__ == '__main__':
    main()
