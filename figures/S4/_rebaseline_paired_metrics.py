# -*- coding: utf-8 -*-
"""
Paired-stimulus metrics of Section 4 recomputed with the single-stimulus baseline of the same phase.

The simulation (analyze_paired_psp_complete) takes the paired baseline as the mean v_post over [phase start, phase start + 9 ms].  In the
initial phase this is the first 9 ms of the run, while the membrane still settles from v_init, so the initial and final paired amplitudes
differ by exactly the difference between the two baseline windows; in the other phases the window still carries the tail of the previous
phase's paired IPSP.  Here the paired metrics are recomputed from continuous_dynamics.pkl (the same float64 t, v_post the simulation
analysed) with the baseline the simulation used for the single stimulus of the same phase (psp_metrics['baseline'] of that stimulus), so
single and paired amplitudes share one reference.  Windows as in the simulation: maximum amplitude over [stim1 + 1, stim2 + 50] ms;
total AUC and total energy by trapezoidal integration over [stim1, stim1 + PAIRED_PSP_ENERGY_WINDOW_MS].

Check: with the simulation's own paired baseline the script reproduces paired_stim_results.xlsx (printed errors).
Output: paired_metrics_rebaselined.csv next to this script (or S4_REBASE_OUT); figure4_build.py uses the one next to it when
S4_PAIRED_BASELINE=single.  paired_metrics is also imported by _s4_sens_table.py and _rebaseline_sweep_paired.py.
"""
import os
import pickle
import numpy as np
import pandas as pd

BASE_DIR = os.environ.get('S4_BASE_DIR', '')
N_REPEATS = 8
PAIRED_PSP_ENERGY_WINDOW_MS = 150.0
CONN_TYPES = [
    ('pyramidal_to_pyramidal', 'P-P', True),
    ('pyramidal_to_interneuron', 'P-I', True),
    ('interneuron_to_pyramidal', 'I-P', False),
    ('interneuron_to_interneuron', 'I-I', False),
]


def paired_metrics(t, v, stim1, stim2, baseline, is_epsp):
    m = (t >= stim1 + 1) & (t <= stim2 + 50)
    vr = v[m] - baseline
    k = int(np.argmax(vr)) if is_epsp else int(np.argmin(vr))
    amp = abs(float(vr[k]))
    i0 = np.where(t >= stim1)[0][0]
    i1 = np.where(t <= stim1 + PAIRED_PSP_ENERGY_WINDOW_MS)[0][-1]
    tw, vw = t[i0:i1 + 1], v[i0:i1 + 1] - baseline
    return dict(max_amplitude=amp, summation=amp, total_auc=float(np.trapezoid(np.abs(vw), tw)),
                total_energy=float(np.trapezoid(vw ** 2, tw)), time_to_peak=float(t[m][k] - stim1))


def main():
    if not os.path.isdir(BASE_DIR):
        raise FileNotFoundError(f'S4_BASE_DIR does not exist: {BASE_DIR}')
    rows = []
    for folder, short, is_epsp in CONN_TYPES:
        for r in range(1, N_REPEATS + 1):
            pkl = os.path.join(BASE_DIR, folder, f'repeat_{r}', 'continuous_dynamics.pkl')
            if not os.path.exists(pkl):
                continue
            with open(pkl, 'rb') as f:
                cd = pickle.load(f)
            t, v = np.asarray(cd['t'], float), np.asarray(cd['v_post'], float)
            single = {p['stim_phase']: p for p in cd['psp_results'] if p.get('stim_type') == 'single'}
            for p in cd['psp_results']:
                if p.get('stim_type') != 'paired_complete':
                    continue
                ph, s1, s2 = p['stim_phase'], float(p['stim_time']), float(p['stim2_time'])
                pm = p['psp_metrics']
                orig = paired_metrics(t, v, s1, s2, float(pm['baseline']), is_epsp)
                b_single = float(single[ph]['psp_metrics']['baseline'])
                s0 = float(single[ph]['stim_time'])
                b_win = float(v[(t >= s0 - 5) & (t <= s0 - 1)].mean())
                new = paired_metrics(t, v, s1, s2, b_single, is_epsp)
                row = dict(conn=short, repeat=r, phase=ph, stim1=s1, stim2=s2, baseline_sim_paired=float(pm['baseline']),
                           baseline_single=b_single, baseline_single_window_check=b_win)
                for key in ('max_amplitude', 'total_auc', 'total_energy'):
                    row[f'err_reproduce_{key}'] = orig[key] - float(pm[key])
                    row[f'sim_{key}'] = float(pm[key])
                row.update(new)
                rows.append(row)
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print('== reproduction of the simulation values with its own paired baseline (max |error|)')
    print(df.groupby('conn')[[c for c in df.columns if c.startswith('err_reproduce_')]].agg(lambda x: np.max(np.abs(x))).to_string())
    print('\n== single-stimulus baseline: recorded value vs mean over [stim-5, stim-1] (max |difference|, mV)')
    print(df.assign(d=(df.baseline_single - df.baseline_single_window_check).abs()).groupby('conn')['d'].max().to_string())
    print('\n== paired maximum amplitude (mV), mean over repeats: simulation baseline -> single-stimulus baseline')
    g = df.groupby(['conn', 'phase'], sort=False).agg(sim=('sim_max_amplitude', 'mean'), new=('max_amplitude', 'mean'),
                                                       b_sim=('baseline_sim_paired', 'mean'), b_new=('baseline_single', 'mean'))
    print(g.to_string(float_format=lambda x: f'{x:.4f}'))
    out = os.environ.get('S4_REBASE_OUT') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paired_metrics_rebaselined.csv')
    df.to_csv(out, index=False)
    print(f'\nsaved {len(df)} rows to {out}')


if __name__ == '__main__':
    main()
