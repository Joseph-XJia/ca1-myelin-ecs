# -*- coding: utf-8 -*-
"""
Sensitivity table (numerical and geometric sensitivity of the dynamic myelin course): per condition, connection and phase, the
single-stimulus PSP amplitude (single_stim_results.xlsx, as figure4_build.py reads it) and the paired maximum amplitude on the
single-stimulus baseline of the same phase (paired_metrics of _rebaseline_paired_metrics.py, as the production panels use with
S4_PAIRED_BASELINE=single), mean over the repeats present.

    python _s4_sens_table.py NAME=ROOT[,ROOT...] [NAME=ROOT ...] [--csv OUT]

A root holds <batch>/<pre>_to_<post>/repeat_<n>/ (production and sensitivity batches); the repeat number comes from the folder name and
must not occur twice within a condition.  The first condition is the reference: for every other condition the largest |difference| from
it over the same (connection, repeat, phase) is printed, since the repeats of all conditions share their seeds.  A phase without a
paired_complete entry in continuous_dynamics.pkl keeps the paired value of paired_stim_results.xlsx (counted in the output).
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd

from _rebaseline_paired_metrics import CONN_TYPES, paired_metrics

PHASES = ['initial', 'degradation', 'minimum', 'recovery', 'final']
SHORTS = [c[1] for c in CONN_TYPES]


def rows_of(roots):
    rows, seen = [], set()
    for root in roots:
        for folder, short, is_epsp in CONN_TYPES:
            for rep in sorted(glob.glob(os.path.join(root, '*', folder, 'repeat_*'))):
                if not os.path.exists(os.path.join(rep, 'run_done.json')):
                    continue
                r = int(rep.rsplit('_', 1)[1])
                if (short, r) in seen:
                    raise RuntimeError(f'{short} repeat {r} found twice: {rep}')
                seen.add((short, r))
                single = pd.read_excel(os.path.join(rep, 'single_stim_results.xlsx')).set_index('phase')
                paired_x = pd.read_excel(os.path.join(rep, 'paired_stim_results.xlsx')).set_index('phase')
                with open(os.path.join(rep, 'continuous_dynamics.pkl'), 'rb') as f:
                    cd = pickle.load(f)
                t, v = np.asarray(cd['t'], float), np.asarray(cd['v_post'], float)
                s_res = {p['stim_phase']: p for p in cd['psp_results'] if p.get('stim_type') == 'single'}
                p_res = {p['stim_phase']: p for p in cd['psp_results'] if p.get('stim_type') == 'paired_complete'}
                for ph in PHASES:
                    row = dict(conn=short, repeat=r, phase=ph,
                               single=float(single.loc[ph, 'amplitude']) if ph in single.index else np.nan,
                               paired_sim=float(paired_x.loc[ph, 'max_amplitude']) if ph in paired_x.index else np.nan)
                    if ph in p_res and ph in s_res:
                        p = p_res[ph]
                        row['paired'] = paired_metrics(t, v, float(p['stim_time']), float(p['stim2_time']),
                                                       float(s_res[ph]['psp_metrics']['baseline']), is_epsp)['max_amplitude']
                        row['paired_source'] = 'single_baseline'
                    else:
                        row['paired'], row['paired_source'] = row['paired_sim'], 'xlsx'
                    rows.append(row)
    return pd.DataFrame(rows)


def table_lines(df, a, b):
    g = df.groupby(['conn', 'phase'])[[a, b]].mean()
    lines = []
    for short in SHORTS:
        if short not in set(df.conn):
            continue
        cells = [f'{g.loc[(short, ph), a]:5.2f} / {g.loc[(short, ph), b]:5.2f}' if (short, ph) in g.index else '      -      '
                 for ph in PHASES]
        lines.append(f'  {short:4s}  ' + '   '.join(cells))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('conditions', nargs='+')
    ap.add_argument('--csv', default=None)
    args = ap.parse_args()
    conds = []
    for c in args.conditions:
        name, roots = c.split('=', 1)
        df = rows_of(roots.split(','))
        df.insert(0, 'condition', name)
        conds.append((name, df))
    print('cells: single PSP / paired maximum amplitude (mV), mean over repeats; phases ' + ', '.join(PHASES))
    for name, df in conds:
        n = df.groupby('conn')['repeat'].nunique().reindex(SHORTS).dropna().astype(int).to_dict()
        print(f'\n### {name}: repeats per connection {n}; paired values kept from xlsx (no paired_complete entry): '
              f'{int((df.paired_source == "xlsx").sum())} of {len(df)}')
        print('\n'.join(table_lines(df, 'single', 'paired')))
        print('  (paired on the simulation baseline, for comparison)')
        print('\n'.join(table_lines(df, 'single', 'paired_sim')))
    ref_name, ref = conds[0]
    print(f'\n== largest |difference| from {ref_name} over the same (connection, repeat, phase), mV')
    for name, df in conds[1:]:
        m = df.merge(ref, on=['conn', 'repeat', 'phase'], suffixes=('', '_ref'))
        for short in SHORTS:
            mm = m[m.conn == short]
            if len(mm) == 0:
                continue
            ds, dp = np.abs(mm.single - mm.single_ref), np.abs(mm.paired - mm.paired_ref)
            ws, wp = mm.loc[ds.idxmax()], mm.loc[dp.idxmax()]
            print(f'  {name:10s} {short}: {len(mm):2d} matched; single {ds.max():.4f} ({ws["phase"]}, repeat {ws["repeat"]}); '
                  f'paired {dp.max():.4f} ({wp["phase"]}, repeat {wp["repeat"]})')
    if args.csv:
        pd.concat([df for _, df in conds]).to_csv(args.csv, index=False)
        print(f'\nsaved {args.csv}')


if __name__ == '__main__':
    main()
