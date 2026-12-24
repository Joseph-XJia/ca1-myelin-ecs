# -*- coding: utf-8 -*-

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import figure4_build as fb  # noqa: E402

OUT_DIR = fb.OUT_DIR
CONN_SHORTS = [c[1] for c in fb.CONN_TYPES]
CONN_PSP = {c[1]: c[2] for c in fb.CONN_TYPES}
MIN_N = 3

GROUP_A = [
    ('amplitude', 'PSP Amplitude', 'Fig4b (main)'),
    ('energy', 'PSP Energy', 'Fig4c (main)'),
    ('paired_max_amplitude', 'Paired-stim Max Amplitude', 'Fig4k (main)'),
    ('terminal_ap_peak_mv', 'Terminal AP Peak', 'Fig4l (main)'),
    ('paired_summation', 'Paired Summation Ratio', 'SuppFig4 (paired_summation)'),
    ('auc', 'PSP AUC', 'SuppFig4 (auc)'),
]
GROUP_B = [
    ('rise_time', 'PSP Rise Time', 'SuppFig4b'),
    ('decay_time', 'PSP Decay Time', 'SuppFig4e'),
    ('half_width', 'PSP Half-width', 'not shown'),
    ('time_to_peak', 'PSP Time to Peak', 'SuppFig4a'),
    ('psp_rise_time_10_90', 'PSP Rise Time 10-90%', 'SuppFig4c'),
]
# psp_spectral_centroid and psp_bandwidth_90 removed: see run_rev_panels.py LAYOUT
GROUP_C = [
    ('kurtosis', 'PSP Kurtosis', 'SuppFig4i'),
    ('psp_decay_tau', 'PSP Decay Tau', 'not shown'),
    ('skewness', 'PSP Skewness', 'not shown'),
    ('symmetry_index', 'PSP Symmetry Index', 'SuppFig4h'),
    ('initial_slope', 'PSP Initial Slope', 'SuppFig4g'),
]

NON_MIN_PAIRS_A = [('initial', 'degradation'), ('recovery', 'final')]
PAIRS_B = [('initial', 'degradation'), ('initial', 'final')]
PAIRS_C = PAIRS_B
ONE_SAMPLE_PHASES_A = ['initial', 'degradation', 'minimum', 'recovery', 'final']


def sig_mark(p):
    if not np.isfinite(p):
        return ''
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'n.s.'


def one_sample_test_vs_zero(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n < MIN_N:
        return dict(n=n, test='', stat=np.nan, p=np.nan, note='insufficient data')
    if np.allclose(vals, 0.0):
        return dict(n=n, test='', stat=np.nan, p=np.nan, note='all-zero (no variability)')
    try:
        p_norm = stats.shapiro(vals)[1] if n >= 3 else 0.0
    except Exception:
        p_norm = 0.0
    try:
        if p_norm > 0.05:
            stat, p = stats.ttest_1samp(vals, popmean=0.0)
            test_name = 'one-sample t-test'
        else:
            stat, p = stats.wilcoxon(vals)
            test_name = 'Wilcoxon signed-rank (vs 0)'
    except Exception as e:
        return dict(n=n, test='', stat=np.nan, p=np.nan, note=f'test failed: {e}')
    return dict(n=n, test=test_name, stat=float(stat), p=float(p), note='')


def paired_test(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    if n < MIN_N:
        return dict(n=n, test='', stat=np.nan, p=np.nan, note='insufficient data')
    diff = a - b
    if np.allclose(diff, 0.0):
        return dict(n=n, test='', stat=np.nan, p=np.nan, note='no variability (a==b for all pairs)')
    try:
        p_norm = stats.shapiro(diff)[1] if n >= 3 else 0.0
    except Exception:
        p_norm = 0.0
    try:
        if p_norm > 0.05:
            stat, p = stats.ttest_rel(a, b)
            test_name = 'paired t-test'
        else:
            stat, p = stats.wilcoxon(a, b)
            test_name = 'Wilcoxon signed-rank'
    except Exception as e:
        return dict(n=n, test='', stat=np.nan, p=np.nan, note=f'test failed: {e}')
    return dict(n=n, test=test_name, stat=float(stat), p=float(p), note='')


def _phase_values(df, metric_col, ph):
    if metric_col not in df.columns:
        return np.array([])
    return df.loc[df['phase'] == ph, metric_col].dropna().values


def _paired_values(df, metric_col, ph_a, ph_b):
    if metric_col not in df.columns:
        return None, None
    piv = df.pivot_table(index='repeat', columns='phase', values=metric_col, aggfunc='mean')
    if ph_a not in piv.columns or ph_b not in piv.columns:
        return None, None
    sub = piv[[ph_a, ph_b]].dropna(axis=0, how='any')
    return sub[ph_a].values, sub[ph_b].values


def main():
    data = fb.load_all()
    rows = []

    def add_row(group, metric_col, label, panel, conn, kind, comparison, r):
        rows.append(dict(group=group, metric=metric_col, label=label, panel=panel, conn=conn,
                          psp=CONN_PSP[conn], kind=kind, comparison=comparison, n=r['n'],
                          test=r['test'], stat=r['stat'], p=r['p'], sig=sig_mark(r['p']), note=r['note']))

    for metric_col, label, panel in GROUP_A:
        for short in CONN_SHORTS:
            df = data.get(short, pd.DataFrame())
            if not len(df):
                continue
            for ph in ONE_SAMPLE_PHASES_A:
                vals = _phase_values(df, metric_col, ph)
                r = one_sample_test_vs_zero(vals) if len(vals) else dict(n=0, test='', stat=np.nan, p=np.nan, note='phase missing')
                add_row('A', metric_col, label, panel, short, 'one_sample_vs_0', ph, r)
            for ph_a, ph_b in NON_MIN_PAIRS_A:
                va, vb = _paired_values(df, metric_col, ph_a, ph_b)
                r = paired_test(va, vb) if va is not None else dict(n=0, test='', stat=np.nan, p=np.nan, note='phase missing')
                add_row('A', metric_col, label, panel, short, 'paired', f'{ph_a} vs {ph_b}', r)

    for metric_col, label, panel in GROUP_B:
        for short in CONN_SHORTS:
            df = data.get(short, pd.DataFrame())
            if not len(df):
                continue
            for ph_a, ph_b in PAIRS_B:
                va, vb = _paired_values(df, metric_col, ph_a, ph_b)
                r = paired_test(va, vb) if va is not None else dict(n=0, test='', stat=np.nan, p=np.nan, note='phase missing')
                add_row('B', metric_col, label, panel, short, 'paired', f'{ph_a} vs {ph_b}', r)

    for metric_col, label, panel in GROUP_C:
        for short in CONN_SHORTS:
            df = data.get(short, pd.DataFrame())
            if not len(df):
                continue
            for ph_a, ph_b in PAIRS_C:
                va, vb = _paired_values(df, metric_col, ph_a, ph_b)
                r = paired_test(va, vb) if va is not None else dict(n=0, test='', stat=np.nan, p=np.nan, note='phase missing')
                add_row('C', metric_col, label, panel, short, 'paired', f'{ph_a} vs {ph_b}', r)

    out_df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, 'figure4_stats_summary.csv')
    out_df.to_csv(csv_path, index=False)
    print('Saved:', csv_path)

    def fmt_result(row):
        if row['n'] < MIN_N or not np.isfinite(row['p']):
            tag = row['note'] if row['note'] else 'insufficient'
            return f"{row['comparison']}: n={int(row['n'])} ({tag})"
        p_str = '<0.001' if row['p'] < 0.001 else f"={row['p']:.3f}"
        return f"{row['comparison']}: {row['test']}, n={int(row['n'])}, p{p_str} {row['sig']}"

    lines = []
    lines.append('Statistical inference for Figure 4 and Supplementary Figure 4/5/6 phase-dependent panels.')
    lines.append('All tests use only paired/one-sample t-tests or their non-parametric counterparts '
                 '(Wilcoxon signed-rank test), with a Shapiro-Wilk normality pre-check on the relevant '
                 'values (raw values for one-sample tests, paired differences for paired tests) selecting '
                 'the parametric vs non-parametric test, matched by repeat_index throughout.')
    lines.append('')
    lines.append('=== Group A: PSP-existence metrics (amplitude, energy, paired-stim max amplitude, '
                 'terminal AP peak, paired summation, AUC) ===')
    lines.append('(A1-A2) One-sample test vs mu=0 at each phase: establishes a genuine non-zero PSP at '
                 'Initial/Degradation/Recovery/Final, and confirms transmission failure (non-significant, '
                 'statistically indistinguishable from 0) at Minimum.')
    lines.append('(A3) Paired Initial vs Degradation: tests whether the continuous/dynamic CSDS model '
                 '(unlike the discrete MY+/MY- grouping in Section_3) already produces a significant, '
                 'graded demyelination effect before reaching the Minimum phase.')
    lines.append('(A4) Paired Recovery vs Final: symmetric check that remyelination is also a graded, '
                 'measurable process rather than an abrupt jump back to baseline.')
    lines.append('')
    for metric_col, label, panel in GROUP_A:
        sub = out_df[(out_df['group'] == 'A') & (out_df['metric'] == metric_col)]
        if len(sub) == 0:
            continue
        conn_parts = []
        for short in CONN_SHORTS:
            csub = sub[sub['conn'] == short]
            os_parts = [fmt_result(row) for _, row in csub[csub['kind'] == 'one_sample_vs_0'].iterrows()]
            pd_parts = [fmt_result(row) for _, row in csub[csub['kind'] == 'paired'].iterrows()]
            piece = f"{short} [vs 0: " + '; '.join(os_parts) + '] [paired: ' + '; '.join(pd_parts) + ']'
            conn_parts.append(piece)
        lines.append(f"{label} [{panel}]: " + '; '.join(conn_parts))
    lines.append('')
    lines.append('=== Group B: kinetics metrics moved to Supplementary Figure 4 (rise_time, decay_time, '
                 'half_width, time_to_peak, 10-90% rise time) ===')
    lines.append('Minimum-phase values for these metrics are a detection-floor placeholder (hard-set to 0 '
                 'when amplitude<=0.1 mV; see Methods), not real decay/rise kinetics, so comparisons '
                 'involving Minimum are not reported (would be trivially "significant" against a placeholder '
                 'rather than reflecting genuine kinetics). Only two paired comparisons among genuinely '
                 'measured phases: Initial vs Degradation (early graded kinetic change, if any) and Initial '
                 'vs Final (net reversibility / negative-control check that intrinsic synaptic kinetics, '
                 'fixed by the constant Exp2Syn tau1/tau2, are not confounded with axonal myelin state).')
    lines.append('')
    for metric_col, label, panel in GROUP_B:
        sub = out_df[(out_df['group'] == 'B') & (out_df['metric'] == metric_col)]
        if len(sub) == 0:
            continue
        conn_parts = []
        for short in CONN_SHORTS:
            csub = sub[sub['conn'] == short]
            parts = [fmt_result(row) for _, row in csub.iterrows()]
            conn_parts.append(f"{short} [" + '; '.join(parts) + ']')
        lines.append(f"{label} [{panel}]: " + '; '.join(conn_parts))
    lines.append('')
    lines.append('=== Group C: S3-style waveform-shape / time-frequency metrics (Supplementary Fig 4h-n) ===')
    lines.append('Same Minimum-phase gating logic as Group B: these metrics are NaN (undefined) at Minimum '
                 'because single-stimulus amplitude falls below the 0.1 mV detection floor there, but are '
                 'genuinely measured at Initial/Degradation/Recovery/Final, so the same two paired comparisons '
                 'are reported: Initial vs Degradation and Initial vs Final.')
    lines.append('')
    for metric_col, label, panel in GROUP_C:
        sub = out_df[(out_df['group'] == 'C') & (out_df['metric'] == metric_col)]
        if len(sub) == 0:
            continue
        conn_parts = []
        for short in CONN_SHORTS:
            csub = sub[sub['conn'] == short]
            parts = [fmt_result(row) for _, row in csub.iterrows()]
            conn_parts.append(f"{short} [" + '; '.join(parts) + ']')
        lines.append(f"{label} [{panel}]: " + '; '.join(conn_parts))

    caption_txt = '\n'.join(lines)
    caption_path = os.path.join(OUT_DIR, 'figure4_stats_captions.txt')
    with open(caption_path, 'w', encoding='utf-8') as f:
        f.write(caption_txt)
    print('Saved:', caption_path)


if __name__ == '__main__':
    main()
