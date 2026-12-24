# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd

BASE_DIR = os.environ.get('S4_BASE_DIR', 'results/two_cell_dynamic')
if not os.path.isdir(BASE_DIR):
    raise FileNotFoundError(
        f"BASE_DIR不存在: {BASE_DIR}\n请确保本文件与figure4_build.py/"
        f"_compute_s3_style_extended_metrics.py指向同一个会话目录，避免产出与"
        f"Figure 4主数据不同批次的corrected_single_stim_metrics.csv。"
    )
N_REPEATS = 8
STIM_START_BY_PHASE = {'initial': 100, 'degradation': 600, 'minimum': 1100, 'recovery': 1600, 'final': 2100}
RESPONSE_DURATION = 150.0

CONN_TYPES = [
    ('pyramidal_to_pyramidal', 'P-P', True),
    ('pyramidal_to_interneuron', 'P-I', True),
    ('interneuron_to_pyramidal', 'I-P', False),
    ('interneuron_to_interneuron', 'I-I', False),
]


def detect_first_jump_time(t, v, stim_start, search_from_offset_ms=3.0, zscore_mult=8.0, min_abs=0.02):
    mask = t >= (stim_start + search_from_offset_ms)
    if np.sum(mask) < 5:
        return None
    t_s = t[mask]
    v_s = v[mask]
    dv = np.diff(v_s)
    d2v = np.diff(dv)
    if len(d2v) < 5:
        return None
    mad = np.median(np.abs(d2v - np.median(d2v))) * 1.4826  # robust std via MAD
    thresh = max(zscore_mult * mad, min_abs)
    outliers = np.where(np.abs(d2v) > thresh)[0]
    if len(outliers) == 0:
        return None
    j = outliers[0] + 1
    return float(t_s[j])


def load_post_trace(rep_dir):
    """Whole-run post-synaptic trace (t, v) of one repeat, float32 as stored in the full-mode npz.  Light-mode runs
    (S4_LIGHTWEIGHT_SWEEP=1) do not write membrane_potential_timeseries_plotdata.npz; continuous_dynamics.pkl holds the
    same arrays (t, v_post) in float64."""
    npz_path = os.path.join(rep_dir, 'membrane_potential_timeseries_plotdata.npz')
    if os.path.exists(npz_path):
        d = np.load(npz_path, allow_pickle=True)
        for i in range(5):
            lk = f'ax_0_line_{i}_label'
            if lk in d.files and str(d[lk][0]) == 'Post-synaptic':
                return d[f'ax_0_line_{i}_x'], d[f'ax_0_line_{i}_y']
    pkl_path = os.path.join(rep_dir, 'continuous_dynamics.pkl')
    if os.path.exists(pkl_path):
        import pickle
        with open(pkl_path, 'rb') as f:
            cd = pickle.load(f)
        if isinstance(cd, dict) and cd.get('t') is not None and cd.get('v_post') is not None:
            return np.asarray(cd['t'], dtype=np.float32), np.asarray(cd['v_post'], dtype=np.float32)
    return None, None


def analyze_psp_reimpl(t, v, baseline_win, stim_start, is_epsp, response_duration=RESPONSE_DURATION):
    b_lo, b_hi = baseline_win
    bmask = (t >= b_lo) & (t <= b_hi)
    baseline = float(np.mean(v[bmask])) if np.any(bmask) else float(v[0])

    r_end = stim_start + response_duration
    rmask = (t >= stim_start) & (t <= r_end)
    v_r = v[rmask]
    t_r = t[rmask]
    if len(v_r) == 0:
        return None

    v_shift_r = v_r - baseline
    peak_search_mask = t_r >= (stim_start + 1.0)
    if not np.any(peak_search_mask):
        return None
    v_fp = v_shift_r[peak_search_mask]
    t_fp = t_r[peak_search_mask]
    local_idx = int(np.argmax(v_fp)) if is_epsp else int(np.argmin(v_fp))
    peak_value = float(v_fp[local_idx] + baseline)
    peak_time = float(t_fp[local_idx])
    cand = np.where(t_r == peak_time)[0]
    peak_idx = int(cand[0]) if len(cand) else int(np.argmin(np.abs(t_r - peak_time)))

    amplitude = float(max(0.0, (peak_value - baseline) if is_epsp else (baseline - peak_value)))
    time_to_peak = (peak_time - stim_start) if amplitude > 0.1 else np.nan

    rise_time = 0.0
    decay_time = half_width = np.nan
    v_shift = v_shift_r
    if amplitude > 0.1:
        if is_epsp:
            rise_mask = v_shift[:peak_idx + 1] >= 0.1 * amplitude
            decay_mask = v_shift[peak_idx:] >= 0.37 * amplitude
        else:
            rise_mask = v_shift[:peak_idx + 1] <= -0.1 * amplitude
            decay_mask = v_shift[peak_idx:] <= -0.37 * amplitude
        if np.any(rise_mask):
            rise_time = t_r[peak_idx] - t_r[np.where(rise_mask)[0][0]]
        if np.any(decay_mask):
            decay_idx_rel = np.where(decay_mask)[0]
            if decay_idx_rel[-1] < len(decay_mask) - 1:
                decay_time = t_r[peak_idx + decay_idx_rel[-1]] - t_r[peak_idx]
        half_amp = amplitude / 2
        hw_mask = (v_shift >= half_amp) if is_epsp else (v_shift <= -half_amp)
        if np.any(hw_mask):
            hw_idx = np.where(hw_mask)[0]
            if hw_idx[-1] < len(v_shift) - 1:
                half_width = t_r[hw_idx[-1]] - t_r[hw_idx[0]]

    auc = float(np.trapezoid(np.abs(v_shift_r), t_r))
    energy = float(np.trapezoid(v_shift_r ** 2, t_r))

    return dict(amplitude=amplitude, rise_time=rise_time, decay_time=decay_time,
                half_width=half_width, time_to_peak=time_to_peak, peak_time=peak_time,
                auc=auc, energy=energy, baseline=baseline)


def main():
    rows = []
    for folder, short, is_epsp in CONN_TYPES:
        for r in range(1, N_REPEATS + 1):
            rep_dir = os.path.join(BASE_DIR, folder, f'repeat_{r}')
            xlsx_path = os.path.join(rep_dir, 'single_stim_results.xlsx')
            if not os.path.exists(xlsx_path):
                continue
            t_full, v_full = load_post_trace(rep_dir)
            orig_df = pd.read_excel(xlsx_path).set_index('phase')
            myelin_df = orig_df['myelin_index'] if 'myelin_index' in orig_df.columns else None

            phase_npz_path = os.path.join(rep_dir, f'single_psp_phase_comparison_repeat_{r}_plotdata.npz')
            phase_fallback = None
            if t_full is None and os.path.exists(phase_npz_path):
                dph = np.load(phase_npz_path, allow_pickle=True)
                phase_fallback = {}
                for i in range(5):
                    lk = f'ax_0_line_{i}_label'
                    if lk in dph.files:
                        lbl = str(dph[lk][0]).lower()
                        phase_fallback[lbl] = (dph[f'ax_0_line_{i}_x'], dph[f'ax_0_line_{i}_y'])
            if t_full is None and phase_fallback is None:
                continue

            for phase, stim_start in STIM_START_BY_PHASE.items():
                if t_full is not None:
                    win_mask = (t_full >= stim_start + 1) & (t_full <= stim_start + RESPONSE_DURATION)
                    if not np.any(win_mask):
                        continue
                    jump_t = detect_first_jump_time(t_full[win_mask], v_full[win_mask], stim_start)
                    full_mask = (t_full >= stim_start - 5) & (t_full <= stim_start + RESPONSE_DURATION)
                    t_win = t_full[full_mask]
                    v_win = v_full[full_mask]
                else:
                    if phase not in phase_fallback:
                        continue
                    t_rel, v_rel = phase_fallback[phase]  # t_rel already stim-aligned (0 = stim time)
                    t_win = t_rel + stim_start
                    v_win = v_rel
                    win_mask_rel = (t_win >= stim_start + 1) & (t_win <= stim_start + RESPONSE_DURATION)
                    jump_t = detect_first_jump_time(t_win[win_mask_rel], v_win[win_mask_rel], stim_start) if np.any(win_mask_rel) else None

                res_orig_window = analyze_psp_reimpl(t_win, v_win, (stim_start - 5, stim_start - 1), stim_start, is_epsp)

                truncated = jump_t is not None
                if truncated:
                    trunc_end = jump_t - 0.5
                    tmask2 = t_win <= trunc_end
                    res_corr = analyze_psp_reimpl(t_win[tmask2], v_win[tmask2], (stim_start - 5, stim_start - 1),
                                                   stim_start, is_epsp,
                                                   response_duration=trunc_end - stim_start)
                else:
                    res_corr = res_orig_window

                if res_orig_window is None or res_corr is None:
                    continue

                orig_amp_xlsx = float(orig_df.loc[phase, 'amplitude']) if phase in orig_df.index else np.nan
                myelin_idx_val = float(myelin_df.loc[phase]) if myelin_df is not None and phase in myelin_df.index else np.nan

                rows.append({
                    'conn': short, 'repeat': r, 'phase': phase, 'myelin_index': myelin_idx_val,
                    'jump_detected_at_ms_post_stim': (jump_t - stim_start) if truncated else np.nan,
                    'stored_xlsx_amplitude': orig_amp_xlsx,
                    'reimpl_amplitude_uncorrected': res_orig_window['amplitude'],
                    'amplitude': res_corr['amplitude'],
                    'rise_time': res_corr['rise_time'],
                    'decay_time': res_corr['decay_time'],
                    'half_width': res_corr['half_width'],
                    'time_to_peak': res_corr['time_to_peak'],
                    'auc': res_corr['auc'],
                    'energy': res_corr['energy'],
                    'was_truncated': truncated,
                })

    df = pd.DataFrame(rows)
    pd.set_option('display.width', 160)
    pd.set_option('display.max_rows', 300)

    df['amp_reproduction_err'] = (df['reimpl_amplitude_uncorrected'] - df['stored_xlsx_amplitude']).abs()
    print('=== 复现算法校验（未截断时 reimpl vs xlsx 原始值，误差应接近0） ===')
    print(df.groupby('conn')['amp_reproduction_err'].agg(['mean', 'max']))

    affected = df[df['was_truncated']]
    print(f'\n=== 共 {len(affected)} 条 trace 检测到伪迹并做了截断修正 ===')
    print(affected[['conn', 'phase', 'repeat', 'jump_detected_at_ms_post_stim',
                     'reimpl_amplitude_uncorrected', 'amplitude', 'time_to_peak']].to_string(index=False))

    print('\n=== 按 (conn, phase) 分组：修正前后 amplitude 均值对比 ===')
    summary = df.groupby(['conn', 'phase']).agg(
        n=('repeat', 'count'),
        n_truncated=('was_truncated', 'sum'),
        amp_before_mean=('reimpl_amplitude_uncorrected', 'mean'),
        amp_after_mean=('amplitude', 'mean'),
    ).reset_index()
    summary['amp_pct_change'] = 100 * (summary['amp_after_mean'] - summary['amp_before_mean']) / summary['amp_before_mean'].replace(0, np.nan)
    print(summary.to_string(index=False))

    out_csv = os.path.join(os.path.dirname(__file__), 'corrected_single_stim_metrics.csv')
    df.to_csv(out_csv, index=False)
    print(f'\nSaved corrected metrics to {out_csv}')


if __name__ == '__main__':
    main()
