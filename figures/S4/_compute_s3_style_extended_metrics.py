# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
from scipy import stats as _stats, signal as _signal
from scipy.optimize import curve_fit

from _reanalyze_myelin_jump_artifact import (
    BASE_DIR, N_REPEATS, STIM_START_BY_PHASE, RESPONSE_DURATION, CONN_TYPES,
    detect_first_jump_time, analyze_psp_reimpl, load_post_trace,
)

AMP_GATE = 0.1


def compute_extended_metrics(t_r, v_shift_r, peak_idx, amplitude, is_epsp, dt):
    out = dict(skewness=np.nan, kurtosis=np.nan, symmetry_index=np.nan,
               initial_slope=np.nan, recovery_rate=np.nan,
               psp_decay_tau=np.nan, psp_characteristic_freq=np.nan,
               psp_rise_time_10_90=np.nan, psp_rise_freq=np.nan,
               psp_spectral_centroid=np.nan, psp_bandwidth_90=np.nan,
               psp_freq_low=np.nan, psp_freq_high=np.nan)
    if len(v_shift_r) <= 5 or amplitude <= AMP_GATE:
        return out

    try:
        out['skewness'] = float(_stats.skew(v_shift_r))
        out['kurtosis'] = float(_stats.kurtosis(v_shift_r))
    except Exception:
        pass

    if 0 < peak_idx < len(v_shift_r) - 1:
        try:
            left, right = v_shift_r[:peak_idx], v_shift_r[peak_idx:]
            min_len = min(len(left), len(right))
            if min_len > 1:
                left_flipped = left[-min_len:][::-1]
                right_seg = right[:min_len]
                corr = np.corrcoef(left_flipped, right_seg)[0, 1]
                out['symmetry_index'] = float(corr) if np.isfinite(corr) else 0.0
        except Exception:
            pass

    try:
        rise_sig = v_shift_r[:peak_idx + 1]
        rise_t = t_r[:peak_idx + 1]
        amp_abs = abs(amplitude)
        if len(rise_sig) >= 2 and amp_abs > 0:
            t_fine2 = np.linspace(rise_t[0], rise_t[-1], max(200, len(rise_sig) * 4))
            v_fine2 = np.interp(t_fine2, rise_t, rise_sig)
            signed_amp = amplitude if is_epsp else -amplitude
            th10s, th50s = 0.10 * signed_amp, 0.50 * signed_amp
            if is_epsp:
                i10s = np.where(v_fine2 >= th10s)[0]
                i50s = np.where(v_fine2 >= th50s)[0]
            else:
                i10s = np.where(v_fine2 <= th10s)[0]
                i50s = np.where(v_fine2 <= th50s)[0]
            if len(i10s) > 0 and len(i50s) > 0 and t_fine2[i50s[0]] > t_fine2[i10s[0]]:
                out['initial_slope'] = float(
                    (v_fine2[i50s[0]] - v_fine2[i10s[0]]) / (t_fine2[i50s[0]] - t_fine2[i10s[0]]))
    except Exception:
        pass

    MIN_DECAY_WINDOW_MS = 15.0
    MIN_R2 = 0.80
    if peak_idx < len(v_shift_r) - 5:
        try:
            decay_sig = v_shift_r[peak_idx:]
            decay_t_rel = t_r[peak_idx:] - t_r[peak_idx]
            decay_window = float(decay_t_rel[-1])
            if decay_window >= MIN_DECAY_WINDOW_MS:
                amp0 = float(decay_sig[0])
                tau_hi = max(500.0, decay_window * 20.0)

                def _decay_model(t, tau, offset):
                    return amp0 * np.exp(-t / tau) + offset

                popt, _ = curve_fit(_decay_model, decay_t_rel, decay_sig, p0=[max(decay_window, 5.0), 0.0],
                                     maxfev=5000, bounds=([0.5, -5.0], [tau_hi, 5.0]))
                tau_fit = float(popt[0])
                resid = decay_sig - _decay_model(decay_t_rel, *popt)
                ss_res = float(np.sum(resid ** 2))
                ss_tot = float(np.sum((decay_sig - np.mean(decay_sig)) ** 2))
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
                if np.isfinite(r2) and r2 >= MIN_R2 and tau_fit <= decay_window * 4.0:
                    out['psp_decay_tau'] = tau_fit
                    out['psp_characteristic_freq'] = float(1000.0 / (2 * np.pi * tau_fit))
                    out['recovery_rate'] = float(amplitude / tau_fit)
        except Exception:
            pass

    try:
        rise_sig = v_shift_r[:peak_idx + 1]
        rise_t = t_r[:peak_idx + 1]
        rs = rise_sig if is_epsp else -rise_sig
        amp_abs = abs(amplitude)
        if len(rs) >= 2 and amp_abs > 0:
            t_fine = np.linspace(rise_t[0], rise_t[-1], max(200, len(rs) * 4))
            v_fine = np.interp(t_fine, rise_t, rs)
            th10, th90 = 0.10 * amp_abs, 0.90 * amp_abs
            i10 = np.where(v_fine >= th10)[0]
            i90 = np.where(v_fine >= th90)[0]
            if len(i10) > 0 and len(i90) > 0:
                rt = t_fine[i90[0]] - t_fine[i10[0]]
                if rt >= 0:
                    out['psp_rise_time_10_90'] = float(rt)
                    out['psp_rise_freq'] = float(1000.0 / (4 * rt)) if rt > 0 else np.nan
    except Exception:
        pass

    try:
        if len(v_shift_r) > 20:
            fs = 1.0 / dt
            nperseg = int(min(max(len(v_shift_r) // 2, 64), fs / 0.5, 1024))
            nperseg = 2 ** int(np.log2(max(nperseg, 64)))
            nperseg = min(max(nperseg, 64), len(v_shift_r))
            if nperseg >= 64:
                freqs, psd = _signal.welch(v_shift_r, fs, nperseg=nperseg,
                                            noverlap=nperseg // 2, window='hann', scaling='density')
                if len(psd) > 0 and np.sum(psd) > 0:
                    out['psp_spectral_centroid'] = float(np.sum(freqs * psd) / np.sum(psd))
                    cum = np.cumsum(psd) / np.sum(psd)
                    lo_idx = np.where(cum >= 0.05)[0]
                    hi_idx = np.where(cum >= 0.95)[0]
                    if len(lo_idx) > 0 and len(hi_idx) > 0:
                        f_lo, f_hi = freqs[lo_idx[0]], freqs[hi_idx[0]]
                        out['psp_freq_low'] = float(f_lo)
                        out['psp_freq_high'] = float(f_hi)
                        out['psp_bandwidth_90'] = float(f_hi - f_lo)
    except Exception:
        pass

    return out


def main():
    rows = []
    for folder, short, is_epsp in CONN_TYPES:
        for r in range(1, N_REPEATS + 1):
            rep_dir = os.path.join(BASE_DIR, folder, f'repeat_{r}')
            xlsx_path = os.path.join(rep_dir, 'single_stim_results.xlsx')
            if not os.path.exists(xlsx_path):
                continue
            t_full, v_full = load_post_trace(rep_dir)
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

            orig_df = pd.read_excel(xlsx_path).set_index('phase')
            myelin_df = orig_df['myelin_index'] if 'myelin_index' in orig_df.columns else None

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
                    t_rel, v_rel = phase_fallback[phase]
                    t_win = t_rel + stim_start
                    v_win = v_rel
                    win_mask_rel = (t_win >= stim_start + 1) & (t_win <= stim_start + RESPONSE_DURATION)
                    jump_t = detect_first_jump_time(t_win[win_mask_rel], v_win[win_mask_rel], stim_start) if np.any(win_mask_rel) else None

                if os.environ.get('S4_NO_JUMP_CORRECTION') == '1':  # untruncated version (see figure4_build.py)
                    jump_t = None
                if jump_t is not None:
                    trunc_end = jump_t - 0.5
                    tmask2 = t_win <= trunc_end
                    t_use, v_use = t_win[tmask2], v_win[tmask2]
                    resp_dur = trunc_end - stim_start
                else:
                    t_use, v_use = t_win, v_win
                    resp_dur = RESPONSE_DURATION

                res = analyze_psp_reimpl(t_use, v_use, (stim_start - 5, stim_start - 1), stim_start, is_epsp,
                                          response_duration=resp_dur)
                if res is None:
                    continue

                b_lo, b_hi = stim_start - 5, stim_start - 1
                bmask = (t_use >= b_lo) & (t_use <= b_hi)
                baseline = float(np.mean(v_use[bmask])) if np.any(bmask) else float(v_use[0])
                r_end = stim_start + resp_dur
                rmask = (t_use >= stim_start) & (t_use <= r_end)
                v_r = v_use[rmask]
                t_r = t_use[rmask]
                if len(v_r) == 0:
                    continue
                v_shift_r = v_r - baseline
                dt = float(np.median(np.diff(t_r))) if len(t_r) > 1 else 0.05
                peak_time = res['peak_time']
                cand = np.where(t_r == peak_time)[0]
                peak_idx = int(cand[0]) if len(cand) else int(np.argmin(np.abs(t_r - peak_time)))

                ext = compute_extended_metrics(t_r, v_shift_r, peak_idx, res['amplitude'], is_epsp, dt)

                myelin_idx_val = float(myelin_df.loc[phase]) if myelin_df is not None and phase in myelin_df.index else np.nan
                row = {'conn': short, 'repeat': r, 'phase': phase, 'myelin_index': myelin_idx_val,
                       'amplitude': res['amplitude']}
                row.update(ext)
                rows.append(row)

    df = pd.DataFrame(rows)
    out_path = os.path.join(os.path.dirname(__file__), 's3_style_extended_metrics.csv')
    df.to_csv(out_path, index=False)
    print(f'Saved {len(df)} rows to {out_path}')
    print(df.groupby(['conn', 'phase'])[['kurtosis', 'psp_spectral_centroid', 'psp_decay_tau']].mean())


if __name__ == '__main__':
    main()
