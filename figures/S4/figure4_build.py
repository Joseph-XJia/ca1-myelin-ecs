# -*- coding: utf-8 -*-

import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import _tiff_export_patch
import _fixed_height_patch  # noqa: F401
from matplotlib import patches as mpatches
from matplotlib import cbook as mcbook
from matplotlib import gridspec
from scipy import stats as _stats
from scipy.signal import savgol_filter
from _s4_phase_records import KEYS, PHASES, REPEATS, check_grid, load_phase_records

mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Arial']
mpl.rcParams['font.size'] = 7
mpl.rcParams['font.weight'] = 'bold'
mpl.rcParams['axes.labelweight'] = 'bold'

BASE_DIR = os.environ.get('S4_BASE_DIR', 'results/two_cell_dynamic')
if not os.path.isdir(BASE_DIR):
    raise FileNotFoundError(
        f"BASE_DIR不存在，无法复现Figure 4: {BASE_DIR}\n"
        f"请检查Section_4/results/下现存的会话目录，并确保本文件与"
        f"_reanalyze_myelin_jump_artifact.py/_compute_s3_style_extended_metrics.py指向同一个。"
    )
OUT_DIR = os.environ.get('FIG_OUT_DIR', 'figures_out')
os.makedirs(OUT_DIR, exist_ok=True)

N_REPEATS = len(REPEATS)
PHASE_LABELS = ['Initial', 'Degrad.', 'Minimum', 'Recovery', 'Final']
PHASE_X = np.arange(1, 6)

PHASE_COLORS = {
    'initial': '#8FA8C7',
    'degradation': '#D8B384',
    'minimum': '#C97B63',
    'recovery': '#5E9C9C',
    'final': '#8778A3',
}


def add_phase_bg_bands(ax, alpha=0.16, half_width=0.5):
    xlim = ax.get_xlim()
    for i, ph in enumerate(PHASES):
        x0 = PHASE_X[i] - half_width
        x1 = PHASE_X[i] + half_width
        ax.axvspan(x0, x1, facecolor=PHASE_COLORS[ph], alpha=alpha, edgecolor='none',
                   linewidth=0, zorder=0, antialiased=False)
    ax.set_xlim(xlim)

CONN_TYPES = [
    ('pyramidal_to_pyramidal', 'P-P', 'EPSP', '#4472C4', 's'),
    ('pyramidal_to_interneuron', 'P-I', 'EPSP', '#F39C12', 'D'),
    ('interneuron_to_pyramidal', 'I-P', 'IPSP', '#9C27B0', 'P'),
    ('interneuron_to_interneuron', 'I-I', 'IPSP', '#E74C3C', 'v'),
]
EPSP_TYPES = [c for c in CONN_TYPES if c[2] == 'EPSP']
IPSP_TYPES = [c for c in CONN_TYPES if c[2] == 'IPSP']

LW_SPINE = 1.0
LW_MINOR = 0.75
FIGSIZE = (3.0, 3.0)


def bold_ticks(ax):
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')


def style_axes(ax, box_aspect=True):
    for spine in ('top', 'bottom', 'left', 'right'):
        ax.spines[spine].set_color('black')
        ax.spines[spine].set_linewidth(LW_SPINE)
    bold_ticks(ax)
    if box_aspect:
        ax.set_box_aspect(1)


_CORRECTED_METRICS_PATH = os.path.join(os.path.dirname(__file__), 'corrected_single_stim_metrics.csv')
_CORRECTED_METRICS_COLS = ['amplitude', 'rise_time', 'decay_time', 'half_width', 'time_to_peak', 'auc', 'energy']


def _load_corrected_metrics():
    # S4_NO_JUMP_CORRECTION=1: use the untruncated values of the original xlsx
    if os.environ.get('S4_NO_JUMP_CORRECTION', '1') == '1' or not os.path.exists(_CORRECTED_METRICS_PATH):
        return None
    df = pd.read_csv(_CORRECTED_METRICS_PATH)
    df = df.set_index(['conn', 'repeat', 'phase'])
    return df


_CORRECTED_METRICS_DF = _load_corrected_metrics()

_EXT_METRICS_PATH = os.path.join(os.path.dirname(__file__), 's3_style_extended_metrics.csv')
_EXT_METRICS_COLS = ['skewness', 'kurtosis', 'symmetry_index', 'initial_slope', 'recovery_rate',
                      'psp_decay_tau', 'psp_characteristic_freq', 'psp_rise_time_10_90',
                      'psp_rise_freq', 'psp_spectral_centroid', 'psp_bandwidth_90',
                      'psp_freq_low', 'psp_freq_high']


def _load_ext_metrics():
    if not os.path.exists(_EXT_METRICS_PATH):
        return None
    df = pd.read_csv(_EXT_METRICS_PATH)
    return df.set_index(['conn', 'repeat', 'phase'])


_EXT_METRICS_DF = _load_ext_metrics()

_PAIRED_REBASE_PATH = os.path.join(os.path.dirname(__file__), 'paired_metrics_rebaselined.csv')
_PAIRED_REBASE_COLS = {'paired_summation': 'summation', 'paired_max_amplitude': 'max_amplitude',
                       'total_auc': 'total_auc', 'total_energy': 'total_energy'}


def _load_paired_rebaselined():
    """Optional independent recomputation; it must agree with the simulation's single-stimulus baseline."""
    if os.environ.get('S4_PAIRED_BASELINE') != 'single':
        return None
    if not os.path.exists(_PAIRED_REBASE_PATH):
        raise FileNotFoundError(f'S4_PAIRED_BASELINE=single but {_PAIRED_REBASE_PATH} is missing; run _rebaseline_paired_metrics.py')
    return pd.read_csv(_PAIRED_REBASE_PATH).set_index(['conn', 'repeat', 'phase'])


_PAIRED_REBASE_DF = _load_paired_rebaselined()


def load_connection(conn_folder, short=None):
    rows = []
    for r in range(1, N_REPEATS + 1):
        rep_dir = os.path.join(BASE_DIR, conn_folder, f'repeat_{r}')
        done_path = os.path.join(rep_dir, 'run_done.json')
        if not os.path.exists(done_path):
            continue
        try:
            single = pd.read_excel(os.path.join(rep_dir, 'single_stim_results.xlsx')).set_index('phase')
            paired = pd.read_excel(os.path.join(rep_dir, 'paired_stim_results.xlsx')).set_index('phase')
            diag = pd.read_csv(os.path.join(rep_dir, 'single_stim_conduction_diagnostics.csv'))
            diag_single = diag[diag['netcon_threshold_mv'].notna()].drop_duplicates('phase', keep='first').set_index('phase')
        except Exception as e:
            raise ValueError(f'Invalid S4 inputs: {rep_dir}') from e
        for ph in PHASES:
            row = {'repeat': r, 'phase': ph}
            if ph in single.index:
                row['amplitude'] = single.loc[ph, 'amplitude']
                row['myelin_index'] = single.loc[ph, 'myelin_index']
                for col in ('energy', 'auc', 'rise_time', 'decay_time', 'half_width', 'time_to_peak'):
                    if col in single.columns:
                        row[col] = single.loc[ph, col]
                if _CORRECTED_METRICS_DF is not None and short is not None:
                    key = (short, r, ph)
                    if key in _CORRECTED_METRICS_DF.index:
                        crow = _CORRECTED_METRICS_DF.loc[key]
                        for col in _CORRECTED_METRICS_COLS:
                            if col in crow:
                                row[col] = float(crow[col]) if pd.notna(crow[col]) else np.nan
            if ph in paired.index:
                row['paired_summation'] = paired.loc[ph, 'summation']
                row['paired_max_amplitude'] = paired.loc[ph, 'max_amplitude']
                for col in ('total_auc', 'total_energy'):
                    if col in paired.columns:
                        row[col] = paired.loc[ph, col]
            if _PAIRED_REBASE_DF is not None and short is not None and (short, r, ph) in _PAIRED_REBASE_DF.index:
                prow = _PAIRED_REBASE_DF.loc[(short, r, ph)]
                for col, src in _PAIRED_REBASE_COLS.items():
                    if not np.isclose(float(prow[src]), float(row[col]), rtol=1e-8, atol=1e-9):
                        raise ValueError(f'Rebaselined value differs: {short} {r} {ph} {col}')
            if ph in diag_single.index:
                row['terminal_ap_peak_mv'] = diag_single.loc[ph, 'terminal_ap_peak_mv']
                row['conduction_margin_mv'] = diag_single.loc[ph, 'conduction_margin_mv']
                row['synaptic_transmission_success'] = diag_single.loc[ph, 'synaptic_transmission_success']
            if _EXT_METRICS_DF is not None and short is not None:
                ext_key = (short, r, ph)
                if ext_key in _EXT_METRICS_DF.index:
                    ext_row = _EXT_METRICS_DF.loc[ext_key]
                    for col in _EXT_METRICS_COLS:
                        if col in ext_row:
                            row[col] = float(ext_row[col]) if pd.notna(ext_row[col]) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def load_all():
    data = {}
    for folder, short, psp, color, marker in CONN_TYPES:
        df = load_connection(folder, short=short)
        n_done = df['repeat'].nunique() if len(df) else 0
        if n_done != N_REPEATS or len(df) != N_REPEATS * len(PHASES):
            raise ValueError(f'Incomplete S4 batch for {short}')
        print(f'{short}: {n_done}/{N_REPEATS} repeats loaded')
        data[short] = df
    if _CORRECTED_METRICS_DF is not None:
        n_corr = int((_CORRECTED_METRICS_DF['was_truncated']).sum()) if 'was_truncated' in _CORRECTED_METRICS_DF.columns else '?'
        print(f'[jump-artifact correction] applied to {n_corr} (conn,repeat,phase) rows '
              f'where a periodic myelin-update artifact fell inside the single-stim analysis window '
              f'(see corrected_single_stim_metrics.csv)')
    return data


# ------------------------------------------------------------------
# ------------------------------------------------------------------
def plot_panel_a(data):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ref = None
    for short, *_ in [(c[1],) for c in CONN_TYPES]:
        if len(data.get(short, pd.DataFrame())):
            ref = data[short]
            break
    if ref is None:
        print('[panel a] no data available, skipped')
        plt.close(fig)
        return
    g = ref.groupby('phase')['myelin_index'].mean().reindex(PHASES)
    ax.plot(PHASE_X, g.values, color='#2C3E50', lw=LW_SPINE, marker='o',
            markersize=4, markerfacecolor='#2C3E50', markeredgecolor='black',
            markeredgewidth=LW_MINOR, zorder=3)
    ax.set_xticks(PHASE_X)
    ax.set_xticklabels(PHASE_LABELS, rotation=30, ha='right')
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(0, 1.08)
    add_phase_bg_bands(ax)
    ax.set_ylabel('Myelin Index (a.u.)', fontsize=7, fontweight='bold')
    ax.set_title('Myelin Dynamics (CSDS)', fontsize=7, fontweight='bold', pad=4)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'Figure4a_myelin_index_dynamics.png'), dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(OUT_DIR, 'Figure4a_myelin_index_dynamics.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved panel (a)')


# ------------------------------------------------------------------
# ------------------------------------------------------------------
def _plot_metric_vs_phase(data, conn_list, metric_col, ylabel, title, out_tag, jitter_width=0.10):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    n = len(conn_list)
    for i, (folder, short, psp, color, marker) in enumerate(conn_list):
        df = data.get(short, pd.DataFrame())
        if not len(df) or metric_col not in df.columns:
            continue
        offset = (i - (n - 1) / 2.0) * jitter_width
        means, sds = [], []
        for ph in PHASES:
            vals = df.loc[df['phase'] == ph, metric_col].dropna().values
            means.append(np.mean(vals) if len(vals) else np.nan)
            sds.append(np.std(vals) if len(vals) else np.nan)
        means = np.array(means)
        sds = np.array(sds)
        xs = PHASE_X + offset
        rng = np.random.default_rng(abs(hash(short)) % (2**32))
        for j, ph in enumerate(PHASES):
            vals = df.loc[df['phase'] == ph, metric_col].dropna().values
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-jitter_width * 0.28, jitter_width * 0.28, size=len(vals))
            ax.scatter(np.full(len(vals), xs[j]) + jitter, vals, s=6, color=color,
                       alpha=0.55, linewidths=0, zorder=2)
        ax.errorbar(xs, means, yerr=sds, color=color, lw=LW_SPINE, marker=marker,
                    markersize=3.2, markerfacecolor=color, markeredgecolor='black',
                    markeredgewidth=LW_MINOR, capsize=1.6, elinewidth=LW_MINOR,
                    label=f'{short} ({psp})', zorder=3)
    ax.set_xticks(PHASE_X)
    ax.set_xticklabels(PHASE_LABELS, rotation=30, ha='right')
    ax.set_xlim(0.5, 5.5)
    add_phase_bg_bands(ax)
    ax.set_ylabel(ylabel, fontsize=7, fontweight='bold')
    ax.set_title(title, fontsize=7, fontweight='bold', pad=4)
    leg = ax.legend(fontsize=6, frameon=True, edgecolor='black', framealpha=0.9,
                     loc='best', handlelength=1.2, borderpad=0.3, labelspacing=0.3)
    for t in leg.get_texts():
        t.set_fontweight('bold')
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f'Figure4{out_tag}.png'), dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(OUT_DIR, f'Figure4{out_tag}.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved panel {out_tag}')


# ------------------------------------------------------------------
# ------------------------------------------------------------------
BOX_GAP = 0.018
BOX_W = 0.052
SUB_OFFSETS = [-0.36, -0.12, 0.12, 0.36]


def _half_box_v(ax, values, x_edge, direction, half_w, facecolor, lw=0.5, zorder=3):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    st = mcbook.boxplot_stats(v, whis=1.5)[0]
    whisker_low, whisker_high = float(st['whislo']), float(st['whishi'])
    x_far = x_edge + direction * half_w
    x_lo, x_hi = (x_edge, x_far) if direction > 0 else (x_far, x_edge)
    ax.plot([x_edge, x_edge], [whisker_low, q1], color='black', linewidth=lw, zorder=zorder)
    ax.plot([x_edge, x_edge], [q3, whisker_high], color='black', linewidth=lw, zorder=zorder)
    rect = mpatches.Rectangle((x_lo, q1), x_hi - x_lo, q3 - q1, linewidth=lw,
                               edgecolor='black', facecolor=facecolor, zorder=zorder)
    ax.add_patch(rect)
    ax.plot([x_lo, x_hi], [med, med], color='black', linewidth=lw, zorder=zorder + 1)


def _sig_bracket_pairs(data, metric_col, ph_a='initial', ph_b='degradation'):
    from scipy import stats as _st
    out = {}
    for _, short, _, _, _ in CONN_TYPES:
        df = data.get(short, pd.DataFrame())
        if not len(df) or metric_col not in df.columns:
            continue
        piv = df.pivot_table(index='repeat', columns='phase', values=metric_col, aggfunc='mean')
        if ph_a not in piv.columns or ph_b not in piv.columns:
            continue
        sub = piv[[ph_a, ph_b]].dropna(axis=0, how='any')
        if len(sub) < 3:
            continue
        a, b = sub[ph_a].values, sub[ph_b].values
        diff = a - b
        if np.allclose(diff, 0.0):
            out[short] = ('n.s.', 1.0)
            continue
        try:
            p_norm = _st.shapiro(diff)[1]
        except Exception:
            p_norm = 0.0
        try:
            _, p = _st.ttest_rel(a, b) if p_norm > 0.05 else _st.wilcoxon(a, b)
        except Exception:
            continue
        mark = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'n.s.'))
        out[short] = (mark, p)
    return out


def _draw_sig_brackets(ax, data, metric_col, base_ylim, ph_a='initial', ph_b='degradation'):
    sig = _sig_bracket_pairs(data, metric_col, ph_a, ph_b)
    if not sig:
        return base_ylim[1]
    i_a, i_b = PHASES.index(ph_a), PHASES.index(ph_b)
    y_span = base_ylim[1] - base_ylim[0]
    y0 = base_ylim[1] + 0.04 * y_span
    step = 0.10 * y_span
    k = 0
    for (_, short, _, color, _), offset in zip(CONN_TYPES, SUB_OFFSETS):
        if short not in sig:
            continue
        mark, _p = sig[short]
        x_a = PHASE_X[i_a] + offset
        x_b = PHASE_X[i_b] + offset
        y = y0 + k * step
        ax.plot([x_a, x_a, x_b, x_b], [y - 0.015 * y_span, y, y, y - 0.015 * y_span],
                color=color, lw=0.6, zorder=6, clip_on=False)
        ax.text((x_a + x_b) / 2, y + 0.012 * y_span, mark, color=color, fontsize=5.5,
                fontweight='bold', ha='center', va='bottom', zorder=6, clip_on=False)
        k += 1
    return y0 + k * step + 0.09 * y_span


BAR_W = 0.16


def _deterministic_repeat_offset(repeat_ids, spread=0.058):
    ids = np.asarray(repeat_ids)
    uniq = np.unique(ids)
    n = len(uniq)
    if n <= 1:
        return {int(uniq[0]): 0.0} if n == 1 else {}
    return {int(r): spread * (2.0 * k / (n - 1) - 1.0) for k, r in enumerate(uniq)}


def _draw_break_marks(ax_top, ax_bot):
    ax_top.spines['bottom'].set_visible(False)
    ax_bot.spines['top'].set_visible(False)
    ax_top.tick_params(labelbottom=False, bottom=False)
    ax_bot.xaxis.tick_bottom()
    d = 0.012
    kwargs = dict(transform=ax_top.transAxes, color='black', clip_on=False, linewidth=1.0)
    ax_top.plot((-d, +d), (-d * 1.6, +d * 1.6), **kwargs)
    ax_top.plot((1 - d, 1 + d), (-d * 1.6, +d * 1.6), **kwargs)
    kwargs.update(transform=ax_bot.transAxes)
    ax_bot.plot((-d, +d), (1 - d * 1.6, 1 + d * 1.6), **kwargs)
    ax_bot.plot((1 - d, 1 + d), (1 - d * 1.6, 1 + d * 1.6), **kwargs)


def plot_panel_b_merged(data, metric_col, ylabel, title, out_tag, figsize=(2.0, 2.0),
                         sig_bracket=False, bracket_pairs=(('initial', 'degradation'),
                                                            ('recovery', 'final')),
                         legend_loc='upper right', y_break=None, legend_headroom_frac=0.0,
                         annotate_n=False, full_n=8):
    legend_done = set()
    paired_pts = {short: {} for _, short, _, _, _ in CONN_TYPES}
    all_vals_seen = []
    low_n_annotations = []
    legend_pre_created = False

    multi_break = y_break is not None and isinstance(y_break[0], (tuple, list))
    n_seg = len(y_break) if multi_break else (2 if y_break is not None else 1)

    if n_seg == 1:
        fig, ax = plt.subplots(figsize=figsize)
        axs = [ax]
    else:
        fig = plt.figure(figsize=figsize)
        if multi_break:
            heights_top_to_bottom = [max(hi - lo, 1e-9) for lo, hi in reversed(y_break)]
            if legend_headroom_frac > 0:
                rest_sum = sum(heights_top_to_bottom[1:]) if len(heights_top_to_bottom) > 1 else heights_top_to_bottom[0]
                heights_top_to_bottom[0] = heights_top_to_bottom[0] + 0.9 * rest_sum
        else:
            heights_top_to_bottom = [1.1, 0.9]
        gs = gridspec.GridSpec(n_seg, 1, height_ratios=heights_top_to_bottom, hspace=0.08)
        axs_top_to_bottom = [fig.add_subplot(gs[0])]
        for i in range(1, n_seg):
            axs_top_to_bottom.append(fig.add_subplot(gs[i], sharex=axs_top_to_bottom[0]))
        axs = list(reversed(axs_top_to_bottom))

    for i, ph in enumerate(PHASES):
        phase_center = PHASE_X[i]
        for (folder, short, psp, color, marker), offset in zip(CONN_TYPES, SUB_OFFSETS):
            df = data.get(short, pd.DataFrame())
            if not len(df) or metric_col not in df.columns:
                continue
            sub = df.loc[df['phase'] == ph, ['repeat', metric_col]].dropna()
            if not len(sub):
                continue
            vals = sub[metric_col].values
            all_vals_seen.append(vals)
            anchor_x = phase_center + offset
            offs = _deterministic_repeat_offset(sub['repeat'].values, spread=BAR_W * 0.34)
            xj = np.array([anchor_x + offs.get(int(r), 0.0) for r in sub['repeat'].values])
            mean_v = np.mean(vals)
            sem_v = np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            low_n = annotate_n and len(vals) < full_n
            bar_alpha = 0.13 if low_n else 0.30
            pt_alpha = 0.45 if low_n else 1.0
            for a in axs:
                a.bar(anchor_x, mean_v, width=BAR_W, color=color, alpha=bar_alpha,
                      edgecolor=color, linewidth=0.8, zorder=2,
                      hatch='////' if low_n else None)
                a.scatter(xj, vals, s=5, marker=marker, facecolor=color, edgecolor='black',
                          linewidth=0.25, zorder=5, alpha=pt_alpha,
                          label=f'{short} ({psp})' if (short not in legend_done and a is axs[-1]) else None)
                a.errorbar([anchor_x], [mean_v], yerr=[sem_v], fmt='none',
                           ecolor=color, elinewidth=0.7, capsize=2.0, zorder=6, alpha=pt_alpha)
            if low_n:
                low_n_annotations.append((anchor_x, mean_v, sem_v, color, len(vals)))
            legend_done.add(short)
            for r, x_r, v_r in zip(sub['repeat'].values, xj, vals):
                paired_pts[short].setdefault(int(r), []).append((x_r, v_r))
    for short, per_repeat in paired_pts.items():
        color = next(c for _, s, _, c, _ in CONN_TYPES if s == short)
        for r, pts in per_repeat.items():
            if len(pts) < 2:
                continue
            pts.sort(key=lambda p: p[0])
            xs, ys = zip(*pts)
            for a in axs:
                a.plot(xs, ys, color=color, alpha=0.35, lw=0.5, ls='-', zorder=4,
                       solid_capstyle='round')

    PHASE_BAND_HALF_WIDTH = 0.5
    for a in axs:
        a.set_xticks(PHASE_X)
        a.set_xlim(PHASE_X[0] - PHASE_BAND_HALF_WIDTH, PHASE_X[-1] + PHASE_BAND_HALF_WIDTH)
        add_phase_bg_bands(a, half_width=PHASE_BAND_HALF_WIDTH)
    axs[0].set_xticklabels(PHASE_LABELS, rotation=30, ha='right')

    main_ax = axs[-1]
    if multi_break:
        for a, (lo, hi) in zip(axs, y_break):
            a.set_ylim(lo, hi)
    elif y_break is not None:
        bottom_top, top_bottom = y_break
        all_vals = np.concatenate(all_vals_seen) if all_vals_seen else np.array([0.0, 1.0])
        data_max = float(np.nanmax(all_vals))
        top_ylim_hi = max(main_ax.get_ylim()[1], data_max * 1.06)
        axs[1].set_ylim(top_bottom, top_ylim_hi)
        axs[0].set_ylim(min(0.0, np.nanmin(all_vals)), bottom_top)

    if sig_bracket:
        base_ylim = main_ax.get_ylim()

        def _span(pair):
            ia, ib = PHASES.index(pair[0]), PHASES.index(pair[1])
            return (min(ia, ib), max(ia, ib))

        def _overlaps(s1, s2):
            return s1[0] < s2[1] and s2[0] < s1[1]

        placed_spans = []
        overall_top = base_ylim[1]
        for ph_a, ph_b in bracket_pairs:
            span = _span((ph_a, ph_b))
            cur_ylim = (base_ylim[0], overall_top) if any(_overlaps(span, s) for s in placed_spans) else base_ylim
            top = _draw_sig_brackets(main_ax, data, metric_col, cur_ylim, ph_a, ph_b)
            overall_top = max(overall_top, top)
            placed_spans.append(span)
        if legend_headroom_frac > 0:
            main_ax.set_ylim(base_ylim[0], overall_top)
            leg_kwargs_probe = dict(fontsize=5.2, frameon=True, edgecolor='black',
                                     framealpha=0.9, handlelength=1.0, borderpad=0.3,
                                     labelspacing=0.25, ncol=2, columnspacing=0.6)
            legend_loc = 'upper right'
            leg = main_ax.legend(loc=legend_loc, **leg_kwargs_probe)
            for t in leg.get_texts():
                t.set_fontweight('bold')
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            leg_bbox = leg.get_window_extent(renderer)
            ax_bbox = main_ax.get_window_extent(renderer)
            frac_legend = leg_bbox.height / ax_bbox.height if ax_bbox.height > 0 else 0.3
            margin = 0.05
            denom = max(1.0 - frac_legend - margin, 0.35)
            overall_top = base_ylim[0] + (overall_top - base_ylim[0]) / denom
            legend_pre_created = True
        main_ax.set_ylim(base_ylim[0], overall_top)

    if y_break is None:
        ax.set_ylabel(ylabel, fontsize=7, fontweight='bold')
        ylo, yhi = ax.get_ylim()
        ylo = min(0.0, ylo)
        if not sig_bracket:
            yhi = yhi + 0.18 * (yhi - ylo)
        ax.set_ylim(ylo, yhi)
    else:
        for i in range(len(axs) - 1):
            _draw_break_marks(axs[i + 1], axs[i])
        fig.text(0.04, 0.5, ylabel, fontsize=7, fontweight='bold', rotation=90, va='center', ha='left')

    placed_label_ys = {id(a): [] for a in axs}
    for anchor_x, mean_v, sem_v, color, n in low_n_annotations:
        for a in axs:
            ylo_a, yhi_a = a.get_ylim()
            top_of_bar = mean_v + sem_v
            if ylo_a <= top_of_bar <= yhi_a:
                base_y = top_of_bar + 0.03 * (yhi_a - ylo_a)
                bump = 0
                for prev_x, prev_y in placed_label_ys[id(a)]:
                    if abs(prev_x - anchor_x) < 0.5 and abs(prev_y - base_y) < 0.09 * (yhi_a - ylo_a):
                        bump += 1
                label_y = base_y + bump * 0.075 * (yhi_a - ylo_a)
                placed_label_ys[id(a)].append((anchor_x, label_y))
                a.text(anchor_x, label_y, f'n={n}/{full_n}',
                       color=color, fontsize=3.4, fontweight='bold', fontstyle='italic',
                       ha='center', va='bottom', zorder=7, clip_on=True)

    clean_title = re.sub(r'^\([a-zA-Z]\)\s*', '', title)
    clean_title = re.sub(r'4 connection types,\s*', '', clean_title)
    clean_title = re.sub(r'\s*\(4 connection types\)', '', clean_title)
    main_ax.set_title(clean_title, fontsize=6.2, fontweight='bold', pad=4)
    if legend_pre_created:
        pass
    elif legend_headroom_frac > 0:
        leg_kwargs = dict(fontsize=5.2, frameon=True, edgecolor='black', framealpha=0.9,
                           handlelength=1.0, borderpad=0.3, labelspacing=0.25,
                           ncol=2, columnspacing=0.6)
        legend_loc = 'upper right'
        leg = main_ax.legend(loc=legend_loc, **leg_kwargs)
        for t in leg.get_texts():
            t.set_fontweight('bold')
    else:
        leg_kwargs = dict(fontsize=5.2, frameon=True, edgecolor='black', framealpha=0.9,
                           handlelength=1.0, borderpad=0.3, labelspacing=0.25,
                           ncol=1, columnspacing=0.6)
        leg = main_ax.legend(loc=legend_loc, **leg_kwargs)
        for t in leg.get_texts():
            t.set_fontweight('bold')
    for a in axs:
        style_axes(a, box_aspect=False)
    if y_break is not None:
        fig.subplots_adjust(left=0.16 * 3.07 / figsize[0])
    else:
        fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f'Figure4{out_tag}.png'), dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(OUT_DIR, f'Figure4{out_tag}.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved panel {out_tag}')


def beeswarm_offsets_v(values, center, value_span, spread=0.045):
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return np.array([])
    order = np.argsort(v)
    out = np.zeros(n)
    scale = spread / max(float(value_span), 1e-12)
    min_r = spread * 0.88
    placed = []

    def too_close(cand_offset, val):
        for off_b, val_b in placed:
            if (cand_offset - off_b) ** 2 + ((val - val_b) * scale) ** 2 < min_r ** 2:
                return True
        return False

    deltas = [0.0]
    for k in range(1, 22):
        d = k * spread * 0.18
        deltas.extend((-d, d))

    for idx in order:
        vi = float(v[idx])
        chosen_offset = 0.0
        for delta in deltas:
            if not too_close(delta, vi):
                chosen_offset = delta
                break
        out[idx] = center + chosen_offset
        placed.append((chosen_offset, vi))
    return out


_MAIN_FIG_BRACKET_PAIRS = (('initial', 'degradation'),)


def plot_panel_bc(data):
    plot_panel_b_merged(data, 'amplitude', 'Single PSP Amplitude (mV)',
                         '(b) PSP Amplitude vs Phase (4 connection types)',
                         'b_psp_amplitude_vs_phase_merged', sig_bracket=True,
                         bracket_pairs=_MAIN_FIG_BRACKET_PAIRS)


def plot_panel_de(data):
    plot_panel_b_merged(data, 'energy', r'Single PSP Energy (mV$^2$$\cdot$ms)',
                         'PSP Energy vs Phase (4 connection types)',
                         'c_psp_energy_vs_phase_merged', sig_bracket=True,
                         bracket_pairs=_MAIN_FIG_BRACKET_PAIRS, y_break=(1300, 2200),
                         figsize=(2.0, 1.8))


# ------------------------------------------------------------------
# ------------------------------------------------------------------
def plot_panel_risetime(data):
    plot_panel_b_merged(data, 'rise_time', 'PSP Rise Time (ms)',
                         '(g) PSP Rise Time vs Phase (4 connection types)',
                         'g_rise_time_vs_phase_merged')


def plot_panel_decaytime(data):
    plot_panel_b_merged(data, 'decay_time', 'PSP Decay Time (ms)',
                         '(h) PSP Decay Time vs Phase (4 connection types)',
                         'h_decay_time_vs_phase_merged')


def plot_panel_halfwidth(data):
    plot_panel_b_merged(data, 'half_width', 'PSP Half-width (ms)',
                         '(i) PSP Half-width vs Phase (4 connection types)',
                         'i_half_width_vs_phase_merged')


def plot_panel_ttp(data):
    plot_panel_b_merged(data, 'time_to_peak', 'PSP Time to Peak (ms)',
                         '(j) PSP Time to Peak vs Phase (4 connection types)',
                         'j_time_to_peak_vs_phase_merged')


# ------------------------------------------------------------------
# ------------------------------------------------------------------
def plot_panel_paired_max_amp(data):
    plot_panel_b_merged(data, 'paired_max_amplitude', 'Paired-stim Max Amplitude (mV)',
                         '(k) Paired PSP Max Amplitude vs Phase (4 connection types)',
                         'k_paired_max_amplitude_vs_phase_merged', sig_bracket=True,
                         bracket_pairs=_MAIN_FIG_BRACKET_PAIRS)


def plot_panel_terminal_ap_peak(data):
    plot_panel_b_merged(data, 'terminal_ap_peak_mv', 'Presynaptic Terminal AP Peak (mV)',
                         '(l) Terminal AP Peak vs Phase (4 connection types, presynaptic)',
                         'l_terminal_ap_peak_vs_phase_merged', sig_bracket=True,
                         bracket_pairs=_MAIN_FIG_BRACKET_PAIRS)


def plot_panel_rise_time_10_90(data):
    plot_panel_b_merged(data, 'psp_rise_time_10_90', 'PSP Rise Time 10-90% (ms)',
                         '(m) PSP Rise Time 10-90% vs Phase (4 connection types)',
                         'm_rise_time_10_90_vs_phase_merged')


def plot_panel_paired_energy(data):
    plot_panel_b_merged(data, 'total_energy', r'Paired-stim Total Energy (mV$^2$$\cdot$ms)',
                         'Paired PSP Total Energy vs Phase (4 connection types)',
                         'paired_energy_vs_phase_merged', sig_bracket=True,
                         bracket_pairs=_MAIN_FIG_BRACKET_PAIRS)


# ------------------------------------------------------------------
# ------------------------------------------------------------------
PHASE_WAVE_COLORS = {ph.capitalize(): color for ph, color in PHASE_COLORS.items()}


def _load_repeat_waveform(folder, r):
    rep_dir = os.path.join(BASE_DIR, folder, f'repeat_{r}')
    npz_path = os.path.join(rep_dir, f'single_psp_phase_comparison_repeat_{r}_plotdata.npz')
    if not os.path.exists(npz_path):
        return None
    d = np.load(npz_path, allow_pickle=True)
    out = {}
    for i in range(5):
        xk, yk, lk = f'ax_0_line_{i}_x', f'ax_0_line_{i}_y', f'ax_0_line_{i}_label'
        if xk not in d.files:
            continue
        label = str(d[lk][0])
        out[label] = (np.asarray(d[xk]), np.asarray(d[yk]))
    return out


def _smooth_for_display(y, dt, window_ms=9.0, polyorder=2, passes=2):
    n = len(y)
    win = int(round(window_ms / max(dt, 1e-9)))
    win = win + 1 if win % 2 == 0 else win
    win = max(5, min(win, n - (1 - n % 2)))
    if win >= n:
        win = n - 1 if (n - 1) % 2 == 1 else n - 2
    if win < 5:
        return y
    po = min(polyorder, win - 1)
    out = y
    for _ in range(max(1, passes)):
        out = savgol_filter(out, window_length=win, polyorder=po, mode='interp')
    return out


def _detect_first_jump_time(t, y, search_from_ms=3.0, zscore_mult=8.0):
    dt = t[1] - t[0]
    d2 = np.diff(y, 2)
    med = np.median(d2)
    mad = np.median(np.abs(d2 - med)) + 1e-12
    z = np.abs(d2 - med) / (1.4826 * mad)
    start_idx = max(int(np.searchsorted(t, search_from_ms)) - 1, 0)
    cand = np.where(z[start_idx:] > zscore_mult)[0]
    if len(cand) == 0:
        return None
    return t[cand[0] + start_idx + 1]


def _smooth_ipsp_from_jump(t, y, lead_ms=1.0, blend_ms=1.0, **smooth_kwargs):
    jump_t = _detect_first_jump_time(t, y)
    if jump_t is None:
        return y
    switch_t = jump_t - lead_ms
    dt = t[1] - t[0]
    smoothed = _smooth_for_display(y, dt, **smooth_kwargs)
    w = np.clip((t - (switch_t - blend_ms)) / max(blend_ms, 1e-9), 0.0, 1.0)
    return y * (1.0 - w) + smoothed * w


def plot_panel_f():
    t_common = np.linspace(-20.0, 105.0, 2501)
    for conn_idx, (folder, short, psp, color, marker) in enumerate(CONN_TYPES):
        fig, ax = plt.subplots(figsize=(1.5, 1.35))
        per_repeat = [_load_repeat_waveform(folder, r) for r in range(1, N_REPEATS + 1)]
        per_repeat = [pr for pr in per_repeat if pr is not None]
        if not per_repeat:
            ax.text(0.5, 0.5, f'{short}\n(pending)', ha='center', va='center', fontsize=7, fontweight='bold')
            ax.set_xticks([]); ax.set_yticks([])
        else:
            for label in ('Initial', 'Degradation', 'Minimum', 'Recovery', 'Final'):
                stack = []
                for pr in per_repeat:
                    if label not in pr:
                        continue
                    t, v = pr[label]
                    stack.append(np.interp(t_common, t, v))
                if not stack:
                    continue
                stack = np.vstack(stack)
                mean_v = stack.mean(axis=0)
                std_v = stack.std(axis=0, ddof=1) if stack.shape[0] > 1 else np.zeros_like(mean_v)
                if psp == 'IPSP':
                    mean_v = _smooth_ipsp_from_jump(t_common, mean_v, window_ms=24.0, polyorder=2, passes=4)
                    std_v = _smooth_ipsp_from_jump(t_common, std_v, window_ms=24.0, polyorder=2, passes=4)
                c = PHASE_WAVE_COLORS.get(label, 'gray')
                is_initial = (label == 'Initial')
                ax.plot(t_common, mean_v, color=c, lw=LW_SPINE, label=label,
                        ls='--' if is_initial else '-', zorder=3.5 if is_initial else 3)
                ax.fill_between(t_common, mean_v - std_v, mean_v + std_v, color=c, alpha=0.20,
                                 linewidth=0, zorder=2)
            ax.axvline(0, color='gray', lw=0.6, ls='--', zorder=1)
            ax.set_xlim(-5, 60) if psp == 'EPSP' else ax.set_xlim(-5, 100)
        ax.set_title(f'{short} ({psp})', fontsize=7, fontweight='bold', pad=3)
        ax.set_xlabel('Time from Stim (ms)', fontsize=7, fontweight='bold')
        ax.set_ylabel('Voltage (mV)', fontsize=7, fontweight='bold')
        style_axes(ax)
        fig.tight_layout()
        stem = f'Figure4_waveform_{short.replace("-", "")}'
        # revision: with the square axes box the tight bbox leaves out the part of the x label that is wider than the axes, which
        # cut the closing bracket of 'Time from Stim (ms)'; the labels are passed as extra artists so that the crop includes them
        extra = [ax.xaxis.label, ax.yaxis.label, ax.title]
        fig.savefig(os.path.join(OUT_DIR, f'{stem}.png'), dpi=400, bbox_inches='tight', bbox_extra_artists=extra, facecolor='white')
        fig.savefig(os.path.join(OUT_DIR, f'{stem}.svg'), bbox_inches='tight', bbox_extra_artists=extra, facecolor='white')
        plt.close(fig)
        print(f'Saved panel {stem}')

    fig_leg = plt.figure(figsize=(1.1, 0.9))
    handles = [plt.Line2D([0], [0], color=PHASE_WAVE_COLORS.get(lab, 'gray'), lw=2.0,
                           ls='--' if lab == 'Initial' else '-')
               for lab in ('Initial', 'Degradation', 'Minimum', 'Recovery', 'Final')]
    leg = fig_leg.legend(handles, ('Initial', 'Degradation', 'Minimum', 'Recovery', 'Final'),
                          loc='center', fontsize=7, frameon=True, edgecolor='black',
                          framealpha=1.0, handlelength=1.2, handletextpad=0.4, borderpad=0.5,
                          labelspacing=0.35, title='Phase')
    leg.get_title().set_fontweight('bold')
    leg.get_title().set_fontsize(7)
    for t in leg.get_texts():
        t.set_fontweight('bold')
    fig_leg.savefig(os.path.join(OUT_DIR, 'Figure4_waveform_phase_legend.png'), dpi=400,
                     bbox_inches='tight', facecolor='white')
    fig_leg.savefig(os.path.join(OUT_DIR, 'Figure4_waveform_phase_legend.svg'),
                     bbox_inches='tight', facecolor='white')
    plt.close(fig_leg)
    print('Saved standalone phase legend chip')


# ------------------------------------------------------------------
# ------------------------------------------------------------------
def plot_panel_g(data):
    # revision: 2.15 in wide (was 2.0) for the two-line y title below, so that the axes keep their width and the five phase
    # names under it do not run into each other
    fig, ax = plt.subplots(figsize=(2.15, 2.2))
    ax2 = ax.twinx()
    for i, (folder, short, psp, color, marker) in enumerate(CONN_TYPES):
        df = data.get(short, pd.DataFrame())
        if not len(df) or 'conduction_margin_mv' not in df.columns:
            continue
        means, succ = [], []
        for ph in PHASES:
            sub = df.loc[df['phase'] == ph]
            means.append(sub['conduction_margin_mv'].mean())
            succ.append(sub['synaptic_transmission_success'].mean() * 100.0 if len(sub) else np.nan)
        ax.plot(PHASE_X, means, color=color, lw=LW_SPINE, marker=marker, markersize=3.2,
                markerfacecolor=color, markeredgecolor='black', markeredgewidth=LW_MINOR,
                label=f'{short} ({psp})', zorder=3)
        ax2.plot(PHASE_X, succ, color=color, lw=LW_MINOR, ls=':', marker=marker, markersize=2.2,
                 alpha=0.55, zorder=2)
    ax.axhline(0, color='gray', lw=0.6, ls='--', zorder=1)
    ax.set_xticks(PHASE_X)
    ax.set_xticklabels(PHASE_LABELS, rotation=30, ha='right')
    ax.set_xlim(0.5, 5.5)
    add_phase_bg_bands(ax)
    # revision: the line-style legend that sat in the lower-left corner is replaced by the line style in the axis titles.  With
    # the revised runs the I-I/I-P margin at Degradation (-20 mV) and the P-P/P-I margin at Minimum (-31 mV) lie in that corner, so the
    # legend hid them, and no other corner of the axes is free.  Two lines: in one line the title is longer than the axes and reaches the
    # corner where the panel letter goes.
    ax.set_ylabel('AP Conduction Margin\n(mV, solid)', fontsize=7, fontweight='bold')
    ax2.set_ylabel('Success Rate (%, dotted)', fontsize=6.5, fontweight='bold')
    ax2.set_ylim(-5, 105)
    ax.set_title('AP Conduction Margin vs Phase', fontsize=7, fontweight='bold', pad=4)
    style_axes(ax, box_aspect=False)
    for spine in ('top', 'right'):
        ax2.spines[spine].set_linewidth(LW_SPINE)
    bold_ticks(ax2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'Figure4e_ap_conduction_margin_vs_phase.png'), dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(OUT_DIR, 'Figure4e_ap_conduction_margin_vs_phase.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved panel (e)')


# ------------------------------------------------------------------
# ------------------------------------------------------------------
def plot_panel_h(data, phase_records=None):
    points = pd.concat([df.assign(conn=short) for short, df in data.items()], ignore_index=True)
    check_grid(points)
    if not np.isfinite(points[['myelin_index', 'amplitude']].to_numpy(float)).all():
        raise ValueError('Fig 4g: missing or non-finite single-stimulus observation')
    # Only this panel needs the large update histories. The xlsx index was evaluated
    # post hoc at +100 ms, not at the last update before the window was held.
    if phase_records is None:
        phase_records = load_phase_records(BASE_DIR, held_only=True)
    source = 'nominal'
    if phase_records is not None:
        check_grid(phase_records)
        points = points.merge(phase_records, on=KEYS, validate='one_to_one')
        if (not np.allclose(points.myelin_index, points.x, rtol=0, atol=1e-12) or
                (_CORRECTED_METRICS_DF is None and not np.allclose(points.amplitude, points.amp, rtol=0, atol=1e-12))):
            raise ValueError('Fig 4g: workbook and manifest disagree')
        points['myelin_index'] = points.x
        source = points.index_source.unique().item()
    fig, ax = plt.subplots(figsize=(2.25, 2.25))
    report = {}
    for folder, short, psp, color, marker in CONN_TYPES:
        sub = points.loc[points.conn == short]
        x = sub['myelin_index'].to_numpy(float)
        y = sub['amplitude'].to_numpy(float)
        ax.scatter(x, y, s=6, color=color, marker=marker,
                   alpha=0.55, edgecolors='black', linewidths=0.25, zorder=3)
        rho = np.corrcoef(_stats.rankdata(x), _stats.rankdata(y))[0, 1]
        r_val = np.corrcoef(x, y)[0, 1]
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ys = slope * xs + intercept
        ax.plot(xs, ys, '--', color=color, lw=LW_MINOR, alpha=0.9, zorder=2)
        ax.plot([], [], '-', color=color, marker=marker, markersize=3.2, lw=LW_SPINE,
                label=f'{short} ({psp})')
        report[short] = dict(rho=rho, r=r_val, slope=slope, intercept=intercept, index_source=source,
                             n_repeats=sub['repeat'].nunique(), n_phases=sub.phase.nunique(), n_points=len(x))
    xlabel = 'Held Myelin Index (a.u.)' if source == 'held' else 'Myelin Index (a.u.)'
    ax.set_xlabel(xlabel, fontsize=7, fontweight='bold')
    ax.set_ylabel('Single PSP Amplitude (mV)', fontsize=7, fontweight='bold')
    ax.set_title('PSP Amplitude vs Myelin Index', fontsize=7, fontweight='bold', pad=4)
    min7 = os.environ.get('FIG4_MIN7') == '1'   # nothing below 7 pt
    if min7:
        ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    leg = ax.legend(fontsize=7 if min7 else 6, frameon=True, edgecolor='black', framealpha=0.9,
                     loc='upper left' if min7 else 'best', handlelength=1.0 if min7 else 1.2, borderpad=0.25 if min7 else 0.3,
                     labelspacing=0.15 if min7 else 0.3, **(dict(handletextpad=0.35, borderaxespad=0.3) if min7 else {}))
    for t in leg.get_texts():
        t.set_fontweight('bold')
    y0, dy = 0.03, 0.078 if min7 else 0.062
    for k, (_, short, _, color, _) in enumerate(CONN_TYPES):
        label = rf"{short}: $\boldsymbol{{\rho}}$={report[short]['rho']:.2f}"
        ax.text(0.97, y0 + k * dy, label,
                 transform=ax.transAxes, fontsize=5.5, fontweight='bold', color=color,
                 ha='right', va='bottom', zorder=7)
    # revision: the panel height is prescribed (rows 3 and 4 of Fig 4 have to fit on one page, FIG_TARGET_HEIGHTS), so the axes
    # box is not locked square: a square box would make the panel narrower as well
    style_axes(ax, box_aspect=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'Figure4f_psp_vs_myelin_index.png'), dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(os.path.join(OUT_DIR, 'Figure4f_psp_vs_myelin_index.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved Fig 4g ({source} index, descriptive only)')
    for short, v in report.items():
        print(f"    {short}: Spearman rho={v['rho']:.4f}, Pearson r={v['r']:.4f}; "
              f"{v['n_repeats']} repeats × {v['n_phases']} phases")
    return report


def check_no_bursting():
    report = []
    for folder, short, psp, color, marker in CONN_TYPES:
        n_ap_like = 0
        n_total = 0
        for r in range(1, N_REPEATS + 1):
            rep_dir = os.path.join(BASE_DIR, folder, f'repeat_{r}')
            diag_path = os.path.join(rep_dir, 'single_stim_conduction_diagnostics.csv')
            if not os.path.exists(diag_path):
                continue
            diag = pd.read_csv(diag_path)
            if 'paired_post_ap_like' not in diag.columns:
                continue
            vals = diag['paired_post_ap_like'].dropna()
            n_total += len(vals)
            n_ap_like += int(vals.astype(bool).sum())
        report.append((short, n_ap_like, n_total))
    print('\n--- Burst-firing check (paired_post_ap_like) ---')
    for short, n_ap, n_tot in report:
        print(f'  {short}: {n_ap}/{n_tot} phase-repeats show AP-like post response')
    return report


if __name__ == '__main__':
    data = load_all()
    plot_panel_a(data)          # (a) myelin index dynamics
    plot_panel_bc(data)         # (b) PSP amplitude vs phase
    plot_panel_de(data)         # (c) PSP energy vs phase
    plot_panel_f()              # (d) waveform examples 2x2 (mean±std, Morandi phase colors)
    plot_panel_g(data)          # (e) AP conduction margin / success rate vs phase
    plot_panel_h(data)          # Fig 4g: descriptive Spearman rho and OLS
    plot_panel_paired_max_amp(data)     # (k) paired-stim max amplitude vs phase
    plot_panel_paired_energy(data)
    plot_panel_terminal_ap_peak(data)   # (l) presynaptic terminal AP peak vs phase
    check_no_bursting()
    print('\nAll Figure 4 panels saved to', OUT_DIR)
