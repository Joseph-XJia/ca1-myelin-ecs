# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import patches
from matplotlib.transforms import ScaledTranslation
from s3_paired_stats import WAVEFORMS, compare, describe_trend, prepare_metrics, trend_rows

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
FIT_SUCCESS_ONLY = os.environ.get('FIG3_FIT_SUCCESS_ONLY', '1') == '1'
LEGEND_INSIDE = os.environ.get('FIG3_LEGEND_INSIDE', '0') == '1'

METRIC_COL = 'conduction_velocity'
METRIC_LABEL = 'Conduction Velocity (m/s)'
PANEL_TAG = '(b)'
PRE_TYPE = 'pyramidal'  # EPSP

BAND_COLOR_MYMINUS = '#95A5A6'
BAND_COLOR_MYPLUS = '#2C3E50'

CONN_STYLE = {
    ('pyramidal', 'pyramidal'):   {'color': '#4472C4', 'label': 'P-P (EPSP)'},
    ('pyramidal', 'interneuron'): {'color': '#F39C12', 'label': 'P-I (EPSP)'},
}

# ------------------------------------------------------------------
# ------------------------------------------------------------------
FIGSIZE = (3.0, 3.0)
LW_SPINE = 1.0
LW_MINOR = 0.75


def bold_ticks(ax):
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')


def drop_edge_ticks(ax, axis='x', margin_frac=0.05):
    if axis == 'x':
        lo, hi = ax.get_xlim()
        ticks = ax.get_xticks()
    else:
        lo, hi = ax.get_ylim()
        ticks = ax.get_yticks()
    span = hi - lo
    if span <= 0:
        return
    margin = margin_frac * span
    kept = [t for t in ticks if (t - lo) > margin and (hi - t) > margin]
    if axis == 'x':
        ax.set_xticks(kept)
    else:
        ax.set_yticks(kept)


def rho_label(conn_label, rho):
    if not np.isfinite(rho):
        return conn_label
    return conn_label.split()[0] + r' $\boldsymbol{\rho}$=' + f'{rho:.3f}'.replace('-', '−')


# ------------------------------------------------------------------
# ------------------------------------------------------------------

def beeswarm_offsets(values, center, value_span, spread=0.05):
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


def draw_half_boxplot_h(ax, values, y_edge, direction, half_height, facecolor,
                         edgecolor='black', linewidth=LW_MINOR, zorder=2):
    v = np.asarray(values, dtype=float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    st = mpl.cbook.boxplot_stats(v, whis=1.5)[0]
    whisker_low = float(st['whislo'])
    whisker_high = float(st['whishi'])

    y_far = y_edge + direction * half_height
    y_lo, y_hi = (y_edge, y_far) if direction > 0 else (y_far, y_edge)

    ax.plot([whisker_low, q1], [y_edge, y_edge], color=edgecolor, linewidth=linewidth,
             solid_capstyle='round', zorder=zorder)
    ax.plot([q3, whisker_high], [y_edge, y_edge], color=edgecolor, linewidth=linewidth,
             solid_capstyle='round', zorder=zorder)
    rect = patches.Rectangle((q1, y_lo), q3 - q1, y_hi - y_lo, linewidth=linewidth,
                              edgecolor=edgecolor, facecolor=facecolor, zorder=zorder)
    ax.add_patch(rect)
    ax.plot([med, med], [y_lo, y_hi], color=edgecolor, linewidth=linewidth,
             solid_capstyle='round', zorder=zorder)


def sig_mark_from_p(p):
    if not np.isfinite(p):
        return ''
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return 'n.s.'


def robust_line_ylim(y_values, pad_frac=0.12, gap_mult=20.0):
    y = np.asarray(y_values, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return None
    y_sorted = np.sort(y)
    q1, q3 = np.percentile(y, [25, 75])
    iqr = q3 - q1
    scale = iqr if iqr > 1e-12 else (np.std(y) if np.std(y) > 1e-12 else max(abs(y_sorted[-1]), 1e-6))
    hi = y_sorted[-1]
    idx = len(y_sorted) - 1
    while idx > 0 and (hi - y_sorted[idx - 1]) > gap_mult * max(scale, 1e-9):
        idx -= 1
        hi = y_sorted[idx]
    lo = y_sorted[0]
    idx2 = 0
    while idx2 < len(y_sorted) - 1 and (y_sorted[idx2 + 1] - lo) > gap_mult * max(scale, 1e-9):
        idx2 += 1
        lo = y_sorted[idx2]
    pad = pad_frac * (hi - lo) if hi > lo else max(abs(hi), 1.0) * 0.1
    return lo - pad, hi + pad


def draw_comparison(fig, gs, pre_type, conn_style, metric_label, group_info, names=('MY\u2212', 'MY+')):
    post_types = list(group_info)
    ax_bg = fig.add_subplot(gs[:, :])
    ax_bg.set_xticks([]); ax_bg.set_yticks([])
    ax_bg.patch.set_alpha(0)
    ax_bg.spines['left'].set_color('black'); ax_bg.spines['left'].set_linewidth(LW_SPINE)
    ax_bg.spines['right'].set_color('black'); ax_bg.spines['right'].set_linewidth(LW_SPINE)
    ax_bg.spines['top'].set_visible(False); ax_bg.spines['bottom'].set_visible(False)
    ax_bg.set_zorder(0)

    ax_bar = fig.add_subplot(gs[0])
    ax_bar.set_zorder(2)

    box_gap = 0.036
    box_height = 0.105

    y_positions = {}
    for i, post in enumerate(post_types):
        y_positions[(post, 'plus')] = 0.0 + i * 0.5
        y_positions[(post, 'minus')] = 1.2 + i * 0.5

    all_vals = np.concatenate([np.concatenate([g['my_minus_pts'], g['my_plus_pts']]) for g in group_info.values()])
    max_val, min_val = float(all_vals.max()), float(all_vals.min())
    x_range = max_val - min_val if max_val > min_val else max(abs(max_val), 1.0)
    value_span = x_range * 1.5

    for post in post_types:
        color = conn_style[(pre_type, post)]['color']
        g = group_info[post]
        y_plus = y_positions[(post, 'plus')]
        y_minus = y_positions[(post, 'minus')]

        y_plus_pts_arr = beeswarm_offsets(g['my_plus_pts'], y_plus, value_span, spread=0.032)
        y_minus_pts_arr = beeswarm_offsets(g['my_minus_pts'], y_minus, value_span, spread=0.032)

        draw_half_boxplot_h(ax_bar, g['my_plus_pts'], y_plus - box_gap, -1, box_height,
                             facecolor=color, edgecolor='black', linewidth=LW_MINOR, zorder=2)
        draw_half_boxplot_h(ax_bar, g['my_minus_pts'], y_minus + box_gap, +1, box_height,
                             facecolor=color, edgecolor='black', linewidth=LW_MINOR, zorder=2)

        ax_bar.scatter(g['my_plus_pts'], y_plus_pts_arr, s=9, marker='o', facecolor=color,
                        edgecolor='black', linewidth=LW_MINOR, zorder=5)
        ax_bar.scatter(g['my_minus_pts'], y_minus_pts_arr, s=10, marker='^', facecolor=color,
                        edgecolor='black', linewidth=LW_MINOR, zorder=5)

        ax_bar.errorbar(g['mean_plus'], y_plus, xerr=g['sem_plus'],
                         fmt='o', mfc='white', mec=color, ms=3.0, mew=LW_MINOR + 0.25,
                         ecolor=color, elinewidth=LW_MINOR, capsize=2.0, zorder=6)
        ax_bar.errorbar(g['mean_minus'], y_minus, xerr=g['sem_minus'],
                         fmt='^', mfc='white', mec=color, ms=3.2, mew=LW_MINOR + 0.25,
                         ecolor=color, elinewidth=LW_MINOR, capsize=2.0, zorder=6)

    for spine_name in ('top', 'left', 'right', 'bottom'):
        ax_bar.spines[spine_name].set_color('black'); ax_bar.spines[spine_name].set_linewidth(LW_SPINE)

    ytick_pos, ytick_lab = [], []
    for post in post_types:
        label = conn_style[(pre_type, post)]['label'].split(' ')[0]
        ytick_pos.append(y_positions[(post, 'plus')])
        ytick_lab.append(f"{names[1]} {label}")
        ytick_pos.append(y_positions[(post, 'minus')])
        ytick_lab.append(f"{names[0]} {label}")
    order = np.argsort(ytick_pos)
    ax_bar.set_yticks([ytick_pos[i] for i in order])
    ax_bar.set_yticklabels([ytick_lab[i] for i in order], fontsize=7.0, fontweight='bold')
    ax_bar.set_ylim(min(y_positions.values()) - box_gap - box_height - 0.16,
                     max(y_positions.values()) + box_gap + box_height + 0.16)
    ax_bar.set_xlabel(metric_label, fontsize=7.0, labelpad=3, fontweight='bold')
    bold_ticks(ax_bar)

    ax_bar.set_xlim(min_val - 0.25 * x_range, max_val + 1.05 * x_range)
    drop_edge_ticks(ax_bar, axis='x', margin_frac=0.05)

    bracket_x0 = max_val + 0.30 * x_range
    bracket_step = 0.36 * x_range
    cap_len = 0.025 * x_range
    for i, post in enumerate(post_types):
        color = conn_style[(pre_type, post)]['color']
        g = group_info[post]
        if not g['sig']:
            continue
        bx = bracket_x0 + i * bracket_step
        y_plus = y_positions[(post, 'plus')]
        y_minus = y_positions[(post, 'minus')]
        ax_bar.plot([bx, bx], [y_plus, y_minus], color=color, linewidth=LW_SPINE, zorder=5, clip_on=False)
        ax_bar.plot([bx - cap_len, bx], [y_plus, y_plus], color=color, linewidth=LW_SPINE, zorder=5, clip_on=False)
        ax_bar.plot([bx - cap_len, bx], [y_minus, y_minus], color=color, linewidth=LW_SPINE, zorder=5, clip_on=False)
        ax_bar.text(bx + cap_len * 1.6, (y_plus + y_minus) / 2, g['sig'], va='center', ha='left',
                     fontsize=7, fontweight='bold', color=color, zorder=5, clip_on=False)


def plot_combo(df, pre_type, conn_style, metric_col, metric_label, panel_tag, layers_range_label=None,
               success_subset_for_metric=True, figsize=None, rho_p_in_legend=True, height_ratios=None,
               hspace=0.30):
    """Legacy argument names retained. Both endpoints transmit; pooled ρ has no p-value."""
    sub_all = prepare_metrics(df[df['pre_type'] == pre_type])
    if metric_col in WAVEFORMS:
        metric_col += '_gated'
    if metric_col == 'max_dv_dt_gated':
        # The extractor uses the maximum for EPSPs and the signed minimum for IPSPs.
        metric_label = ('Max' if pre_type == 'pyramidal' else 'Min') + r' d$V$/d$t$ (mV/ms)'
    sub_all[metric_col] = pd.to_numeric(sub_all[metric_col], errors='coerce')
    sub_all['myelin_layers'] = pd.to_numeric(sub_all['myelin_layers'], errors='raise')
    myplus_layer = int(sub_all['myelin_layers'].max())
    post_types = [post for _, post in conn_style]
    group_info, rho_p_by_post, views = {}, {}, {}
    # FIG3_INH_WAVE_LO=3 compares 3 with 8 wraps in Supp Fig 3f-j. 3 is the lowest level at which all eight inhibitory
    # PSPs pass the 0.1 mV gate; it is labelled by its wrap number, because MY− of these connections is 2 wraps (Fig 3c, e, i).
    wave_lo = int(os.environ.get('FIG3_INH_WAVE_LO', 0)) if pre_type == 'interneuron' and metric_col.endswith('_gated') else 0
    names = (f'{wave_lo} wraps', f'{myplus_layer} wraps') if wave_lo else ('MY\u2212', 'MY+')
    if wave_lo and figsize:
        figsize = (figsize[0] - 0.155, figsize[1])  # the longer row names; final width stays that of panels a-e
    legend_below = wave_lo and metric_col in ('decay_time_gated', 'max_dv_dt_gated')  # no free corner in these two
    for post in post_types:
        group = sub_all[sub_all['post_type'] == post]
        g = compare(group, metric_col, wave_lo or None)
        for state in ('minus', 'plus'):
            values = group.loc[group.myelin_layers == g[f'my{state}_layer'], metric_col]
            g[f'my_{state}_pts'] = values.dropna().to_numpy()
        g['sig'] = sig_mark_from_p(g['p'])
        group_info[post] = g
        views[post] = trend_rows(group, metric_col)
        trend = describe_trend(group, metric_col, success_only=FIT_SUCCESS_ONLY)
        rho_p_by_post[post] = trend
        result = f"{g['test_name']} p={g['p']:.6g} {g['sig']}" if g['sig'] else g['note']
        print(f"[{pre_type}->{post}] L{g['myminus_layer']} vs L{myplus_layer}: {g['n_pairs']} pairs, "
              f"{result}; descriptive rho={trend['rho']:.6f} ({trend['n']} observations)")

    # The L2 inhibitory waveform singleton is not a comparison group: no bracket, SEM or reference marker at L2.
    show_comparison = all(g['n_pairs'] >= 3 for g in group_info.values())
    fig = plt.figure(figsize=figsize if figsize is not None else FIGSIZE)
    if show_comparison:
        gs = gridspec.GridSpec(2, 1, height_ratios=height_ratios or [1.22, 1.48], hspace=hspace)
        draw_comparison(fig, gs, pre_type, conn_style, metric_label, group_info, names)
        ax_line = fig.add_subplot(gs[1])
    else:
        ax_line = fig.add_subplot(111)
    ax_line.set_zorder(2)
    for spine_name in ('top', 'bottom', 'left', 'right'):
        ax_line.spines[spine_name].set_color('black'); ax_line.spines[spine_name].set_linewidth(LW_SPINE)

    layers_all = sorted(set().union(*(view.myelin_layers for view in views.values())))
    x_min_lim = layers_all[0] - 1.2
    x_max_lim = layers_all[-1] + 1.2

    band_half_width = 0.9
    myminus_layers_by_type = {post: group_info[post]['myminus_layer'] for post in post_types}
    myminus_lo = min(myminus_layers_by_type.values()) - band_half_width
    myminus_hi = max(myminus_layers_by_type.values()) + band_half_width
    if show_comparison:
        ax_line.axvspan(myminus_lo, myminus_hi, facecolor=BAND_COLOR_MYMINUS, alpha=0.22, edgecolor='none', zorder=0)
        ax_line.axvspan(myplus_layer - band_half_width, myplus_layer + band_half_width,
                        facecolor=BAND_COLOR_MYPLUS, alpha=0.16, edgecolor='none', zorder=0)

    all_y_for_ylim = []
    for (pre, post), style in conn_style.items():
        sub = views[post]
        if len(sub) == 0:
            continue
        color = style['color']
        x = sub['myelin_layers'].values
        y = sub[metric_col].values
        all_y_for_ylim.append(y)

        ax_line.scatter(x, y, color=color, alpha=0.32, s=4, zorder=1, edgecolors='none')

        mean = sub.groupby('myelin_layers')[metric_col].mean()
        sem = sub.groupby('myelin_layers')[metric_col].sem()
        ax_line.errorbar(mean.index, mean.values, yerr=sem.values, fmt='-o', color=color,
                           linewidth=LW_SPINE, markersize=1.6, capsize=1.8, elinewidth=LW_MINOR, zorder=3)

        # Repeats recur across wrap levels. The dashed OLS line and pooled
        # rank correlation are descriptive, without an independent-sample CI.
        trend = rho_p_by_post[post]
        if np.isfinite(trend['ols_slope']):
            xs = np.array([trend['ols_min_layer'], trend['ols_max_layer']])
            ys = trend['ols_slope'] * xs + trend['ols_intercept']
            ax_line.plot(xs, ys, '--', color=color, linewidth=LW_MINOR, alpha=0.85, zorder=2)

        legend_label = rho_label(style['label'], trend['rho']) if rho_p_in_legend else style['label']
        ax_line.plot([], [], '-o', color=color, linewidth=LW_SPINE, markersize=1.6,
                      label=legend_label)

    if all_y_for_ylim:
        robust_range = robust_line_ylim(np.concatenate(all_y_for_ylim))
        if robust_range is not None:
            low, high = robust_range
            # Keep the MY symbols below the data, including the true zero PSPs.
            if show_comparison:
                low -= (0.35 if legend_below else 0.11) * (high - low)
            ax_line.set_ylim(low, high)
    y_lo, y_hi = ax_line.get_ylim()
    tick_y = y_lo + 0.09 * (y_hi - y_lo)
    n_types = len(post_types)
    for i, post in enumerate(post_types if show_comparison else ()):
        color = conn_style[(pre_type, post)]['color']
        dy = (i - (n_types - 1) / 2.0) * 0.035 * (y_hi - y_lo)
        ax_line.scatter([myminus_layers_by_type[post]], [tick_y + dy], marker='^', s=11, facecolor=color,
                         edgecolor='black', linewidth=LW_MINOR, zorder=6, clip_on=True)
        ax_line.scatter([myplus_layer], [tick_y + dy], marker='o', s=10, facecolor=color,
                         edgecolor='black', linewidth=LW_MINOR, zorder=6, clip_on=True)

    ax_line.set_xticks(layers_all)
    ax_line.set_xticklabels([str(int(v)) for v in layers_all], fontsize=7, fontweight='bold')
    ax_line.set_xlim(x_min_lim, x_max_lim)
    ax_line.set_xlabel('Myelin Layers' + (f' ({layers_range_label})' if layers_range_label else ''),
                         fontsize=7, labelpad=5, fontweight='bold')
    ax_line.set_ylabel(metric_label, fontsize=7, labelpad=5, fontweight='bold')
    bold_ticks(ax_line)
    if rho_p_in_legend and not LEGEND_INSIDE:
        # Avoid covering an entire wrap level with the two rho values.
        offset = ScaledTranslation(0, -28 / 72, fig.dpi_scale_trans)
        legend = ax_line.legend(loc='upper center', bbox_to_anchor=(0.36, 0),
                                bbox_transform=ax_line.transAxes + offset, ncol=2,
                                fontsize=7, edgecolor='black', facecolor='white', framealpha=0.92,
                                borderaxespad=0, borderpad=0.22, handlelength=0.95,
                                handletextpad=0.27, columnspacing=0.8)
    elif legend_below:
        # below the data, between the reference markers at 3 and 8 wraps
        legend = ax_line.legend(loc='lower center', fontsize=7, edgecolor='black', framealpha=0.92, facecolor='white',
                                handlelength=0.8, handletextpad=0.3, borderpad=0.3, labelspacing=0.25, borderaxespad=0.35)
    else:
        legend = ax_line.legend(loc='best', fontsize=7, edgecolor='black', framealpha=0.92,
                                facecolor='white', handlelength=1.3, handletextpad=0.4, borderpad=0.35,
                                labelspacing=0.3, borderaxespad=0.4)
    for text in legend.get_texts():
        text.set_fontweight('bold')
    if show_comparison and rho_p_in_legend and LEGEND_INSIDE and pre_type == 'pyramidal' and metric_col == 'single_psp_amplitude':      # MY symbols stay visible
        fig.canvas.draw()
        left, right = max(myminus_layers_by_type.values()), myplus_layer
        mark = [ax_line.transData.transform((v, tick_y)) for v in (left, right)]
        r = 3.2 * fig.dpi / 72
        box = legend.get_window_extent()
        if any(box.x0 - r < m[0] < box.x1 + r and box.y0 - r < m[1] < box.y1 + r for m in mark):
            frame = ax_line.get_window_extent()
            legend.remove()
            centre = ((mark[0][0] + mark[1][0]) / 2 - frame.x0) / frame.width
            legend = ax_line.legend(loc='lower center', bbox_to_anchor=(centre, 0), fontsize=7, edgecolor='black', framealpha=0.92, facecolor='white',
                                    handlelength=0.8, handletextpad=0.3, borderpad=0.3, labelspacing=0.25, borderaxespad=0.35)
            for text in legend.get_texts():
                text.set_fontweight('bold')
            fig.canvas.draw()
            box = legend.get_window_extent()
            print(f'legend moved between the MY symbols, free {box.x0 - mark[0][0] - r:.1f} and {mark[1][0] - r - box.x1:.1f} px at {fig.dpi:.0f} dpi')
    ax_line.grid(True, linewidth=0.4, alpha=0.15, linestyle='--')
    ax_line.set_axisbelow(True)

    if not show_comparison and not rho_p_in_legend:
        fig.tight_layout()
    return fig, {'myplus_layer': myplus_layer, 'group_info': group_info, 'rho_p_by_post': rho_p_by_post}


if __name__ == '__main__':
    df = pd.read_csv(CSV_PATH)
    fig, info = plot_combo(df, PRE_TYPE, CONN_STYLE, METRIC_COL, METRIC_LABEL, PANEL_TAG)
    png_path = os.path.join(OUT_DIR, 'Figure3b_combo_EPSP.png')
    svg_path = os.path.join(OUT_DIR, 'Figure3b_combo_EPSP.svg')
    fig.savefig(png_path, dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(svg_path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', png_path)
