# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from figure4_build import (CONN_TYPES, PHASES, PHASE_LABELS, PHASE_COLORS, OUT_DIR,  # noqa: E402
                            _sig_bracket_pairs)

FONT_SIZE = 7
FONT_KW = dict(fontsize=FONT_SIZE, fontweight='bold', fontfamily='Arial')
SIG_FONT_KW = dict(fontsize=5.0, fontweight='bold', fontfamily='Arial')

# S4_RADAR_COMPACT=1 draws them on one fixed canvas of
# 2.05 x 2.18 in, data circle a little larger than before, without the legend (exported once by save_legend) and with a short title.
# Unset: the layout, byte for byte.
COMPACT = os.environ.get('S4_RADAR_COMPACT') == '1'
C_SIZE, C_RADIUS, C_CENTRE = (2.05, 2.18), 0.475, 0.99  # canvas, data circle and height of its centre above the bottom, in inches
C_TITLES = {'time_to_peak': ('PSP time to peak', ' ms'), 'rise_time': ('PSP rise time', ' ms'), 'auc': ('PSP area under the curve', ' mV·ms'),
            'psp_rise_time_10_90': ('PSP 10–90% rise time', ' ms'), 'decay_time': ('PSP decay time', ' ms'),
            'total_auc': ('Paired total area', ' mV·ms'), 'initial_slope': ('PSP initial slope', ' mV/ms'),
            'symmetry_index': ('PSP symmetry index', ''), 'kurtosis': ('PSP kurtosis', '')}

N_GROUPS = len(PHASES)
N_PER_GROUP = len(CONN_TYPES)
N_AXES = N_GROUPS * N_PER_GROUP
ANGLE_STEP = 2 * np.pi / N_AXES
ANGLES = np.arange(N_AXES) * ANGLE_STEP


def _axis_index(phase_idx, conn_idx):
    return phase_idx * N_PER_GROUP + conn_idx


def _tangent_rotation_deg(theta_rad):
    screen_deg = 90.0 - np.degrees(theta_rad)
    rot = screen_deg + 90.0
    rot = (rot + 180.0) % 360.0 - 180.0
    if rot > 90.0:
        rot -= 180.0
    elif rot <= -90.0:
        rot += 180.0
    return rot


def _mean_sem(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    # A single detected IPSP is not a group mean with zero uncertainty.
    if n < 2:
        return np.nan, np.nan
    return float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(n))


def plot_panel_radar_grouped(data, metric_col, ylabel, title, out_tag,
                              figsize=(2.5, 2.5), log_floor_frac=0.02, log_scale=True,
                              mask_phases=None, sig_phases=None, floor_mode='zero_anchored',
                              legend=True, title_text=None, out_dir=None, radius_in=None, dpi=400):
    """legend / title_text ('{scale}' is replaced by the radial-scale note) / out_dir / dpi: for wide-layout panels.
    radius_in: radius of the data circle in inches, the polar axes placed by hand and no tight_layout, so that panels drawn on
    different canvases keep one size (the labels outside the circle are clip_on=False)."""
    mask_phases = set(mask_phases or ())
    # Untruncated xlsx: subthreshold PSPs can carry a noise peak time and zero
    # rise/decay placeholders. Match the >0.1 mV gate of the extended shape
    # metrics, for both displayed values and paired tests. AUC is not gated.
    if metric_col in {'time_to_peak', 'rise_time', 'decay_time', 'half_width'}:
        data = {short: df[df.amplitude > 0.1] if len(df) else df for short, df in data.items()}
    means = np.full(N_AXES, np.nan)
    sems = np.full(N_AXES, np.nan)
    for pi, ph in enumerate(PHASES):
        for ci, (_, short, _, _, _) in enumerate(CONN_TYPES):
            df = data.get(short)
            if df is None or not len(df) or metric_col not in df.columns or ph in mask_phases:
                continue
            phase = df.loc[df['phase'] == ph]
            if phase['repeat'].duplicated().any():
                raise ValueError(f'{short}/{ph}: duplicate S4 radar repeat')
            vals = phase[metric_col].dropna().values
            m, s = _mean_sem(vals)
            idx = _axis_index(pi, ci)
            means[idx], sems[idx] = m, s

    finite = np.isfinite(means)
    hi_vals = means[finite] + np.nan_to_num(sems[finite])
    lo_vals = means[finite] - np.nan_to_num(sems[finite])
    y_max = (hi_vals.max() * 1.12) if hi_vals.size else 1.0

    if log_scale:
        if floor_mode == 'data_min_anchored':
            data_min = float(lo_vals.min()) if lo_vals.size else y_max * log_floor_frac
            data_min = max(data_min, 1e-9)
            log_span_data = max(np.log10(y_max) - np.log10(data_min), 1e-6)
            headroom_dec = max(log_span_data * log_floor_frac * 6.0, 0.04)
            floor = max(10 ** (np.log10(data_min) - headroom_dec), 1e-9)
        else:
            floor = max(y_max * log_floor_frac, 1e-9)
        log_lo, log_hi = np.log10(floor), np.log10(y_max)

        def _to_r(v):
            v = np.asarray(v, dtype=float)
            r = np.full(v.shape, np.nan)
            mask = np.isfinite(v)
            vv = np.clip(v[mask], floor, None)
            r[mask] = (np.log10(vv) - log_lo) / (log_hi - log_lo)
            return r
        zero_r = None
    else:
        floor = (lo_vals.min() * 1.05) if lo_vals.size and lo_vals.min() < 0 else \
            (lo_vals.min() * 0.95 if lo_vals.size else 0.0)
        span = max(y_max - floor, 1e-9)

        def _to_r(v):
            v = np.asarray(v, dtype=float)
            r = np.full(v.shape, np.nan)
            mask = np.isfinite(v)
            r[mask] = (v[mask] - floor) / span
            return r
        zero_r = (0.0 - floor) / span if floor < 0 < y_max else None

    r = _to_r(means)
    r_hi = _to_r(means + sems)
    r_lo = _to_r(np.maximum(means - sems, floor) if log_scale else means - sems)

    fig = plt.figure(figsize=C_SIZE if COMPACT else figsize)
    if COMPACT:
        W, H = C_SIZE
        ax = fig.add_axes([0.5 - C_RADIUS / W, (C_CENTRE - C_RADIUS) / H, 2 * C_RADIUS / W, 2 * C_RADIUS / H], projection='polar')
    elif radius_in:
        w, h = 2 * radius_in / figsize[0], 2 * radius_in / figsize[1]
        ax = fig.add_axes([0.5 - w / 2, 0.5 - h / 2, w, h], projection='polar')
    else:
        ax = fig.add_subplot(111, projection='polar')
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)

    for pi, ph in enumerate(PHASES):
        a0 = ANGLES[_axis_index(pi, 0)] - ANGLE_STEP / 2
        ax.bar(a0 + ANGLE_STEP * N_PER_GROUP / 2, 1.0, width=ANGLE_STEP * N_PER_GROUP * 0.985,
               bottom=0, color=PHASE_COLORS[ph], alpha=0.12, edgecolor='none', zorder=0)

    for ci, (_, short, psp, color, marker) in enumerate(CONN_TYPES):
        idxs = [_axis_index(pi, ci) for pi in range(N_GROUPS)]
        ang_series = ANGLES[idxs]
        r_series = r[idxs]
        ang_closed = np.concatenate([ang_series, ang_series[:1]])
        r_closed = np.concatenate([r_series, r_series[:1]])
        ax.plot(ang_closed, r_closed, color=color, lw=1.2, alpha=0.9, zorder=3)
    for pi in range(N_GROUPS):
        for ci, (_, short, psp, color, marker) in enumerate(CONN_TYPES):
            idx = _axis_index(pi, ci)
            if not np.isfinite(r[idx]):
                continue
            ax.plot(ANGLES[idx], r[idx], marker=marker, markersize=3.4, markerfacecolor=color,
                     markeredgecolor='black', markeredgewidth=0.3, zorder=4,
                     label=f'{short} ({psp})' if pi == 0 else None)
            if np.isfinite(r_lo[idx]) and np.isfinite(r_hi[idx]):
                ax.plot([ANGLES[idx], ANGLES[idx]], [r_lo[idx], r_hi[idx]], color=color,
                        lw=0.9, alpha=0.8, zorder=2)

    theta_ring = np.linspace(0, 2 * np.pi, 200)
    ax.plot(theta_ring, np.zeros_like(theta_ring), ls=':', color='gray', lw=1.0, zorder=1)
    if zero_r is not None:
        ax.plot(theta_ring, np.full_like(theta_ring, zero_r), ls='-', color='dimgray',
                lw=0.8, alpha=0.7, zorder=1)

    r_conn_label = 1.28
    r_arc = 1.58
    r_phase_label = r_arc + 0.20
    if COMPACT:
        r_conn_label, r_arc, r_phase_label = 0.735 / C_RADIUS, 0.85 / C_RADIUS, 0.935 / C_RADIUS

    r_sig = 0.572 / C_RADIUS if COMPACT else 1.0 + (r_conn_label - 1.0) * 0.3
    sig_phase_set = set(sig_phases) if sig_phases is not None else None
    for pi, ph in enumerate(PHASES):
        if ph == 'initial':
            continue
        if sig_phase_set is not None and ph not in sig_phase_set:
            continue
        sig = _sig_bracket_pairs(data, metric_col, 'initial', ph)
        for ci, (_, short, _, color, _) in enumerate(CONN_TYPES):
            if short not in sig:
                continue
            idx = _axis_index(pi, ci)
            if not np.isfinite(r[idx]):
                continue
            mark, _p = sig[short]
            ax.text(ANGLES[idx], r_sig, mark, color=color, ha='center', va='center',
                    zorder=6, clip_on=False, **(FONT_KW if COMPACT else SIG_FONT_KW))

    conn_short_labels = [short for _, short, _, _, _ in CONN_TYPES]
    for idx, ang in enumerate(ANGLES):
        ax.text(ang, r_conn_label, conn_short_labels[idx % N_PER_GROUP], ha='center',
                va='center', zorder=5, clip_on=False, **FONT_KW)

    inset = ANGLE_STEP * 0.18
    for pi, ph in enumerate(PHASES):
        a_start = ANGLES[_axis_index(pi, 0)] - ANGLE_STEP / 2 + inset
        a_end = ANGLES[_axis_index(pi, N_PER_GROUP - 1)] + ANGLE_STEP / 2 - inset
        arc_theta = np.linspace(a_start, a_end, 30)
        ax.plot(arc_theta, np.full_like(arc_theta, r_arc), color='black', lw=1.6,
                zorder=6, clip_on=False, solid_capstyle='butt')
        mid = (a_start + a_end) / 2
        ax.text(mid, r_phase_label, PHASE_LABELS[pi], ha='center', va='center', zorder=6,
                clip_on=False, rotation=_tangent_rotation_deg(mid), rotation_mode='anchor',
                **FONT_KW)

    ax.set_xticks(ANGLES)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.25)
    handles, labels = legend_handles()
    if legend and not COMPACT:
        fig.legend(handles, labels, loc='lower right', bbox_to_anchor=(0.99, 0.01),
                   frameon=True, edgecolor='black', framealpha=0.9, handlelength=1.1,
                   prop=dict(size=FONT_SIZE, weight='bold', family='Arial'),
                   borderaxespad=0.2, labelspacing=0.3, handletextpad=0.4)
    scale_tag = f'log radial, floor={floor:.2g}' if log_scale else f'linear radial, range=[{floor:.2g}, {y_max:.2g}]'
    out = out_dir or OUT_DIR
    if COMPACT:
        name, unit = C_TITLES[metric_col]
        num = lambda v: f'{v:.2g}'.replace('-', '\u2212')
        scale = f'log scale, floor {num(floor)}{unit}' if log_scale else f'linear scale, {num(floor)} to {num(y_max)}{unit}'
        fig.text(0.5, 1 - 0.02 / C_SIZE[1], f'{name}\n({scale})', ha='center', va='top', linespacing=1.15, **FONT_KW)
        for ext in ('png', 'svg'):
            fig.savefig(os.path.join(out, f'Figure4{out_tag}.{ext}'), dpi=dpi, facecolor='white')
        plt.close(fig)
        return
    ax.set_title(title_text.format(scale=scale_tag) if title_text else f'{title}\n({scale_tag})', pad=34, **FONT_KW)
    if not radius_in:
        fig.tight_layout()
    fig.savefig(os.path.join(out, f'Figure4{out_tag}.png'), dpi=dpi, bbox_inches='tight',
                facecolor='white')
    fig.savefig(os.path.join(out, f'Figure4{out_tag}.svg'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def save_legend(path, width=3.6, height=0.18, dpi=400):
    """One legend for the nine compact panels."""
    fig = plt.figure(figsize=(width, height))
    fig.legend(*legend_handles(), loc='center', ncol=4, frameon=False, handlelength=1.4, handletextpad=0.4, columnspacing=1.6,
               borderpad=0, borderaxespad=0, prop=dict(size=FONT_SIZE, weight='bold', family='Arial'))
    for ext in ('png', 'svg'):
        fig.savefig(f'{path}.{ext}', dpi=dpi, facecolor='white')
    plt.close(fig)


def legend_handles():
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=color, lw=1.2, marker=marker, markersize=3.4, markerfacecolor=color,
                      markeredgecolor='black', markeredgewidth=0.3) for _, _, _, color, marker in CONN_TYPES]
    return handles, [f'{short} ({psp})' for _, short, psp, _, _ in CONN_TYPES]
