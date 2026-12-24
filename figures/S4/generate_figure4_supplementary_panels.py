# -*- coding: utf-8 -*-
"""psp_spectral_centroid/psp_decay_tau/skewness/symmetry_index/initial_slope/"""
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from figure4_build import load_all, OUT_DIR
from figure4_radar_grouped import plot_panel_radar_grouped
from PIL import Image, ImageDraw, ImageFont

SIGNED_METRICS = {'kurtosis', 'skewness', 'initial_slope'}
DATA_MIN_ANCHORED_METRICS = {'psp_spectral_centroid', 'symmetry_index'}

AP_TIMING_CSV = os.path.join(os.path.dirname(__file__), 'ap_conduction_timing_by_phase.csv')


def _merge_ap_conduction_timing(data):
    if not os.path.exists(AP_TIMING_CSV):
        print(f'[merge_ap_conduction_timing] {AP_TIMING_CSV} 不存在，跳过（先运行'
              f'_extract_ap_conduction_timing.py）')
        return data
    ap_df = pd.read_csv(AP_TIMING_CSV)
    for short in list(data.keys()):
        df = data[short]
        if not len(df):
            continue
        sub = ap_df.loc[ap_df['conn'] == short, ['repeat', 'phase', 'conduction_time_ms', 'velocity_um_per_ms']]
        data[short] = df.merge(sub, on=['repeat', 'phase'], how='left')
    return data

# (metric_col, ylabel, title_prefix, out_tag, y_break)
METRICS = [
    ('paired_summation', 'Paired PSP Summation (mV)', 'Paired Summation',
     'supp_paired_summation', None),
    ('auc', r'Single PSP AUC (mV$\cdot$ms)', 'Single PSP AUC',
     'supp_auc', None),
    ('rise_time', 'PSP Rise Time (ms)', 'PSP Rise Time',
     'g_rise_time_vs_phase_merged', [(-0.5, 0.5), (6.5, 7.9), (10.2, 12.6)]),
    ('decay_time', 'PSP Decay Time (ms)', 'PSP Decay Time',
     'h_decay_time_vs_phase_merged', [(18, 25), (55, 66), (97, 116)]),
    ('half_width', 'PSP Half-width (ms)', 'PSP Half-width',
     'i_half_width_vs_phase_merged', [(19.5, 26), (53, 62), (94, 111)]),
    ('time_to_peak', 'PSP Time to Peak (ms)', 'PSP Time to Peak',
     'j_time_to_peak_vs_phase_merged', [(7.6, 9.3), (11.1, 13.6)]),
    ('psp_rise_time_10_90', 'PSP Rise Time 10-90% (ms)', 'PSP Rise Time 10-90%',
     'm_rise_time_10_90_vs_phase_merged', [(1.5, 2.8), (3.2, 5.3)]),
    ('kurtosis', 'PSP Waveform Kurtosis (a.u.)', 'Kurtosis', 'supp_kurtosis', None),
    # psp_spectral_centroid and psp_bandwidth_90 removed: the sampling interval in ms was taken as seconds (1.6 ms Welch
    # segments, 625 Hz bins) and the phase differences came from the float32 time stamps; see run_rev_panels.py LAYOUT
    ('psp_decay_tau', r'PSP Decay $\tau$ (ms)', r'Decay $\tau$', 'supp_psp_decay_tau',
     [(0, 26), (50, 74), (82, 107)]),
    ('skewness', 'PSP Waveform Skewness (a.u.)', 'Skewness', 'supp_skewness', None),
    ('symmetry_index', 'PSP Symmetry Index (a.u.)', 'Symmetry Index', 'supp_symmetry_index', None),
    ('initial_slope', 'PSP Initial Slope (mV/ms)', 'Initial Slope', 'supp_initial_slope',
     [(-7.6, -1.7), (-2.1, -0.2), (0.4, 2.6)]),
    ('total_auc', r'Paired-stim Total AUC (mV$\cdot$ms)', 'Paired Total AUC',
     'supp_paired_total_auc', None),
]


GROUP_A_COLS = {'paired_summation', 'auc', 'total_auc'}
KINETIC_AND_S3_PAIRS = (('initial', 'degradation'), ('initial', 'final'))
AP_TIMING_PAIRS = (('initial', 'recovery'), ('initial', 'final'))
AP_TIMING_COLS = {'conduction_time_ms', 'velocity_um_per_ms'}


def build_panels(data):
    data = _merge_ap_conduction_timing(data)
    for metric_col, ylabel, title_prefix, out_tag, y_break in METRICS:
        title = f'{title_prefix} vs Phase (4 connection types)'
        if metric_col in GROUP_A_COLS:
            sig_phases = None
        elif metric_col in AP_TIMING_COLS:
            sig_phases = ('recovery', 'final')
        else:
            sig_phases = ('degradation', 'final')
        mask_phases = ('minimum',) if metric_col == 'rise_time' else None
        floor_mode = 'data_min_anchored' if metric_col in DATA_MIN_ANCHORED_METRICS else 'zero_anchored'
        plot_panel_radar_grouped(data, metric_col, ylabel, title, out_tag,
                                  figsize=(3.0, 3.0),
                                  log_scale=(metric_col not in SIGNED_METRICS),
                                  sig_phases=sig_phases, mask_phases=mask_phases,
                                  floor_mode=floor_mode)


CELL_W, CELL_H = 1300, 1300
PAD = 6
LABEL_H = 26
N_COLS = 4
N_ROWS = 4


def compose():
    canvas = Image.new('RGB', (N_COLS * CELL_W, N_ROWS * CELL_H), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('arialbd.ttf', 20)
    except Exception:
        font = ImageFont.load_default()

    panel_letters = [chr(ord('a') + i) for i in range(26)]
    caption_lines = [
        'Supplementary Figure 4. Additional Section_4 (single-synapse continuous dynamic '
        'five-phase myelination, CSDS) metrics not included in main Figure 4 (which now only '
        'retains the PSP-existence panels a-f, k, l; see Methods), shown with EPSP (P-P/P-I) '
        'and IPSP (I-P/I-I) connections combined in the same panel (four independent groups per '
        'phase, same raincloud style as main Figure 4b/c/k/l) across the '
        'Initial/Degradation/Minimum/Recovery/Final myelination phases. '
        'Panels (a)-(b) (paired summation, single-stimulus AUC) use '
        'the same PSP-existence statistical framework as main Figure 4b/c/k/l. Panels (c)-(g) '
        'are kinetics metrics (rise time, decay time, half-width, time-to-peak, 10-90% rise '
        'time); their Minimum-phase value is a detection-floor placeholder (hard-set to 0 when '
        'single-stimulus amplitude<=0.1 mV, see Methods), not real decay/rise kinetics, so only '
        'two paired comparisons (matched by repeat_index) are reported per connection type: '
        'Initial vs Degradation (early graded kinetic change, if any) and Initial vs Final (net '
        'reversibility; mostly non-significant, serving as a negative control confirming that '
        'the model does not confound axonal myelin state with the synapse\'s own fixed Exp2Syn '
        'tau1/tau2 kinetics). Decay time and half-width additionally have no Degradation/Recovery '
        'data point for I-P/I-I: a periodic myelin-parameter-update event lands inside the '
        'single-stimulus analysis window at those two phases for the slower-decaying IPSP (jump '
        'at ~20-50 ms post-stimulus, vs peak at ~12 ms), forcing the window to be truncated '
        'before the trace reaches the decay/half-amplitude threshold; amplitude, rise time and '
        'time-to-peak (all resolved before the truncation point) are unaffected and remain fully '
        'measured at every phase (see corrected_single_stim_metrics.csv). Panels (h)-(n) are PSP '
        'waveform-shape / time-frequency metrics '
        'ported from the Section_3 metric set (calculate_psp_metrics) using an identical '
        'formulation; same Minimum-phase gating as panels (c)-(g) (amplitude detection failure '
        'makes these undefined/NaN only at Minimum; Initial/Degradation/Recovery/Final are all '
        'genuinely measured), so both Initial-vs-Degradation and Initial-vs-Final paired '
        'comparisons are reported. Initial slope is computed as the interpolated average slope '
        'between 10% and 50% of peak amplitude on the rising edge (sign-preserving: positive for '
        'EPSP, negative for IPSP); decay tau is only defined when the truncated analysis window '
        '(Recovery/Degradation for I-P/I-I, see Methods) is long enough to reach the 37%-decay '
        'threshold. Panels rise time, decay time, half-width, time-to-peak, 10-90% rise time, '
        'decay tau, initial slope and 90% bandwidth use a broken y-axis (2-3 segments, marked by '
        '"//") because the four connection types occupy non-overlapping magnitude tiers (e.g. '
        'decay time: EPSP ~20 ms << I-P ~60 ms << I-I ~105 ms); each segment is scaled to its own '
        'tier so that the small (sub-millisecond to few-percent) but statistically significant '
        'paired shift within a given connection type across phases remains visible rather than '
        'being flattened by the between-type range.',
        '2026-07-27 addition: paired-stimulus total AUC uses the same '
        'PSP-existence framework as panels (a)-(b). '
        '(AP conduction time and AP conduction velocity, extracted from the same '
        'two-node axonal probe used in Section 3, were evaluated but are not included in this '
        'figure: their Degradation-phase gap reflects a localized, sub-regenerative axonal '
        'checkpoint failure that coexists with successful terminal-level synaptic transmission '
        '(Figure 4e), a distinct and more nuanced phenomenon than the simple '
        'Minimum-phase-has-no-PSP gating used throughout the rest of this figure; reporting it '
        'here would require a disproportionate amount of explanatory text for two panels, so it '
        'is omitted from the main supplementary set and available as standalone panels on '
        'request.)', '',
    ]

    for idx, (metric_col, ylabel, title_prefix, out_tag, y_break) in enumerate(METRICS):
        letter = panel_letters[idx]
        fname = f'Figure4{out_tag}.png'
        fpath = os.path.join(OUT_DIR, fname)
        col, row = idx % N_COLS, idx // N_COLS
        x0, y0 = col * CELL_W, row * CELL_H
        if os.path.exists(fpath):
            im = Image.open(fpath).convert('RGB')
            scale = min((CELL_W - 2 * PAD) / im.width, (CELL_H - 2 * PAD - LABEL_H) / im.height)
            new_size = (int(im.width * scale), int(im.height * scale))
            im = im.resize(new_size, Image.LANCZOS)
            px = x0 + PAD + (CELL_W - 2 * PAD - new_size[0]) // 2
            py = y0 + LABEL_H + PAD
            canvas.paste(im, (px, py))
        else:
            draw.text((x0 + PAD, y0 + LABEL_H + 40), '(missing)', fill='red', font=font)
        draw.rectangle([x0, y0, x0 + CELL_W - 1, y0 + CELL_H - 1], outline='black', width=1)
        draw.text((x0 + PAD, y0 + 2), f'({letter})', fill='black', font=font)
        caption_lines.append(f'({letter}) {title_prefix} vs phase (EPSP+IPSP combined).')

    out_path = os.path.join(OUT_DIR, 'Supplementary_Figure_4.png')
    canvas.save(out_path, dpi=(300, 300))
    canvas.save(out_path[:-4] + '.tiff', compression='tiff_lzw')
    print('Saved:', out_path)
    print('Total panels placed:', len(METRICS))

    with open(os.path.join(OUT_DIR, 'Supplementary_Figure_4_caption.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(caption_lines))
    print('Saved caption text.')


if __name__ == '__main__':
    data = load_all()
    build_panels(data)
    compose()
