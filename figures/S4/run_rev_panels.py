# -*- coding: utf-8 -*-
"""Redraw the single panels of Fig 4 and Supplementary Fig 4 from the revised S4 production (s4_prod_geom: unified axon geometry, Ra 35.4,
recalibrated weights, Crank-Nicolson 0.00625 ms, 8 repeats x 4 connections), with the submitted plotting scripts.

Steps
  1. the <conn>/repeat_<r>/ layout the scripts read is rebuilt from prod_r<k>/<conn>/repeat_<k+1>/ with hard links (no extra disk)
  2. Fig 4b: the heat-map matrices that the revised runs computed from the recorded segment currents of the postsynaptic cell
     (fig_data/spatial_lfp_heatmap_*_data.npz, P-P repeat 1) are put into the *_thin_plotdata.npz form that figure4_panel_b_lfp_heatmap.py reads,
     with the processing of generate_s4_spatial_heatmaps_v4_fixed.py: envelope-preserving decimation to about 2000 columns, PCHIP
     upsampling from 16 to 64 positions, colour limits +-(largest 99.5th percentile of |V| over the three directions)
  3. the submitted post-processing is re-run on the revised traces: _reanalyze_myelin_jump_artifact.py (truncates the analysis window where a
     voltage step from the 10 ms myelin update is detected; no step, no change) and _compute_s3_style_extended_metrics.py
  4. figure4_build.py, figure4_panel_b_lfp_heatmap.py and generate_figure4_supplementary_panels.py are run; their copies read the data folders
     from S4_BASE_DIR / S4_HEATMAP_DIR / FIG_OUT_DIR (plotting code unchanged)
  5. radar_linear_variants.py redraws the log-radius radar panels of Supp Fig 4 on a linear radius (kept in S4_extra as alternatives)
  6. the output files get the figure and panel letter of the submitted layout; everything else goes to S4_extra.  Supp Fig 4 follows the
     submitted figure (log radius), not its caption, except (c) and (e): see LAYOUT

    python figures/S4/run_rev_panels.py
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
REV = HERE.parents[1]
SRC = Path(os.environ.get("S4_SRC", REV / "results/ca1-only-soma-20-terminal0-v1/production/changing/baseline"))
MERGED = SRC / "merged"
HEAT = SRC / "heatmap_thin_plotdata"
RAW = REV / "figures_rev" / "_s4_raw"
# Use the measured held windows; a prior jump-correction CSV cannot replace the new somatic latency.
SCRIPTS = ["_compute_s3_style_extended_metrics.py", "_rebaseline_paired_metrics.py", "figure4_build.py",
           "figure4_panel_b_lfp_heatmap.py", "generate_figure4_supplementary_panels.py", "radar_linear_variants.py", "fig4bc_combined.py"]
LAYOUT = {
    # (b) and (c) in the layout: X/Y/Z heat maps stacked + phase strip, waveforms as a 2 x 2; the whole
    # block and its two halves (same height, axes aligned); the single heat maps and waveforms stay in S4_extra
    "Figure4bc_combined": ("Fig4", "b_c"), "Figure4b_heatmaps_stack": ("Fig4", "b"), "Figure4c_waveforms_2x2": ("Fig4", "c"),
    "Figure4_waveform_phase_legend": ("Fig4", "c_legend"),
    # (d)(e)(h)(i) as % of each repeat's Initial value
    "Figure4_percent_of_initial_amplitude": ("Fig4", "d"), "Figure4_percent_of_initial_energy": ("Fig4", "e"),
    "Figure4e_ap_conduction_margin_vs_phase": ("Fig4", "f"), "Figure4f_psp_vs_myelin_index": ("Fig4", "g"),
    "Figure4_percent_of_initial_paired_max_amplitude": ("Fig4", "h"), "Figure4_percent_of_initial_total_energy": ("Fig4", "i"),
    "Figure4j_time_to_peak_vs_phase_merged": ("SuppFig4", "a"), "Figure4g_rise_time_vs_phase_merged": ("SuppFig4", "b"),
    # Supp Fig 4 as submitted (checked against the figure embedded in the 8-2 manuscript, redrawn from the submitted data:
    # figures/S4_submitted_check): log radius, although the submitted caption says 'linear radial scale'.  The submitted (c) 90 %
    # bandwidth and (e) spectral centroid are replaced by the 10-90 % rise time and the decay time to 37 %: the
    # spectra took the sampling interval in ms as seconds (1.6 ms Welch segments, 625 Hz bins) and their phase differences came from the
    # float32 time stamps; computed in Hz, the I-I values are set by the 150 ms window, which ends with 20 % of the IPSP left
    "Figure4m_rise_time_10_90_vs_phase_merged": ("SuppFig4", "c"), "Figure4supp_auc": ("SuppFig4", "d"),
    "Figure4h_decay_time_vs_phase_merged": ("SuppFig4", "e"),
    "Figure4supp_paired_total_auc": ("SuppFig4", "f"), "Figure4supp_initial_slope": ("SuppFig4", "g"),
    "Figure4supp_symmetry_index": ("SuppFig4", "h"), "Figure4supp_kurtosis": ("SuppFig4", "i"),
}
# alternatives kept in S4_extra under these names: the paired-pulse summation panel the caption describes, and the linear-radius versions
EXTRA_NAMES = {"Figure4supp_paired_summation": "SuppFig4_alternative_e_paired_summation",
               "Figure4b_psp_amplitude_vs_phase_merged": "Fig4d_bar_version_psp_amplitude",
               "Figure4c_psp_energy_vs_phase_merged": "Fig4e_bar_version_psp_energy",
               "Figure4k_paired_max_amplitude_vs_phase_merged": "Fig4h_bar_version_paired_max_amplitude",
               "Figure4paired_energy_vs_phase_merged": "Fig4i_bar_version_paired_total_energy"}
PERCENT_PANELS = [("amplitude", "PSP Amplitude vs Phase"), ("energy", "PSP Energy vs Phase"),
                  ("paired_max_amplitude", "Paired PSP Max Amplitude vs Phase"), ("total_energy", "Paired PSP Total Energy vs Phase")]
# final heights at 100 % (_fixed_height_patch; fonts not rescaled): rows 3 and 4 of Fig 4, (d)(e)(f) and (g)(h)(i), lowered from about
# 2.26 in so that (a), (b)(c) and the two rows fit inside the page margins (the page: about 3.86 in left below (b)(c))
TARGET_HEIGHTS = {"Figure4_percent_of_initial_*": 2.04, "Figure4e_ap_conduction_margin_vs_phase": 2.04, "Figure4f_psp_vs_myelin_index": 2.04}


def merge_tree() -> None:
    n = 0
    repeats = sorted(glob.glob(str(SRC / "prod_r[0-9]*" / "*_to_*" / "repeat_*")))
    if len(repeats) != 32:
        raise ValueError("Expected four connections × eight verified repeats")
    for rep in repeats:
        rep = Path(rep)
        k = int(re.search(r"prod_r(\d+)", str(rep)).group(1))
        assert rep.name == f"repeat_{k + 1}", rep
        proof = json.loads((rep.parents[1] / "verified.json").read_text())
        record = json.loads((rep / "rev_manifest.json").read_text())
        if (proof["kind"] != "production" or proof["records"] != 4
                or record["environment"]["NIMG_REV_ARM"] != "baseline"
                or record["environment"]["NIMG_REV_CODE_DIGEST"] != proof["code"]
                or record["environment"]["NIMG_REV_GEOMETRY_DIGEST"] != proof["geometry"]
                or record["synapse"]["netcon_threshold_mV"] != 0 or record["repeat"] != k + 1):
            raise ValueError(f"Unverified S4 condition: {rep}")
        dst = MERGED / rep.parent.name / rep.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in rep.iterdir():
            if f.is_file() and not (dst / f.name).exists():
                try:
                    os.link(f, dst / f.name)
                except OSError:
                    shutil.copy2(f, dst / f.name)
                n += 1
    print(f"merged tree: {MERGED} ({n} new links)")


def decimate_for_display(tvec, data_2d, target_cols=2000):
    # same as _decimate_heatmap_for_display in figure4_panel_b_lfp_heatmap.py / Section_4_Simulation.py (envelope-preserving)
    n_time = data_2d.shape[-1]
    if n_time <= target_cols:
        return tvec, data_2d
    bin_size = int(np.ceil(n_time / target_cols))
    n_bins = int(np.ceil(n_time / bin_size))
    pad = n_bins * bin_size - n_time
    tvec_p = np.pad(np.asarray(tvec), (0, pad), mode="edge") if pad else np.asarray(tvec)
    data_p = np.pad(np.asarray(data_2d), ((0, 0), (0, pad)), mode="edge") if pad else np.asarray(data_2d)
    tvec_bins = tvec_p.reshape(n_bins, bin_size).mean(axis=1)
    data_bins3 = data_p.reshape(data_2d.shape[0], n_bins, bin_size)
    idx = np.argmax(np.abs(data_bins3), axis=2)
    return tvec_bins, np.take_along_axis(data_bins3, idx[:, :, None], axis=2)[:, :, 0]


def upsample_positions(positions, data_2d, n_out=64):
    # same as _upsample_along_positions in generate_s4_spatial_heatmaps_v4_fixed.py
    order = np.argsort(positions)
    pos_sorted, data_sorted = np.asarray(positions)[order], np.asarray(data_2d)[order]
    pos_new = np.linspace(pos_sorted[0], pos_sorted[-1], n_out)
    return pos_new, PchipInterpolator(pos_sorted, data_sorted, axis=0)(pos_new)


def convert_heatmap() -> None:
    # S4_HEATMAP_SRC: repeat folder of a full-mode P-P run, for a production run in light mode (no segment currents recorded)
    rep = Path(os.environ["S4_HEATMAP_SRC"]) if os.environ.get("S4_HEATMAP_SRC") else SRC / "prod_r0" / "pyramidal_to_pyramidal" / "repeat_1"
    src = glob.glob(str(rep / "fig_data" / "spatial_lfp_heatmap_*_data.npz"))
    assert len(src) == 1, src
    d = np.load(src[0], allow_pickle=True)
    t = np.asarray(d["tvec"], float)
    pos = {"z": d["z_positions"], "x": d["x_positions_elec"], "y": d["y_positions_elec"]}
    lfp = {a: np.asarray(d[f"lfp_data_{a}"], float) for a in pos}
    vmax = max(float(np.percentile(np.abs(v), 99.5)) for v in lfp.values())
    HEAT.mkdir(parents=True, exist_ok=True)
    for a in pos:
        t_disp, l_disp = decimate_for_display(t, lfp[a])
        p_up, l_up = upsample_positions(np.asarray(pos[a], float), l_disp)
        np.savez_compressed(HEAT / f"pyramidal_to_pyramidal_repeat_1_post_{a}_thin_plotdata.npz", t=t_disp, positions=p_up, lfp_data=l_up,
                            vmin=-vmax, vmax=vmax, axis=a, state="post",
                            title=f"Spatial LFP Heatmap - {a.upper()} (post-cell, recorded segment currents, revised run)\n{d['title_suffix']}")
    print(f"heat map (P-P repeat 1): {len(t)} samples -> {len(t_disp)} columns, 16 -> 64 positions, colour limit +-{vmax:.4g} uV "
          f"(in-run limit {float(d['lfp_vmax']):.4g})")


def patch(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    new = src
    for name, env in (("BASE_DIR", "S4_BASE_DIR"), ("OUT_DIR", "FIG_OUT_DIR"), ("FIXED_PLOTDATA_DIR", "S4_HEATMAP_DIR")):
        new = re.sub(rf"^{name} = (r'[^']+')\s*$", rf"{name} = os.environ.get('{env}', \1)", new, count=1, flags=re.M)
    if "_fixed_height_patch" not in new and "import _tiff_export_patch" in new:
        new = re.sub(r"^(import _tiff_export_patch.*)$", r"\1\nimport _fixed_height_patch  # noqa: F401", new, count=1, flags=re.M)
    if new != src:
        path.write_text(new, encoding="utf-8")


def main() -> int:
    merge_tree()
    convert_heatmap()
    RAW.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, S4_BASE_DIR=str(MERGED), S4_HEATMAP_DIR=str(HEAT), FIG_OUT_DIR=str(RAW), PYTHONIOENCODING="utf-8", MPLBACKEND="Agg",
               S4_NO_JUMP_CORRECTION="1", S4_PAIRED_BASELINE="single", FIG_TARGET_HEIGHTS=json.dumps(TARGET_HEIGHTS))
    bad = 0
    for s in SCRIPTS:
        patch(HERE / s)
        p = subprocess.run([sys.executable, str(HERE / s)], cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8")
        print(f"{s}: {'ok' if p.returncode == 0 else 'FAILED (%d)' % p.returncode}")
        (RAW / (Path(s).stem + ".log")).write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
        if p.returncode != 0:
            bad += 1
            print(p.stdout[-2500:], p.stderr[-3000:])
    for metric, title in PERCENT_PANELS:
        p = subprocess.run([sys.executable, str(HERE / "fig4_alternative_percent_of_initial.py"), metric, title], cwd=HERE, env=env,
                           capture_output=True, text=True, encoding="utf-8")
        print(f"fig4_alternative_percent_of_initial.py {metric}: {'ok' if p.returncode == 0 else 'FAILED (%d)' % p.returncode}")
        if p.returncode != 0:
            bad += 1
            print(p.stderr[-2000:])
    for folder in ("Fig4", "SuppFig4", "S4_extra"):
        out = REV / "figures_rev" / folder
        out.mkdir(parents=True, exist_ok=True)
        for old in out.iterdir():
            if old.suffix in (".png", ".svg", ".tiff"):
                old.unlink()
    for f in RAW.iterdir():
        if f.suffix not in (".png", ".svg", ".tiff"):
            continue
        folder, letter = LAYOUT.get(f.stem, ("S4_extra", ""))
        if letter:
            name = f"{folder}{letter}_{f.name}"
        elif f.stem in EXTRA_NAMES:
            name = EXTRA_NAMES[f.stem] + f.suffix
        elif f.stem.endswith("_linear"):
            name = "SuppFig4_alternative_linear_radius_" + f.name
        else:
            name = f.name
        shutil.move(str(f), REV / "figures_rev" / folder / name)
    missing = [s for s, (fo, le) in LAYOUT.items() if not (REV / "figures_rev" / fo / f"{fo}{le}_{s}.png").exists()]
    print("panels of the submitted layout not produced:", missing or "none")
    return bad


if __name__ == "__main__":
    sys.exit(main())
