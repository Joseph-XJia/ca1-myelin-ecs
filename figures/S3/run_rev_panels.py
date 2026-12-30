# -*- coding: utf-8 -*-
"""Redraw Fig 3b–i and Supplementary Fig 3a–j. For the final 15 °C batch, run
    S3_SRC=results/s3_c06 python run_rev_panels.py --audit
from the isolated server copy. This validates the existing merged data, exports
paired statistics, and never writes to the input or publication directories.

Legacy mode without --audit: revised S3 production (s3_prod_geom: unified axon geometry, Ra 35.4,
recalibrated weights, CVode; 8 repeats x 34 conditions), with the submitted plotting scripts.

Steps
  1. merge: figures_data/s3_prod_geom/prod_r<k>/myelin_wraps_gradient/layer_*/repeat_<k+1>/metrics.pkl -> one table with the columns of the
     submitted neuron_specific_myelin_complete_summary.MERGED_final.csv (as _merge_figure3_summary_csvs.py).  Each production repeat ran as
     its own job (prod_r<k> holds repeat k + 1; checked against the repeat field of every metrics.pkl).
     The *_gated columns follow _fix_psp_shape_metrics_gate.py (kept only where psp_present and |single PSP| > 0.1 mV).
  2. the layer_*/repeat_<r>/signals_minimal.npz layout that figure3_waveform_example.py reads is rebuilt with hard links (no extra disk).
  3. the copies of the plotting scripts read BASE_DIR / OUT_DIR from S3_BASE_DIR / FIG_OUT_DIR (plotting code unchanged) and are run.
  4. the output files get the figure and panel letter of the submitted layout; panels that are not in Fig 3 / Supp Fig 3 go to S3_extra.
Layout edits in the copy of figure3e_stacked_success_rate.py (the revised data have 10 + 7 wrap levels instead of 8 + 4): width ratio from the
level counts, canvas widened in proportion, legend in two rows, PNG/SVG saved with bbox_inches='tight' (the legend was clipped before).

    python figures/S3/run_rev_panels.py
"""
import argparse
import glob
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REV = HERE.parents[1]
SRC = Path(os.environ.get("S3_SRC", REV / "results/ca1-only-soma-20-terminal0-v1/production/static/baseline"))
MERGED = SRC / "merged" / "myelin_wraps_gradient"
CSV = MERGED / "neuron_specific_myelin_complete_summary.MERGED_final.csv"
RAW = REV / "figures_rev" / "_s3_raw"
GATE_COLUMNS = ["rise_time", "decay_time", "phase_delay", "psp_total_energy", "psp_area_under_curve",
                "temporal_sum_amplitude", "max_dv_dt", "psp_variability_index", "temporal_summation"]
SCRIPTS = ["generate_all_figure3_combos_slim2.py", "figure3e_stacked_success_rate.py", "figure3_waveform_example.py",
           "figure3f_waveforms_combined.py"]
# final heights at 100 %: the combo panels of
# Fig 3 and Supp Fig 3 at 2.150 in; the success-rate panel (g) keeps its own height; the row (e) + (f) at 2.45 in (user
# 21:24: (f) taller; 4.14 / 2.45 is the proportion of the arrangement of the four waveforms), (e) with it.  The first matching
# pattern applies, so the stem of (e) comes before *_SLIM2.
TARGET_HEIGHTS = {"Figure3c_terminal_ap_peak_combo_IPSP_SLIM2": 2.45, "*_SLIM2": float(os.environ.get("FIG3_COMBO_H", 2.15)), "Figure3f_waveform_examples_combined": 2.45}
# Revised layout: no temporal summation (previous SuppFig3b/h) at 15 °C.
LAYOUT = {
    "Figure3b_combo_EPSP_SLIM2": ("Fig3", "b"), "Figure3b_combo_IPSP_SLIM2": ("Fig3", "c"),
    "Figure3c_terminal_ap_peak_combo_EPSP_SLIM2": ("Fig3", "d"), "Figure3c_terminal_ap_peak_combo_IPSP_SLIM2": ("Fig3", "e"),
    # (f): the four waveform examples as one panel; the single panels stay in S3_extra
    "Figure3f_waveform_examples_combined": ("Fig3", "f"),
    "Figure3e_stacked_success_rate": ("Fig3", "g"),
    "Figure3f_single_psp_amplitude_combo_EPSP_SLIM2": ("Fig3", "h"), "Figure3f_single_psp_amplitude_combo_IPSP_SLIM2": ("Fig3", "i"),
    "Figure3l_psp_variability_index_combo_EPSP_SLIM2": ("SuppFig3", "a"),
    "Figure3i1_psp_total_energy_combo_EPSP_SLIM2": ("SuppFig3", "b"), "Figure3g1_rise_time_combo_EPSP_SLIM2": ("SuppFig3", "c"),
    "Figure3g2_decay_time_combo_EPSP_SLIM2": ("SuppFig3", "d"), "Figure3k_max_dv_dt_combo_EPSP_SLIM2": ("SuppFig3", "e"),
    "Figure3l_psp_variability_index_combo_IPSP_SLIM2": ("SuppFig3", "f"),
    "Figure3i1_psp_total_energy_combo_IPSP_SLIM2": ("SuppFig3", "g"), "Figure3g1_rise_time_combo_IPSP_SLIM2": ("SuppFig3", "h"),
    "Figure3g2_decay_time_combo_IPSP_SLIM2": ("SuppFig3", "i"), "Figure3k_max_dv_dt_combo_IPSP_SLIM2": ("SuppFig3", "j"),
}


def merge() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(SRC / "prod_r[0-9]*" / "myelin_wraps_gradient" / "layer_*" / "repeat_*" / "metrics.pkl"))):
        k = int(re.search(r"prod_r(\d+)", f).group(1))
        layer_dir = Path(f).parent.parent.name
        proof = json.loads((Path(f).parents[3] / "verified.json").read_text())
        record = json.loads(Path(f).with_name("rev_manifest.json").read_text())
        env = record["environment"]
        if (proof["kind"] != "production" or env["NIMG_REV_ARM"] != "baseline"
                or proof["code"] != env["NIMG_REV_CODE_DIGEST"] or proof["geometry"] != env["NIMG_REV_GEOMETRY_DIGEST"]
                or record["netcon_release_threshold_mV"] != 0):
            raise ValueError(f"Not a verified baseline trial: {f}")
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        d = {key: v for key, v in d.items() if key != "vf_json" and not key.startswith("vp_")}
        assert d.get("repeat") == k + 1 and Path(f).parent.name == f"repeat_{k + 1}", (f, d.get("repeat"), d.get("repeat_index"))
        d["_source_file"] = os.path.relpath(f, SRC)
        d["_layer_dir"], d["_repeat_dir"] = layer_dir, f"repeat_{k + 1}"
        rows.append(d)
        npz = Path(f).with_name("signals_minimal.npz")
        dst = MERGED / layer_dir / f"repeat_{k + 1}" / "signals_minimal.npz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                os.link(npz, dst)
            except OSError:
                shutil.copy2(npz, dst)
    if len(rows) != 272:
        raise ValueError(f"Expected 272 complete baseline trials, found {len(rows)}")
    df = pd.DataFrame(rows)
    present = df["psp_present"].fillna(False).astype(bool) & (pd.to_numeric(df["single_psp_amplitude"], errors="coerce").abs() > 0.1)
    for col in GATE_COLUMNS:
        df[f"{col}_gated"] = pd.to_numeric(df[col], errors="coerce").where(present, other=np.nan)
    # All readers select by name; no dependency on a missing old table header.
    if df.duplicated(["connection_type", "myelin_layers", "repeat"]).any():
        raise ValueError("Duplicate S3 measurement")
    df.to_csv(CSV, index=False)
    print(f"merged {len(df)} rows -> {CSV}")
    print(df.groupby(["connection_type", "myelin_layers"]).size().unstack(0).fillna(0).astype(int).to_string())
    return df


def patch(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    new = re.sub(r"^BASE_DIR = (r'[^']+')\s*$", r"BASE_DIR = os.environ.get('S3_BASE_DIR', \1)", src, count=1, flags=re.M)
    new = re.sub(r"^OUT_DIR = (r'[^']+')\s*$", r"OUT_DIR = os.environ.get('FIG_OUT_DIR', \1)", new, count=1, flags=re.M)
    if "_fixed_height_patch" not in new and "import _tiff_export_patch" in new:
        new = re.sub(r"^(import _tiff_export_patch.*)$", r"\1\nimport _fixed_height_patch  # noqa: F401", new, count=1, flags=re.M)
    if new != src:
        path.write_text(new, encoding="utf-8")


def render(raw, audit):
    bad = 0
    for s in SCRIPTS:
        if audit and s == "figure3_waveform_example.py":
            continue  # the combined panel uses this module directly
        if not audit:
            patch(HERE / s)
        # the dashed regression in the line panels uses only transmitting repeats
        env = dict(os.environ, S3_BASE_DIR=str(MERGED), FIG_OUT_DIR=str(raw), FIG3_FIT_SUCCESS_ONLY="1", PYTHONIOENCODING="utf-8",
                   MPLBACKEND="Agg", FIG_TARGET_HEIGHTS=json.dumps(TARGET_HEIGHTS))
        if audit:
            env["FIG3_JOURNAL_ONLY"] = "1"
        p = subprocess.run([sys.executable, str(HERE / s)], cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8")
        fails = [ln for ln in p.stdout.splitlines() if "FAILED" in ln or "[skip]" in ln]
        print(f"{s}: {'ok' if p.returncode == 0 else 'FAILED (%d)' % p.returncode} {fails if fails else ''}")
        if p.returncode != 0 or (audit and fails):
            bad += 1
            print(p.stdout[-2000:], p.stderr[-3000:])
        (raw / (Path(s).stem + ".log")).write_text(p.stdout + "\n" + p.stderr, encoding="utf-8")
    return bad


def audit_panels() -> int:
    from s3_paired_stats import export_tables, read_production

    export_tables(read_production(SRC), REV / "figures_data" / "s3_audit_20261217")
    out = REV / "figures_rev" / "_audit_20261217"
    with tempfile.TemporaryDirectory(dir=REV, prefix="s3_panels_") as staging:
        raw = Path(staging)
        if render(raw, audit=True):
            return 1
        files = [raw / (stem + ext) for stem in LAYOUT for ext in (".png", ".svg", ".tiff")]
        missing = [f.name for f in files if not f.is_file() or not f.stat().st_size]
        if missing:
            raise RuntimeError(f"Missing S3 panels: {missing}")
        for f in files:
            folder, letter = LAYOUT[f.stem]
            (out / folder).mkdir(parents=True, exist_ok=True)
            f.replace(out / folder / f"{folder}{letter}_{f.name}")
    print(f"Placed {len(LAYOUT)} panels (PNG, SVG, TIFF) -> {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="read-only final batch, separate figures and statistics")
    if parser.parse_args().audit:
        return audit_panels()

    MERGED.mkdir(parents=True, exist_ok=True)
    merge()
    RAW.mkdir(parents=True, exist_ok=False)
    patch(HERE / "figure3b_combo_epsp.py")
    bad = render(RAW, audit=False)
    for folder in ("Fig3", "SuppFig3", "S3_extra"):
        out = REV / "figures_rev" / folder
        out.mkdir(parents=True, exist_ok=True)
        for old in out.iterdir():
            if old.suffix in (".png", ".svg", ".tiff"):
                old.unlink()
    for f in RAW.iterdir():
        if f.suffix not in (".png", ".svg", ".tiff"):
            continue
        folder, letter = LAYOUT.get(f.stem, ("S3_extra", ""))
        name = f"{folder}{letter}_{f.name}" if letter else f.name
        shutil.move(str(f), REV / "figures_rev" / folder / name)
    placed = {stem for stem in LAYOUT if (REV / "figures_rev" / LAYOUT[stem][0] / f"{LAYOUT[stem][0]}{LAYOUT[stem][1]}_{stem}.png").exists()}
    print("panels of the submitted layout not produced:", sorted(set(LAYOUT) - placed) or "none")
    return bad


if __name__ == "__main__":
    sys.exit(main())
