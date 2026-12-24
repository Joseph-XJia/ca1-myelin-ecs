# -*- coding: utf-8 -*-
"""Redraw Figure 5 panels from one validated S5 batch, without changing inputs.

Supply --input-root / S5_INPUT_ROOT and --out-dir / FIG_OUT_DIR (new or empty).
The normalised tree uses experimental_group_<group>/run_<NN>/data, with either
run_metadata.json recording the original run path or a SOURCE.txt containing
"<group>_r<N> <- s5u2_d20cap06_n500" per run. Native final runs also work.
Synthetic inputs require --test-data plus a .s5-test-data marker in the root.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from s5_inputs import BATCH, GROUPS, XTICK_SHORT, RunIndex, output_dir

HERE = Path(__file__).resolve().parent
# letters of the final Fig 5 (a-k). Interval distributions, STA/SFC, PCA distances and decoding are in Supplementary Fig 5,
# so they go to S5_extra. e and j need S5_FIG5E_W/S5_FIG5E_H and S5_FIG5BANDS_W.
LAYOUT = {
    "B_cell_composition": "b", "C_connection_density": "c", "D_weight_vs_distance": "d", "E_waveforms": "e", "K_raster_repeat1": "f",
    "firing_rate_group_comparison_mean": "g", "G_psd_curve": "h", "H_spectrogram": "i", "J_band_power": "j", "I_nonlinear_dynamics": "k",
    "Y_cell_spatial_distribution_normal_high_run01": "a_left", "Y2_network_connectivity_3d_normal_high_run01": "a_right",
}

CORE = {
    "summary": ("extract_s5_metrics_summary", ()),
    "structural": ("structural_group_panels", ()),
    "lfp": ("lfp_curve_group_panels", ()),
    "firing": ("firing_rate_group_comparison", ("--compact", "--ratio", "2.3")),
    "manifold": ("manifold_group_panels", ()),
    "metrics": ("metric_group_panels", ()),
    "scatter": ("generate_figure5_panels", ()),
    "raster": ("fig5_raster_alternative", ()),
}
OPTIONAL = {
    "nonlinear": ("nonlinear_group_panels", ()),
    "waveforms": ("fig5_spike_waveforms_soma", ()),
}
EXPECTED = {
    "summary": ("data/s5_metrics_summary.csv",),
    "structural": ("B_cell_composition.png", "C_connection_density.png", "D_weight_vs_distance.png"),
    "lfp": ("E_isi_distribution.png", "G_psd_curve.png", "H_spectrogram.png", "connectivity/J_sta_sfc.png"),
    "firing": ("firing_rate_group_comparison_mean.png", "firing_rate_group_comparison_mean_contrasts.csv"),
    "manifold": ("L1_manifold_dist_healthy.png", "M_svm_decoding_rbf.png", "s5_decoding_results.csv"),
    "metrics": ("s5_all_metrics_contrasts.csv", "A1_fr_pyr.png", "A2_fr_int.png"),
    "scatter": ("F_fr_vs_isicv_scatter.png",),
    "raster": ("K_raster_repeat1.png",),
    "nonlinear": ("I_nonlinear_dynamics.png", "nonlinear_dynamics/s5_nonlinear_contrasts.csv"),
    "waveforms": tuple(f"H2_spike_waveform_pyramidal_{g}.png" for g in GROUPS),
}


def preflight(index, wanted, auxiliary):
    """Reject missing runs, ambiguous files and inconsistent endpoints before rendering."""
    if "structural" in wanted:
        index.files("cell_type_layer_data", "mat")
        index.files("connection_analysis", "mat")
    if "raster" in wanted and 1 not in index.blocks:
        raise ValueError("The raster requires repeat 1")
    summaries = {}
    if wanted & {"summary", "metrics", "scatter"}:
        summaries = {(g, r): doc for g, r, doc in index.summaries()}
    if wanted & {"firing", "raster", "lfp", "manifold"}:
        from spike_train_qc import load_sim_spike_trains

        for g, r, path in index.files("sim_spike_trains", "mat"):
            cells, duration, qc = load_sim_spike_trains(path, verbose=False)
            if summaries:
                for ct in cells:
                    counts = summaries[g, r].get("firing_rate", {}).get(ct, {})
                    mean = counts.get("mean")
                    rate = 1000.0 * qc[ct]["n_spikes_qc"] / (len(cells[ct]) * duration)
                    if (mean is not None and math.isfinite(float(mean))
                            and not math.isclose(rate, float(mean), rel_tol=1e-6, abs_tol=1e-8)):
                        raise ValueError(f"{g} r{r} {ct}: spike rate {rate} != summary {mean}; "
                                         "check source and counting window")
                    if counts.get("n", len(cells[ct])) != len(cells[ct]):
                        raise ValueError(f"{g} r{r} {ct}: inconsistent cell counts")
    if "lfp" in wanted:
        index.metrics_files()
    if "nonlinear" in wanted:
        from nonlinear_group_panels import FOREST_METRICS, load_table

        load_table(index, auxiliary["nonlinear"], [key for key, _, _ in FOREST_METRICS])
    if "waveforms" in wanted:
        from fig5_spike_waveforms_soma import load_templates

        load_templates(index, auxiliary["waveforms"])


def _run(script, args, name, env, out):
    log = out / "logs" / f"{name}.log"
    print(f"Running {name} ...", flush=True)
    with log.open("x", encoding="utf-8") as f:
        result = subprocess.run([sys.executable, "-B", str(HERE / f"{script}.py"), *args],
                                cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{name} exited {result.returncode}; see {log}")


def render(index, out, wanted, auxiliary):
    # Never patch source code or clear previous output. Only this invocation's
    # private staging tree is moved; no panel is published on subprocess failure.
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Use a new or empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "_s5_raw"
    raw.mkdir()
    (out / "logs").mkdir()
    env = dict(os.environ, FIG_OUT_DIR=str(raw), S5_INPUT_ROOT=str(index.root),
               S5_SUMMARY_DIR=str(raw / "data"), S5_TEST_DATA=str(int(index.test)),
               S5_LFP_TO_UV="1", S5_PSD_YSCALE="1", S5_STA_DEMEAN="1", S5_SPEC_DB="1",
               S5_PSD_SMOOTH="3", S5_SPEC_FMAX="30", S5_PSD_FMAX="50",
               PYTHONIOENCODING="utf-8", MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
    if "waveforms" in wanted:
        env["S5_WAVEFORM_NPZ"] = str(auxiliary["waveforms"])
    if "nonlinear" in wanted:
        env["S5_NONLINEAR_CSV"] = str(auxiliary["nonlinear"])
    for name, (script, args) in {**CORE, **OPTIONAL}.items():
        if name not in wanted:
            continue
        _run(script, args, name, env, out)
        for rel in EXPECTED[name]:
            if not (raw / rel).is_file():
                raise RuntimeError(f"{name} did not produce {rel}")
        if name == "firing":
            _run(script, ["--tag", "_wide"], "firing_wide", env, out)
        if name == "lfp":
            alt = raw / "alternatives"
            _run(script, ["--only", "h,j"], "lfp_alternatives",
                 dict(env, FIG_OUT_DIR=str(alt), S5_STA_DEMEAN="0", S5_SPEC_DB="0"), out)

    fig, extra = out / "Fig5", out / "S5_extra"
    fig.mkdir()
    extra.mkdir()
    for file in sorted(raw.rglob("*")):
        if not file.is_file():
            continue
        rel = file.relative_to(raw)
        letter = LAYOUT.get(file.stem)
        if rel.parts[0] == "alternatives" and file.stem in ("H_spectrogram", "J_sta_sfc"):
            tag = "linear" if file.stem == "H_spectrogram" else "absolute_level"
            dest = extra / f"Fig5_alternative_{file.stem}_{tag}{file.suffix}"
        elif letter:
            dest = fig / f"Fig5{letter}_{file.name}"
        elif rel.parts[0] == "data":
            dest = out / rel
        else:
            dest = extra / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        file.rename(dest)
    report = {
        "batch": "SYNTHETIC_TEST" if index.test else BATCH,
        "input_root": str(index.root), "panels": sorted(wanted),
        "auxiliary": {k: str(p) for k, p in auxiliary.items() if k in wanted},
        "repeats": index.blocks, "network_schaffer_seeds": index.seeds or "not supplied",
        "conditions": XTICK_SHORT, "G1_G2": "glial composition",
        "unit": "shared-seed repeat, not group, time bin or cell",
        "contrasts": "high-low, G2-G1, (high-low)G2-(high-low)G1; pairs second-first",
        "test": "two-sided within-repeat t; Holm(4) on the four simple contrasts per outcome",
    }
    (out / "s5_plot_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("S5 plots complete:", out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", "--root", default=os.environ.get("S5_INPUT_ROOT"))
    parser.add_argument("--out-dir", "--output-root", default=os.environ.get("FIG_OUT_DIR"))
    parser.add_argument("--only", "--panels", help="Comma separated: " + ",".join([*CORE, *OPTIONAL]))
    parser.add_argument("--waveform-npz", default=os.environ.get("S5_WAVEFORM_NPZ"))
    parser.add_argument("--nonlinear-csv", default=os.environ.get("S5_NONLINEAR_CSV"))
    parser.add_argument("--test-data", action="store_true", help="Only for a marked synthetic fixture")
    parser.add_argument("--validate-only", action="store_true", help="Check selected inputs without rendering or writing")
    args = parser.parse_args(argv)
    auxiliary = {"waveforms": args.waveform_npz, "nonlinear": args.nonlinear_csv}
    wanted = ({x.strip() for x in args.only.split(",")} if args.only is not None else
              set(CORE) | {key for key, path in auxiliary.items() if path})
    unknown = wanted - CORE.keys() - OPTIONAL.keys()
    if unknown:
        parser.error(f"Unknown panels: {sorted(unknown)}")
    for key in wanted & OPTIONAL.keys():
        if not auxiliary[key]:
            parser.error(f"{key} requires a separately sourced final input")
        auxiliary[key] = Path(auxiliary[key]).expanduser().resolve(strict=True)
    try:
        index = RunIndex(args.input_root, test=args.test_data)
        if args.out_dir or not args.validate_only:
            out = output_dir(index.root, args.out_dir)
        preflight(index, wanted, auxiliary)
        print(f"Verified {'SYNTHETIC_TEST' if index.test else BATCH}, repeats {index.blocks}; "
              f"requested: {', '.join(sorted(wanted))}")
        if not index.seeds:
            print("No run manifests supplied: seed values cannot be independently verified.")
        if args.only is None:
            print("Separate inputs not selected:", sorted(OPTIONAL.keys() - wanted),
                  "; Fig5a uses the standalone spatial scripts.")
        if not args.validate_only:
            render(index, out, wanted, auxiliary)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
