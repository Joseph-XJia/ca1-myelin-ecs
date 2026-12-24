# -*- coding: utf-8 -*-
"""Redraw the single panels of Fig 2 and Supplementary Fig 2 with the revised S2 table (walls removed), using the submitted plotting scripts.

The scripts in this folder are copies of the first version's scripts in Section_2/Visualisation/*.py.  Three edits are applied to the copies
(idempotent), the plotting code itself is unchanged:
  * OUT_DIR can be set with the environment variable FIG_OUT_DIR (default: the script folder, as before)
  * `import _tiff_export_patch` after pyplot, so every PNG also gets the 900 dpi transparent TIFF used for the submission
  * the head room above the data (y max = data max x 1.15) can be set with FIG_YMAX_FACTOR; raised for T90, where the SP significance bar of the
    revised data otherwise sits on the legend
  * the hard-coded y floor can be set with FIG_YFLOOR; 0 for the anisotropy index, whose floor of 0.1 was chosen for the submitted values
    (0.27-0.45) and lies above all revised values (about 0.01)
  * mathtext in bold Arial (bold italic for the symbols), and the axis titles passed to the tight bounding box (see patch)
  * the table is passed with --csv (figures_data/s2_homog32/homogenization_results_rev.csv)

    python figures/S2/run_rev_panels.py [CSV SUFFIX]
    e.g. python figures/S2/run_rev_panels.py figures_data/s2_homog_dense/homogenization_results_dense20_skel.csv _dense20
         (panels into figures_rev/Fig2_dense20 and figures_rev/SuppFig2_dense20; without arguments the walls-removed table and Fig2/SuppFig2)
"""
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parents[2]
CSV = REV / "figures_data" / "s2_homog32" / "homogenization_results_rev.csv"
# panel size: every panel at SCALE x its size at the original
# figsize, by _fixed_height_patch (width) and a common height per kind, so that panels of one kind are exactly equally high: the comparison
# panels 1402 px at 600 dpi before scaling ((c) as well, whose y title is longer than its axes), T50/T90 1475 px (x10^n above the axes);
# the two scaling panels (d)(e) have a fixed canvas, scaled through FIG_SCALE
SCALE = 0.88
H_COMPARISON, H_WITH_OFFSET = 1402 / 600, 1475 / 600
WITH_OFFSET = ("homogenization_t50_comparison_all_layers.py", "homogenization_t90_comparison_all_layers.py")
PANELS = {
    "Fig2": [("a", "homogenization_alpha_comparison_all_layers.py"), ("b", "homogenization_lam_comparison_all_layers.py"),
             ("c", "homogenization_dstar_ratio_comparison_all_layers.py"), ("d_e", "homogenization_scaling_alpha_lam_dstar.py"),
             ("f", "homogenization_constrictivity_comparison_all_layers.py"), ("g", "homogenization_m_comparison_all_layers.py"),
             ("h", "homogenization_d_aniso_ratio_comparison_all_layers.py"), ("i", "homogenization_ssa_comparison_all_layers.py"),
             ("j", "homogenization_t50_comparison_all_layers.py"), ("k", "homogenization_t90_comparison_all_layers.py")],
    "SuppFig2": [("a", "homogenization_lamx_comparison_all_layers.py"), ("b", "homogenization_lamy_comparison_all_layers.py"),
                 ("c", "homogenization_aniso_comparison_all_layers.py", {"FIG_YFLOOR": "0"}), ("d", "homogenization_dstar_x_comparison_all_layers.py"),
                 ("e", "homogenization_dstar_y_comparison_all_layers.py"), ("f", "homogenization_width_cv_comparison_all_layers.py"),
                 ("g", "homogenization_width_p10_comparison_all_layers.py"), ("h", "homogenization_width_p90_comparison_all_layers.py"),
                 ("i", "homogenization_t10_comparison_all_layers.py")],
}


def patch(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    new = src
    if "FIG_OUT_DIR" not in new:
        new, n = re.subn(r"^OUT_DIR = _SCRIPT_DIR\s*$", 'OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", str(_SCRIPT_DIR)))', new, count=1, flags=re.M)
        assert n == 1, f"OUT_DIR line not found in {path.name}"
    if not re.search(r"^import os\s*$", new, flags=re.M):
        new, n = re.subn(r"^import argparse\s*$", "import argparse\nimport os", new, count=1, flags=re.M)
        assert n == 1, f"import argparse not found in {path.name}"
    if "_tiff_export_patch" not in new:
        new, n = re.subn(r"^import matplotlib\.pyplot as plt\s*$", "import matplotlib.pyplot as plt\nimport _tiff_export_patch  # noqa: F401", new, count=1, flags=re.M)
        assert n == 1, f"pyplot import not found in {path.name}"
    if "FIG_YMAX_FACTOR" not in new:
        new = new.replace("y_axis_max = global_max * 1.15", 'y_axis_max = global_max * float(os.environ.get("FIG_YMAX_FACTOR", "1.15"))')
    if "FIG_YFLOOR" not in new:
        new = re.sub(r"^Y_AXIS_FLOOR = ([0-9.eE+-]+)\s*$", r'Y_AXIS_FLOOR = float(os.environ.get("FIG_YFLOOR", "\1"))', new, count=1, flags=re.M)
    if 'mathtext.fontset"] = "custom"  # module level' not in new:
        # axis labels with subscripts (D*_x, D*_y, lambda_x, D_free) are written in mathtext; Arial for mathtext as in the dstar_x script
        new = new.replace("import _tiff_export_patch  # noqa: F401",
                          'import _tiff_export_patch  # noqa: F401\nmpl.rcParams["mathtext.fontset"] = "custom"  # module level\n'
                          'mpl.rcParams["mathtext.rm"] = "Arial"\nmpl.rcParams["mathtext.it"] = "Arial:italic"\nmpl.rcParams["mathtext.bf"] = "Arial:bold"', 1)
    # the labels are bold, so is the math in them: upright parts bold, symbols of physical quantities (alpha, lambda, delta, M, D) bold
    # italic, as in the submitted figure
    new = re.sub(r'^(\s*)mpl\.rcParams\["mathtext\.rm"\] = "Arial"\s*$', r'\1mpl.rcParams["mathtext.rm"] = "Arial:bold"', new, flags=re.M)
    new = re.sub(r'^(\s*)mpl\.rcParams\["mathtext\.it"\] = "Arial:italic"\s*$', r'\1mpl.rcParams["mathtext.it"] = "Arial:bold:italic"', new,
                 flags=re.M)
    # bbox_inches='tight' counts an axis title only as a point along its length (matplotlib collapses it for layout), so a y title longer
    # than the axes was cut off; the axis titles are passed explicitly, with a little more padding
    if "bbox_extra_artists" not in new:
        new = new.replace('bbox_inches="tight", pad_inches=0.03)',
                          'bbox_inches="tight", pad_inches=0.05,\n'
                          '                bbox_extra_artists=[lb for a in fig.axes for lb in (a.xaxis.label, a.yaxis.label) if lb.get_text()])')
    if "_fixed_height_patch" not in new and "import _tiff_export_patch" in new:
        new = re.sub(r"^(import _tiff_export_patch.*)$", r"\1\nimport _fixed_height_patch  # noqa: F401", new, count=1, flags=re.M)
    if new != src:
        path.write_text(new, encoding="utf-8")


def main() -> int:
    global CSV
    suffix = ""
    if len(sys.argv) not in (1, 3):
        raise SystemExit("Usage: run_rev_panels.py [CSV SUFFIX]")
    if len(sys.argv) == 3:
        CSV, suffix = (REV / sys.argv[1]).resolve(), sys.argv[2]
    if suffix == "_dense20":
        # Check before touching the destination: the earlier _full table has
        # pixel widths, not medial-axis widths (Fig 2f and Supp Fig 2f-h).
        if CSV.name != "homogenization_results_dense20_skel.csv":
            raise SystemExit("The formal 20 nm panels require homogenization_results_dense20_skel.csv")
        layers = ("stratum_oriens", "pyramidal_layer", "stratum_radiatum", "stratum_lacunosum")
        expected = {(layer, i, f"dense20_{i}_{layer}") for layer in layers for i in range(1, 9)}
        with CSV.open(encoding="utf-8-sig", newline="") as fh:
            pairs = [(r["sublayer"], int(r["repeat"]), r["file"]) for r in csv.DictReader(fh)]
        if set(pairs) != expected or len(pairs) != len(expected):
            raise SystemExit("Expected exactly eight distinct dense20 geometry pairs per sublayer")
    bad = 0
    for fig, items in PANELS.items():
        out = REV / "figures_rev" / f"{fig}{suffix}"
        out.mkdir(parents=True, exist_ok=True)
        for old in out.iterdir():
            if old.suffix in (".png", ".svg", ".tiff"):
                old.unlink()
        for label, script, *extra in items:
            path = HERE / script
            patch(path)
            height = SCALE * (H_WITH_OFFSET if script in WITH_OFFSET else H_COMPARISON)
            # head room 1.3 x the data maximum (was 1.15; already 1.3 for T90): at the smaller size the MY+/MY- legend, whose font size is
            # fixed, spreads over more layers and sat on the significance marks
            sizing = {"FIG_TARGET_SCALE": json.dumps({"*": SCALE}), "FIG_TARGET_HEIGHTS": json.dumps({"*": height}), "FIG_SCALE": str(SCALE),
                      "FIG_YMAX_FACTOR": "1.3"}
            env = dict(os.environ, FIG_OUT_DIR=str(out), PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
            env.update(sizing)
            if suffix == "_dense20":
                env["FIG_FIT_BY_STATE"] = "1"  # Fig 2d,e: two descriptive power laws, not one pooled line.
            env.update(extra[0] if extra else {})
            p = subprocess.run([sys.executable, str(path), "--csv", str(CSV)], cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8")
            status = "ok" if p.returncode == 0 else f"FAILED ({p.returncode})"
            print(f"{fig} ({label}) {script}: {status}")
            if p.returncode != 0:
                bad += 1
                print(p.stdout[-1500:], p.stderr[-3000:])
            # file names carry the figure and panel letter, so that the panels can be assembled without a key
            for f in out.iterdir():
                if f.suffix in (".png", ".svg", ".tiff") and not f.name.startswith(fig):
                    letter = label if label != "d_e" else ("d" if "Lam_vs_Alpha" in f.name else "e")
                    f.rename(out / f"{fig}{letter}_{f.name}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
