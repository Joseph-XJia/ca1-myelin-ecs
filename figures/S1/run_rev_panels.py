# -*- coding: utf-8 -*-
"""Redraw the single panels of Fig 1 (f)-(j) with the revised LBM runs (TRT collision, body-force drive, 2x lattice; frc32x2_*), using the
submitted plotting scripts.

The scripts in this folder are copies of the first version's scripts in Section_1/Visualisation/*_comparison_all_layers.py and
Section_1/postprocess_visualisation.py.  Edits to the copies (idempotent), the plotting code itself is unchanged:
  * OUT_DIR can be set with the environment variable FIG_OUT_DIR (default: the script folder, as before)
  * `import _tiff_export_patch` after pyplot, so every PNG also gets the 900 dpi transparent TIFF used for the submission

Inputs (figures_data/s1_fig1, from server/flow_statistics.py):
  * flow_statistics.csv: one row per geometry (8 repeats x 4 sublayers), MY+ and MY- statistics with the submitted formulas, normalised by the
    reference speed u_ref of the force-driven runs, over the fluid nodes more than 0.5 um from the top and bottom walls.  For (g)-(j) it is written as the workbook the scripts read (sheet All_New), each quantity
    multiplied by a power of ten (DISPLAY) so that the axis labels are short; the axes stay "(a.u.)" as submitted.
  * rep_fields_1_stratum_radiatum.npz: velocity of the representative geometry (repeat 1, SR, as submitted) on the 2000 x 2000 lattice of the
    submitted figure.  (f) uses plot_streamlines of postprocess_visualisation.py; the speed map is drawn as its plot_velocity_magnitude but
    with the speed normalised by u_ref: the "equivalent um/s" scale belonged to the inlet-velocity drive of the submitted runs.  Both
    conditions are drawn (the submitted panel showed MY- only).
Further edits to the comparison scripts: a narrower legend (it reached the y axis) and a tight bounding box for the PNG and SVG.
Filled geometries: the display factors of (g)-(j) and the speed scale and colour bars of (f) follow the data (printed), since the
speeds are about two orders of magnitude lower than in the unfilled geometries: each factor brings the pooled MY- mean to 1-10, the speed
scale brings the MY- 99th percentile to 1-10, and each colour bar ends at the rounded-up 99th percentile of its own map.

    python figures/S1/run_rev_panels.py
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REV = HERE.parents[2]
DATA = REV / "figures_data" / "s1_fig1"
CSV = DATA / "s1_fig1_metrics.csv"
XLSX = DATA / "Section1_Revised_Results.xlsx"
REP = DATA / "rep_fields_1_stratum_radiatum.npz"
OUT = REV / "figures_rev" / "Fig1"
COLUMNS = {"vel": "mean_vel_{}_um_s", "ke": "mean_ke_{}_equiv", "flux": "mean_flux_{}_equiv", "diss": "mean_diss_{}_equiv"}
PANELS = [("g", "velocity_comparison_all_layers.py"), ("h", "kinetic_energy_comparison_all_layers.py"),
          ("i", "energy_flux_comparison_all_layers.py"), ("j", "energy_dissipation_comparison_all_layers.py")]
NICE = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


def nice_ceil(x: float) -> float:
    e = np.floor(np.log10(x))
    return next(m for m in NICE if m >= x / 10 ** e - 1e-9) * 10 ** e


def patch(path: Path) -> None:
    src = path.read_text(encoding="utf-8-sig")
    new = src
    if "FIG_OUT_DIR" not in new:
        new, n = re.subn(r"^OUT_DIR = _SCRIPT_DIR\s*$", 'OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", _SCRIPT_DIR))', new, count=1, flags=re.M)
        assert n == 1, f"OUT_DIR line not found in {path.name}"
    if not re.search(r"^import os\s*$", new, flags=re.M):
        new, n = re.subn(r"^import argparse\s*$", "import argparse\nimport os", new, count=1, flags=re.M)
        assert n == 1, f"import argparse not found in {path.name}"
    if "_tiff_export_patch" not in new:
        new, n = re.subn(r"^import matplotlib\.pyplot as plt\s*$", "import matplotlib.pyplot as plt\nimport _tiff_export_patch  # noqa: F401", new, count=1,
                         flags=re.M)
        assert n == 1, f"pyplot import not found in {path.name}"
    # the legend ran over to the y axis (it hangs from the right edge of the SLM panel and, with the default 2-em
    # handles, spanned all four panels); shorter handles and column spacing keep it clear of the axis
    if "handlelength=1.0" not in new:
        new, n = re.subn(r"^(\s*)handletextpad=0\.3,\s*$", lambda m: f"{m.group(1)}handletextpad=0.25,\n{m.group(1)}handlelength=1.0,", new, count=1,
                         flags=re.M)
        assert n == 1, f"legend handletextpad not found in {path.name}"
        new, n = re.subn(r"^(\s*)columnspacing=0\.8,\s*$", lambda m: f"{m.group(1)}columnspacing=0.6,", new, count=1, flags=re.M)
        assert n == 1, f"legend columnspacing not found in {path.name}"
    # the PNG and SVG were saved on the fixed 1.2 x 2.5 in canvas, which cuts the y tick labels and the y title (as in the submitted PNGs);
    # saved with a tight bounding box like the TIFF
    for kind in ("png_file, dpi=600", "svg_file"):
        new = new.replace(f'fig.savefig({kind}, facecolor="white", edgecolor="none")',
                          f'fig.savefig({kind}, facecolor="white", edgecolor="none", bbox_inches="tight", pad_inches=0.03)')
    if new != src:
        path.write_text(new, encoding="utf-8")


def write_workbook() -> None:
    df = pd.read_csv(CSV)
    if not df["check_ok"].all():
        raise SystemExit("s1_fig1_metrics.csv: some rows do not match their run summaries (check_ok)")
    out = df[["sim_index", "layer_short"]].copy()
    for key, col in COLUMNS.items():
        factor = 10.0 ** -np.floor(np.log10(df[f"{key}_bare"].mean()))
        print(f"(g-j) {key}: values multiplied by {factor:.0e} (pooled MY- mean {df[f'{key}_bare'].mean() * factor:.3g}, "
              f"MY+ {df[f'{key}_myelin'].mean() * factor:.3g})")
        for cond in ("myelin", "bare"):
            out[col.format(cond)] = df[f"{key}_{cond}"] * factor
    out.sort_values(["layer_short", "sim_index"]).to_excel(XLSX, sheet_name="All_New", index=False)


def plot_f() -> None:
    sys.path.insert(0, str(HERE))
    import _tiff_export_patch  # noqa: F401
    import postprocess_visualisation as pv

    z = np.load(REP)
    p99 = {}
    for cond in ("bare", "myelin"):
        s = np.sqrt(z[f"ux_{cond}"].astype(np.float64) ** 2 + z[f"uy_{cond}"].astype(np.float64) ** 2)
        p99[cond] = float(np.percentile(s[~z[f"obst_{cond}"].astype(bool)], 99))
    expo = int(np.floor(np.log10(p99["bare"])))
    speed_scale = 10.0 ** -expo
    speed_vmax = {cond: nice_ceil(v * speed_scale) for cond, v in p99.items()}
    speed_label = rf"Velocity ($\times10^{{{expo}}}\ u_{{\mathrm{{ref}}}}$)"

    def speed_map(ux, uy, obst, title, stem, vmax):
        speed = np.sqrt(ux ** 2 + uy ** 2) * speed_scale
        speed[obst] = np.nan
        print(f"(f) {title}: speed x10^{expo} u_ref over the fluid: mean {np.nanmean(speed):.4f}, 99th percentile "
              f"{np.nanpercentile(speed, 99):.4f}, max {np.nanmax(speed):.4f}; colour bar 0-{vmax:g}")
        fig, ax = pv.new_square_axes()
        im = ax.imshow(speed.T, extent=[0, lx, 0, ly], origin="lower", cmap=pv.VEL_CMAP, aspect="equal", vmin=0, vmax=vmax)
        ax.set_xlim([0, lx])
        ax.set_ylim([0, ly])
        tick_step = max(100, (lx + ly) // 10)
        ax.set_xticks(np.arange(0, lx + 1, tick_step))
        ax.set_yticks(np.arange(0, ly + 1, tick_step))
        ax.set_xlabel("$x$ (lattice)", fontweight="bold")
        ax.set_ylabel("$y$ (lattice)", fontweight="bold")
        pv.style_axes(ax)
        ax.set_title(title, fontweight="bold")
        pv.add_colorbar_same_height(fig, ax, im, speed_label)
        for ext in (".png", ".svg", ".pdf"):
            fig.savefig((OUT / stem).with_suffix(ext), dpi=pv.PNG_DPI, facecolor="white", edgecolor="none")
        pv.plt.close(fig)

    # MY+ as well.  MY+ is about 20 times slower; on the MY- colour bar (0-1) only 0.9 % of its fluid nodes exceed
    # 0.1, so its main map has its own colour bar at the same saturation (99th percentile 0.098 of 0.1, MY- 0.94 of 1); the shared-scale
    # map is saved as an alternative
    for cond, tag in (("bare", "MY-"), ("myelin", "MY+")):
        ux, uy, obst = z[f"ux_{cond}"].astype(np.float64), z[f"uy_{cond}"].astype(np.float64), z[f"obst_{cond}"].astype(bool)
        lx, ly = ux.shape
        pv.plot_streamlines(ux, uy, obst, f"Streamlines - {tag}", OUT / f"Fig1f_streamlines_{tag}", lx, ly)
        speed_map(ux, uy, obst, f"Velocity magnitude - {tag}", f"Fig1f_velocity_magnitude_{tag}", speed_vmax[cond])
        if cond == "myelin":
            speed_map(ux, uy, obst, f"Velocity magnitude - {tag}", f"Fig1f_velocity_magnitude_{tag}_sharedscale", speed_vmax["bare"])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        if old.suffix in (".png", ".svg", ".tiff", ".pdf"):
            old.unlink()
    write_workbook()
    bad = 0
    for label, script in PANELS:
        path = HERE / script
        patch(path)
        env = dict(os.environ, FIG_OUT_DIR=str(OUT), PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
        p = subprocess.run([sys.executable, str(path), "--excel", str(XLSX)], cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8")
        status = "ok" if p.returncode == 0 else f"FAILED ({p.returncode})"
        print(f"Fig1 ({label}) {script}: {status}")
        if p.returncode != 0:
            bad += 1
            print(p.stdout[-1500:], p.stderr[-3000:])
        else:
            print("\n".join(line for line in p.stdout.splitlines() if re.search(r"^\s*(SO|SP|SR|SLM)\b|Method|p-value|p\s*[:=]", line))[:3000])
        for f in OUT.iterdir():
            if f.suffix in (".png", ".svg", ".tiff") and not f.name.startswith("Fig1"):
                f.rename(OUT / f"Fig1{label}_{f.name}")
    plot_f()
    return bad


if __name__ == "__main__":
    sys.exit(main())
