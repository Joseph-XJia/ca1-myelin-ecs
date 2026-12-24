# -*- coding: utf-8 -*-
"""Redraw the single panels of Supplementary Fig 1 with the revised LBM runs (TRT, body force, 2x lattice), using the submitted scripts.

Copies of the first version's scripts in Section_1/Visualisation/{build_convergence_history, build_pe_vorticity_descriptive,
field_scalar_paired_panels}.py.  Edits to the copies (idempotent), the plotting code itself is unchanged: input and output folders from
environment variables (S1_RESULTS_DIR, S1_FIELD_CSV, FIG_OUT_DIR), the paired panels to draw from S1_FIELD_METRICS, and
`import _tiff_export_patch` after pyplot (900 dpi transparent TIFF next to every PNG).

Inputs (figures_data/s1_fig1, from server/flow_statistics.py):
  * rep_fields_1_stratum_oriens.npz, the representative simulation of the submitted panels (repeat 1, SO): convergence monitors of the
    2x run (checked every 2000 steps; residual = normalised change of the velocity field between two checks, tolerance 1e-6 for both
    conditions) and the velocity fields block-averaged to the 2000 x 2000 lattice.  (a)-(c) are drawn by build_convergence_history.py
    from a results.npz written here: the monitors, and the energy spectrum of the MY+ ECS velocity field computed as in
    Section_1/s1/l1_device/lbm_core.py (2D FFT, radial average in unit bins, power-law fit over k > 1).
  * flow_statistics.csv: per-geometry means over the fluid nodes more than 0.5 um from the top and bottom walls (as Fig 1), written as the
    field_scalar_pairing_summary.csv the paired panels read.  The maps show the whole domain.
The force-driven runs fix the flow pattern, not a physical speed, so Pe is drawn as a relative value: |u| w, with w twice
the distance to the nearest solid node of the condition's own geometry (the submitted maps used the MY+ width for both), divided by its
mean over the 32 MY+ geometries; the Re panels are dropped (Re = 10^-3 Pe pixel by pixel in the submitted figure).
(d): Pe maps (log colour scale, 1st-99.5th percentile of both maps, as submitted); (e): mean Pe per sublayer;
(f): vorticity maps with _save_panel of build_pe_vorticity_descriptive.py (pooled symmetric colour range, 98th percentile, as submitted);
(g): mean |vorticity| per sublayer in lattice units of the 2x lattice.
Filled geometries: the spectrum is no longer close to one power law (k > 1: slope -2.65, R^2 0.85; nearly flat up to k = 100,
about -4 above), so (c) is drawn here rather than by build_convergence_history.py: E(k) with a fit over each of SEGMENTS and a k^-3
reference line through the spectrum at the break.

    python figures/S1/run_rev_supp1_panels.py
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
SO = DATA / "rep_fields_1_stratum_oriens.npz"
# spectrum of the 2x field before block-averaging (the 2 x 2 mean halves the energy at k = 1000), over the wavenumbers of the 2000 x 2000
# lattice of the submitted panel
SPEC_NATIVE = DATA / "spectrum_native_1_stratum_oriens.npz"
K_MAX = 1000
SEGMENTS = ((2, 100), (100, K_MAX))
RESULTS = DATA / "_supp1_inputs"
FIELD_CSV = DATA / "field_scalar_pairing_summary_rev.csv"
OUT = REV / "figures_rev" / "SuppFig1"
TIFF = "import matplotlib.pyplot as plt\nimport _tiff_export_patch  # noqa: F401"
PATCHES = {
    "build_convergence_history.py": [
        (r"^S1_DIR = Path\(__file__\)\.resolve\(\)\.parent\.parent\s*$",
         'S1_DIR = Path(os.environ.get("S1_RESULTS_DIR", Path(__file__).resolve().parent.parent))'),
        (r"^OUT_DIR = Path\(__file__\)\.resolve\(\)\.parent\s*$", 'OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", Path(__file__).resolve().parent))'),
        (r"^from pathlib import Path\s*$", "import os\nfrom pathlib import Path"),
        (r"^import matplotlib\.pyplot as plt\s*$", TIFF),
    ],
    "build_pe_vorticity_descriptive.py": [
        (r"^OUT_DIR = Path\(__file__\)\.resolve\(\)\.parent\s*$", 'OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", Path(__file__).resolve().parent))'),
        (r"^import sys\s*$", "import os\nimport sys"),
    ],
    "field_scalar_paired_panels.py": [
        (r"^OUT_DIR = _SCRIPT_DIR\s*$", 'OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", _SCRIPT_DIR))'),
        (r'^CSV_PATH = S1_DIR / "field_scalar_pairing_summary\.csv"\s*$',
         'CSV_PATH = Path(os.environ.get("S1_FIELD_CSV", S1_DIR / "field_scalar_pairing_summary.csv"))'),
        (r"^    for metric_key, y_label, y_floor, out_stem, fig_width in METRICS:\s*$",
         '    keep = [k for k in os.environ.get("S1_FIELD_METRICS", "").split(",") if k]\n'
         "    for metric_key, y_label, y_floor, out_stem, fig_width in [m for m in METRICS if not keep or m[0] in keep]:"),
        (r'"Mean P\\u00e9clet Number"', r'"Mean P\u00e9clet Number\n(a.u.)"'),
        (r"^import matplotlib\.pyplot as plt\s*$", TIFF),
    ],
}
# output stem -> panel letter.  Pe as relative values (a.u.), the Re panels dropped (Re = 10^-3 Pe pixel by pixel), so the
# submitted (h), (i) (vorticity) become (f), (g)
LETTERS = {"convergence_velocity_SO": "a", "convergence_residual_SO": "b", "energy_spectrum_SO": "c", "peclet_heatmap": "d",
           "field_peclet_comparison": "e", "vorticity_heatmap": "f", "field_vorticity_comparison": "g"}


def patch(path: Path) -> None:
    src = path.read_text(encoding="utf-8-sig")
    new = src
    for pattern, repl in PATCHES[path.name]:
        if repl in new:
            continue
        new, n = re.subn(pattern, lambda m: repl, new, count=1, flags=re.M)
        assert n == 1, f"{path.name}: pattern not found: {pattern}"
    if new != src:
        path.write_text(new, encoding="utf-8")


def energy_spectrum(ux, uy, ecs):
    """lbm_core.py: |FFT(ux)|^2 + |FFT(uy)|^2 of the ECS field (zero elsewhere), averaged over unit rings i-0.5 < |k| <= i+0.5."""
    lx, ly = ux.shape
    e2 = np.abs(np.fft.fft2(np.where(ecs, ux, 0.0))) ** 2 + np.abs(np.fft.fft2(np.where(ecs, uy, 0.0))) ** 2
    kx = np.fft.fftfreq(lx) * lx
    ky = np.fft.fftfreq(ly) * ly
    kmag = np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
    k_max = min(lx, ly) // 2
    ring = np.ceil(kmag - 0.5).astype(int)
    ring[kmag <= 0.5] = 0
    inside = ring <= k_max
    sums = np.bincount(ring[inside], weights=e2[inside], minlength=k_max + 1)
    counts = np.bincount(ring[inside], minlength=k_max + 1)
    return np.arange(k_max + 1), np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)


def fit_spectrum(k_bins, E):
    """lbm_core.py: drop k = 0 and empty rings, fit log E against log k over k > 1."""
    valid = (k_bins > 0) & (E > 0)
    k_spec, E_spec = k_bins[valid].astype(float), E[valid]
    log_k, log_E = np.log10(k_spec), np.log10(E_spec)
    valid_fit = np.isfinite(log_k) & np.isfinite(log_E) & (log_k > 0)
    p = np.polyfit(log_k[valid_fit], log_E[valid_fit], 1)
    fit = np.polyval(p, log_k[valid_fit])
    r2 = 1 - np.sum((log_E[valid_fit] - fit) ** 2) / np.sum((log_E[valid_fit] - log_E[valid_fit].mean()) ** 2)
    return k_spec, E_spec, p, valid_fit, p[0], r2


def spectrum() -> tuple:
    if SPEC_NATIVE.exists():
        s = np.load(SPEC_NATIVE)
        keep = s["k"] <= K_MAX
        return s["k"][keep], s["E"][keep], f"{int(s['lattice'])}^2 field, k <= {K_MAX}"
    z = np.load(SO)
    k_bins, E = energy_spectrum(z["ux_myelin"].astype(np.float64), z["uy_myelin"].astype(np.float64), z["ecs_map"].astype(bool))
    return k_bins, E, "field of rep_fields"


def write_inputs(z) -> None:
    k_bins, E, source = spectrum()
    k_spec, E_spec, p, valid_fit, slope, r2 = fit_spectrum(k_bins, E)
    print(f"(c) MY+ ECS energy spectrum, repeat 1 SO ({source}): overall alpha = {slope:.3f} (R^2 = {r2:.3f}, n = {int(valid_fit.sum())})")
    folder = RESULTS / "Simulation_1_stratum_oriens"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "results.npz", monitor_steps=z["monitor_steps"], monitor_vel_bare=z["monitor_vel_bare"],
             monitor_vel_myelin=z["monitor_vel_myelin"], monitor_residual_bare=z["monitor_res_bare"],
             monitor_residual_myelin=z["monitor_res_myelin"])
    df = pd.read_csv(CSV)
    out = pd.DataFrame({"layer": df["layer_short"], "repeat": df["sim_index"]})
    for cond in ("bare", "myelin"):
        out[f"vorticity_absmean_{cond}"] = df[f"vort_abs_{cond}"] * df["u_ref"]
        out[f"peclet_mean_{cond}"] = df[f"uw_{cond}"] / pe_reference()
    out.to_csv(FIELD_CSV, index=False)


def spectrum_panel() -> None:
    """(c) in the style of build_convergence_history.plot_energy_spectrum_trace, with one fit per segment."""
    import matplotlib.pyplot as plt
    import build_convergence_history as bch

    k_bins, E, source = spectrum()
    k, E = np.asarray(k_bins, float), np.asarray(E, float)
    ok = (k > 0) & (E > 0)
    k, E = k[ok], E[ok]
    fig, ax = plt.subplots(figsize=bch.FIG_SIZE)
    ax.loglog(k, E, "-", color=bch.COL_MYPLUS, linewidth=1.1, label="E(k)")
    for (lo, hi), color in zip(SEGMENTS, ("#1F4E9C", bch.COL_MYMINUS)):
        m = (k >= lo) & (k <= hi)
        lk, le = np.log10(k[m]), np.log10(E[m])
        p = np.polyfit(lk, le, 1)
        r2 = 1 - np.sum((le - np.polyval(p, lk)) ** 2) / np.sum((le - le.mean()) ** 2)
        print(f"(c) {source}: fit over k {lo}-{hi}: slope {p[0]:.2f} (R^2 = {r2:.3f}, n = {int(m.sum())})")
        ax.loglog(k[m], 10 ** np.polyval(p, lk), "-", color=color, linewidth=1.0, label=f"k {lo}\u2013{hi}: \u03b1={p[0]:.2f}".replace("=-", "=\u2212"))
    k0, k1 = SEGMENTS[1]
    e0 = 3.0 * E[np.argmin(np.abs(k - k0))]
    kr = np.array([k0, k1], float)
    ax.loglog(kr, e0 * (kr / k0) ** -3.0, "--", color="#808080", linewidth=0.9, label=r"$k^{-3}$")
    ax.set_xlabel("Wavenumber $k$", fontsize=7, fontweight="bold", fontfamily="Arial")
    ax.set_ylabel("Energy spectrum\n$E(k)$ (a.u.)", fontsize=7, fontweight="bold", fontfamily="Arial")
    ax.set_title("SO: ECS energy spectrum\n(MY+)", fontsize=7, fontweight="bold", fontfamily="Arial")
    leg = ax.legend(fontsize=5.5, frameon=False, loc="lower left", handlelength=1.4)
    for t in leg.get_texts():
        t.set_fontfamily("Arial")
        t.set_fontweight("bold")
    bch._style(ax)
    for ext, kw in ((".png", {"dpi": 600}), (".svg", {})):
        fig.savefig(OUT / f"energy_spectrum_SO{ext}", bbox_inches="tight", pad_inches=0.03, facecolor="white", **kw)
    plt.close(fig)


def set_lattice(bpv, shape) -> None:
    """build_pe_vorticity_descriptive draws on a fixed 2000 x 2000 extent with ticks every 500 (the submitted lattice); the maps of the
    filled geometries have 4000 x 4000 nodes, so the extent follows the field and the ticks are a quarter of it."""
    bpv.LX, bpv.LY = int(shape[0]), int(shape[1])
    if getattr(bpv, "_rev_style_wrapped", False):
        return
    orig = bpv._style

    def _style(ax):
        orig(ax)
        ax.set_xticks(np.arange(0, bpv.LX + 1, bpv.LX // 4))
        ax.set_yticks(np.arange(0, bpv.LY + 1, bpv.LY // 4))
        for lb in ax.get_xticklabels() + ax.get_yticklabels():
            lb.set_fontfamily("Arial")
            lb.set_fontweight("bold")

    bpv._style = _style
    bpv._rev_style_wrapped = True


def pair_panel(left, right, cmap, norm, title, cbar_label, stem) -> None:
    """(assembled figure, S1_PAIR_W set): MY− and MY+ maps in one panel with a shared y axis and one colour bar; inches."""
    import matplotlib.pyplot as plt

    W = float(os.environ["S1_PAIR_W"])
    ml, gap, cgap, cw, mr, mt, mb = 0.44, 0.20, 0.07, 0.08, 0.44, 0.19, 0.36
    side = (W - ml - gap - cgap - cw - mr) / 2
    H = side + mt + mb
    n = left.shape[0]
    fig = plt.figure(figsize=(W, H))
    kw = dict(fontsize=7, fontweight="bold", fontfamily="Arial")
    for k, (arr, cond) in enumerate(((left, "MY\u2212"), (right, "MY+"))):
        ax = fig.add_axes([(ml + k * (side + gap)) / W, mb / H, side / W, side / H])
        im = ax.imshow(arr.T, extent=[0, n, 0, n], origin="lower", cmap=cmap, norm=norm, aspect="equal", interpolation="antialiased")
        ax.set_xticks(np.arange(0, n + 1, n // 2)); ax.set_yticks(np.arange(0, n + 1, n // 4))
        ax.tick_params(labelsize=7, width=0.8, length=3)
        ax.set_xlabel(r"$\mathit{x}$ (lattice)", labelpad=1.5, **kw)
        if k == 0: ax.set_ylabel(r"$\mathit{y}$ (lattice)", labelpad=1.5, **kw)
        else: ax.set_yticklabels([])
        ax.set_title(f"{title}, {cond}", pad=3, **kw)
        for lb in ax.get_xticklabels() + ax.get_yticklabels(): lb.set_fontfamily("Arial"); lb.set_fontweight("bold")
        for sp in ax.spines.values(): sp.set_linewidth(0.8)
    cax = fig.add_axes([(W - mr - cw) / W, mb / H, cw / W, side / H])
    cb = fig.colorbar(im, cax=cax); cb.set_label(cbar_label, labelpad=2, **kw); cax.tick_params(labelsize=7)
    for lb in cax.get_yticklabels(): lb.set_fontfamily("Arial"); lb.set_fontweight("bold")
    for ext in (".png", ".svg"):
        fig.savefig(OUT / f"{stem}{ext}", dpi=900, facecolor="white")
    plt.close(fig)


def pe_reference() -> float:
    """Relative Pe: |u| w divided by its mean over the 32 MY+ geometries (Pe = |u| w / D for any velocity scale, so MY+ averages 1)."""
    return float(pd.read_csv(CSV)["uw_myelin"].mean())


def peclet_maps(z) -> None:
    import matplotlib.pyplot as plt
    from scipy import ndimage
    import build_pe_vorticity_descriptive as bpv

    ref = pe_reference()
    set_lattice(bpv, z["ux_bare"].shape)
    maps = {}
    for cond in ("bare", "myelin"):
        ux, uy, obst = z[f"ux_{cond}"].astype(np.float64), z[f"uy_{cond}"].astype(np.float64), z[f"obst_{cond}"].astype(bool)
        width_nm = ndimage.distance_transform_edt(~obst) * 2.0 * float(z["scale_um"]) * 1000.0
        pe = np.sqrt(ux ** 2 + uy ** 2) * width_nm / ref
        pe[obst] = np.nan
        maps[cond] = pe
    valid = np.concatenate([m[~np.isnan(m) & (m > 0)] for m in maps.values()])
    vmin, vmax = float(np.percentile(valid, 1)), float(np.percentile(valid, 99.5))
    cmap = plt.cm.plasma.copy()
    cmap.set_bad("#3a3a3a")
    pe_label = r"$\mathit{Pe}$ (a.u., log scale)"
    single = bpv._save_panel if not os.environ.get("S1_PAIR_W") else (lambda *a, **k: None)   # each single map takes about 1.5 min
    single(maps["bare"], cmap, {"vmin": vmin, "vmax": vmax}, "P\u00e9clet Number \u2013 MY\u2212 (demyelinated)", pe_label,
                    "peclet_heatmap_MYminus", use_lognorm=True)
    single(maps["myelin"], cmap, {"vmin": vmin, "vmax": vmax}, "P\u00e9clet Number \u2013 MY+ (myelinated)", pe_label,
                    "peclet_heatmap_MYplus", use_lognorm=True)
    if os.environ.get("S1_PAIR_W"):
        from matplotlib.colors import LogNorm
        pair_panel(maps["bare"], maps["myelin"], cmap, LogNorm(vmin=vmin, vmax=vmax), "P\u00e9clet number", pe_label, "peclet_heatmap_pair")
    print(f"(d) relative Pe colour range {vmin:.3g}-{vmax:.3g} (1st-99.5th percentile of both maps); map means MY- "
          f"{np.nanmean(maps['bare']):.3g}, MY+ {np.nanmean(maps['myelin']):.3g}")


def vorticity_maps(z) -> None:
    import matplotlib.pyplot as plt
    import build_pe_vorticity_descriptive as bpv

    def vort(ux, uy, obst):
        duy_dx, _ = np.gradient(uy.astype(np.float64))
        _, dux_dy = np.gradient(ux.astype(np.float64))
        v = duy_dx - dux_dy
        v[obst] = np.nan
        return v

    set_lattice(bpv, z["ux_bare"].shape)
    vb = vort(z["ux_bare"], z["uy_bare"], z["obst_bare"].astype(bool))
    vm = vort(z["ux_myelin"], z["uy_myelin"], z["obst_myelin"].astype(bool))
    absmax = float(np.percentile(np.abs(np.concatenate([vb[~np.isnan(vb)], vm[~np.isnan(vm)]])), 98))
    # (a.u.): a power of ten that brings the colour bar to O(1), so that its offset label does not sit on the title
    scale = 10.0 ** -np.floor(np.log10(absmax))
    vb, vm, absmax = vb * scale, vm * scale, absmax * scale
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad("#808080")
    single = bpv._save_panel if not os.environ.get("S1_PAIR_W") else (lambda *a, **k: None)
    single(vb, cmap, {"vmin": -absmax, "vmax": absmax}, "Vorticity \u2013 MY\u2212 (demyelinated)", "Vorticity (a.u.)",
                    "vorticity_heatmap_MYminus", use_lognorm=False)
    single(vm, cmap, {"vmin": -absmax, "vmax": absmax}, "Vorticity \u2013 MY+ (myelinated)", "Vorticity (a.u.)",
                    "vorticity_heatmap_MYplus", use_lognorm=False)
    if os.environ.get("S1_PAIR_W"):
        from matplotlib.colors import Normalize
        pair_panel(vb, vm, cmap, Normalize(-absmax, absmax), "Vorticity", "Vorticity (a.u.)", "vorticity_heatmap_pair")
    print(f"(h) vorticity colour range +-{absmax:.3g} (x {1 / scale:.0e} u_ref per lattice spacing)")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        if old.suffix in (".png", ".svg", ".tiff", ".pdf"):
            old.unlink()
    for name in PATCHES:
        patch(HERE / name)
    z = np.load(SO)
    write_inputs(z)
    env = dict(os.environ, FIG_OUT_DIR=str(OUT), S1_RESULTS_DIR=str(RESULTS), S1_FIELD_CSV=str(FIELD_CSV),
               S1_FIELD_METRICS="vorticity_absmean,peclet_mean", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    bad = 0
    for script in ("build_convergence_history.py", "field_scalar_paired_panels.py"):
        p = subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, env=env, capture_output=True, text=True, encoding="utf-8")
        print(f"SuppFig1 {script}: {'ok' if p.returncode == 0 else f'FAILED ({p.returncode})'}")
        print("\n".join(line for line in p.stdout.splitlines() if not line.startswith(("Saved", "[_tiff"))))
        if p.returncode != 0:
            bad += 1
            print(p.stderr[-3000:])
    os.environ["FIG_OUT_DIR"] = str(OUT)
    sys.path.insert(0, str(HERE))
    import _tiff_export_patch  # noqa: F401
    peclet_maps(z)
    vorticity_maps(z)
    spectrum_panel()
    for f in OUT.iterdir():
        if f.suffix in (".png", ".svg", ".tiff") and not f.name.startswith("SuppFig1"):
            letter = next((v for k, v in LETTERS.items() if f.stem.startswith(k)), None)
            if letter is None:
                print("no panel letter for", f.name)
                continue
            f.rename(OUT / f"SuppFig1{letter}_{f.name}")
    return bad


if __name__ == "__main__":
    sys.exit(main())
