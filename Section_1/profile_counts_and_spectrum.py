#!/usr/bin/env python3
"""Profile counts and the energy spectrum of the filled geometries, for wide-layout 4.1.2 / 4.1.6 and Fig 4.2C / 4.5B.

Profile counts, per geometry of GEOM_DIR/<tag>_<rep>_<layer>.npz:
  n_recon   connected components of the solid of the source geometry (the cells before the fill; Simulation_*.npz in lbm_trial), counted
            as in s1_cell_counts.py (walls removed, a profile cut by the left or right edge counts once per piece)
  n_fill    discs added by the fill (ref.json, dense_fill.discs)
  n_total   connected components of the solid of the filled geometry (cells + discs; discs crossing the periodic x edge count twice)
Spectrum (as s1_spec_native.sh): MY+ ECS velocity field of <run_prefix>_1_stratum_oriens on its own lattice, |FFT(ux)|^2 + |FFT(uy)|^2 over
unit rings, k <= 1000 (the wavenumbers of the 2000 x 2000 lattice of the submitted panel); slopes over k > 1, 2-100 and 100-1000.

    python profile_counts_and_spectrum.py --tag dense20 --run-prefix frcD20 --out results/_derived/s1_fig1_d20
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
from scipy import ndimage

BASE = os.environ.get("FLOW_BASE", "results/flow")
LAYERS = {"stratum_oriens": "SO", "pyramidal_layer": "SP", "stratum_radiatum": "SR", "stratum_lacunosum": "SLM"}
K_MAX = 1000


def strip_walls(solid):
    full = solid.all(axis=0)
    lo = 0
    while lo < len(full) and full[lo]:
        lo += 1
    hi = len(full)
    while hi > lo and full[hi - 1]:
        hi -= 1
    return solid[:, lo:hi]


def n_components(solid):
    return int(ndimage.label(strip_walls(solid))[1])


def slope(k, E, lo, hi):
    m = (k >= lo) & (k <= hi) & (E > 0)
    lk, le = np.log10(k[m]), np.log10(E[m])
    p = np.polyfit(lk, le, 1)
    r2 = 1 - np.sum((le - np.polyval(p, lk)) ** 2) / np.sum((le - le.mean()) ** 2)
    return p[0], r2, int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="dense20")
    ap.add_argument("--run-prefix", default="frcD20")
    ap.add_argument("--geom-dir", default=os.path.join(BASE, "dense"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    pat = re.compile(re.escape(args.tag) + r"_(\d+)_(\w+)\.npz$")
    for path in sorted(glob.glob(os.path.join(args.geom_dir, args.tag + "_*.npz"))):
        m = pat.search(os.path.basename(path))
        if not m or m.group(2) not in LAYERS:
            continue
        rep, layer = int(m.group(1)), m.group(2)
        ref = json.load(open(path[:-4] + ".ref.json"))
        z = np.load(path)
        src = np.load(os.path.join(BASE, ref["source"]))
        row = {"sim_index": rep, "layer_short": LAYERS[layer], "geometry": os.path.basename(path)[:-4], "source": ref["source"],
               "n_recon": n_components(src["obst_bare"].astype(bool)),
               "n_recon_myelin": n_components(src["obst_myelin"].astype(bool)),
               "n_fill": int(sum(ref["dense_fill"]["discs"].values())),
               "n_total": n_components(z["obst_bare"].astype(bool)),
               "n_total_myelin": n_components(z["obst_myelin"].astype(bool)),
               "porosity_myelin": ref["porosity_myelin"], "porosity_bare": ref["porosity_bare"]}
        row.update({f"fill_d{2 * int(r)}nm": n for r, n in ref["dense_fill"]["discs"].items()})
        rows.append(row)
        print(f"{rep} {LAYERS[layer]:3s} cells {row['n_recon']} (MY+ mask {row['n_recon_myelin']}), fill {row['n_fill']}, "
              f"filled solid {row['n_total']} (MY+ {row['n_total_myelin']}); porosity MY+ {row['porosity_myelin']:.4f} MY- {row['porosity_bare']:.4f}",
              flush=True)
    rows.sort(key=lambda r: (r["layer_short"], r["sim_index"]))
    out_csv = os.path.join(args.out, "s1_cell_counts.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    fills = np.array([r["n_fill"] for r in rows])
    print(f"wrote {out_csv}: {len(rows)} geometries; fill mean {fills.mean():.0f} (range {fills.min()}-{fills.max()})", flush=True)
    for L in LAYERS.values():
        g = [r for r in rows if r["layer_short"] == L]
        print(f"  {L}: cells {np.mean([r['n_recon'] for r in g]):.0f}, fill {np.mean([r['n_fill'] for r in g]):.0f}", flush=True)

    meta = json.load(open(os.path.join(BASE, "runs", f"{args.run_prefix}_1_stratum_oriens.json")))
    zf = np.load(os.path.join(BASE, "runs", f"{args.run_prefix}_1_stratum_oriens_fields.npz"))
    g = np.load(os.path.join(args.geom_dir, f"{args.tag}_1_stratum_oriens.npz"))
    k_up, uref = int(meta["upsample"]), float(meta["u_ref"])
    ecs = g["ecs_map"].astype(bool)
    if k_up > 1:
        ecs = np.repeat(np.repeat(ecs, k_up, 0), k_up, 1)
    fluid = ~g["obst_myelin"].astype(bool)
    print(f"spectrum: ecs_map vs MY+ fluid agree on {100 * (ecs == fluid).mean():.4f} % of nodes", flush=True)
    ux = zf["ux_myelin"].astype(np.float64) / uref
    uy = zf["uy_myelin"].astype(np.float64) / uref
    lx, ly = ux.shape
    e2 = np.abs(np.fft.fft2(np.where(ecs, ux, 0.0))) ** 2
    e2 += np.abs(np.fft.fft2(np.where(ecs, uy, 0.0))) ** 2
    del ux, uy
    kx = np.fft.fftfreq(lx) * lx
    ky = np.fft.fftfreq(ly) * ly
    km = np.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
    kmax = min(lx, ly) // 2
    ring = np.ceil(km - 0.5).astype(int)
    ring[km <= 0.5] = 0
    ins = ring <= kmax
    s = np.bincount(ring[ins], weights=e2[ins], minlength=kmax + 1)
    c = np.bincount(ring[ins], minlength=kmax + 1)
    # The k^-3 reference is for energy integrated over a ring, not its
    # mean per Fourier mode. Preserve both explicitly for reproducibility.
    E = s
    per_mode = s / np.maximum(c, 1)
    k = np.arange(kmax + 1)
    np.savez(os.path.join(args.out, "spectrum_native_1_stratum_oriens.npz"), k=k, E=E,
             ring_sum=E, ring_mean=per_mode, ring_count=c, lattice=np.int64(lx),
             note=f"MY+ ECS field of {args.run_prefix}_1_stratum_oriens, u/u_ref")
    for lo, hi, name in ((2, K_MAX, "overall (k > 1, k <= 1000)"), (2, 100, "low (k 2-100)"), (100, K_MAX, "high (k 100-1000)"),
                         (2, kmax, f"whole lattice (k 2-{kmax})")):
        b, r2, n = slope(k.astype(float), E, lo, hi)
        print(f"ring-integrated spectrum slope {name}: {b:.2f} (R2 {r2:.3f}, n {n})", flush=True)


if __name__ == "__main__":
    main()
