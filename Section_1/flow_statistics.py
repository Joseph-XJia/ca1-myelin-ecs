#!/usr/bin/env python3
"""Fig 1 (g-j) and Supp Fig 1 field statistics from the revised LBM runs (TRT, body force, 2x lattice; frc32x2_*).

Same formulas as the submitted pipeline (Section_1/s1/l1_device/lbm_core.py, extract_field_scalars_for_pairing.py):
  kinetic energy  KE = 1/2 rho |u|^2                       (rho = 1: the density spread over the fluid is < 2e-6)
  KE-gradient index |(ux dKE/dx, uy dKE/dy)| (legacy CSV key "flux"; NOT a transported energy flux)
  dissipation     nu |grad u|^2
  vorticity       duy/dx - dux/dy
  speed x width   |u| w, w = 2 x distance to the nearest solid node (the ECS width map of the submitted Pe/Re maps, here
                  from each condition's own geometry); Pe and Re are this quantity times a constant
each averaged over the fluid nodes of its own geometry (MY- = bare, MY+ = myelin), leaving out 0.5 um next to the top and bottom walls
(the straight channel between wall and cells; see field_stats; whole domain and 0.2 / 1.0 um in suffixed columns).  Values are normalised by the
reference speed u_ref of the force-driven runs (u/u_ref, KE/u_ref^2, flux/u_ref^3, dissipation/u_ref^2), gradients per
lattice spacing of the 2x lattice (0.005 um).

    python flow_statistics.py [--rep-cases 1:stratum_radiatum,1:stratum_oriens]

Writes OUT/flow_statistics.csv (one row per geometry) and OUT/rep_fields_<rep>_<layer>.npz (a representative
geometry's velocity fields block-averaged back to the 2000 x 2000 lattice of the submitted figure, normalised by u_ref,
with its masks and convergence monitors).

The filled geometries: --prefix frcD20 (or frcD38) --run-dirs runs,runs_a800,runs_a800b --geom-dir dense --out <dir>.  A geometry
run in more than one place (moved between machines; a800 kept 8_SLM as frcD20_8_stratum_lacunosum_dup) is taken from the first run
directory listed, and the speeds of the other copies are printed against it.
Each row is appended to OUT/flow_statistics.partial.csv when its geometry is done, and a rerun skips the geometries already there.
"""
import argparse
import csv
import json
import os
import re
import time

import numpy as np
from scipy import ndimage

BASE = os.environ.get("FLOW_BASE", "results/flow")
RUNS = os.path.join(BASE, "runs")
OUT = os.environ.get("FLOW_STATS_OUT", "results/flow_statistics")
LAYERS = {"stratum_oriens": "SO", "pyramidal_layer": "SP", "stratum_radiatum": "SR", "stratum_lacunosum": "SLM"}
BANDS_UM = {"": 0.5, "_full": 0.0, "_b0p2": 0.2, "_b1p0": 1.0}


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return float("nan")


def geom_name(meta):
    """Geometry file of a run, from its 'case' field (repeat 1 SP ran on Simulation_1_pyramidal_layer_g0201)."""
    name = meta["case"]
    if name.endswith("_force"):
        name = name[:-len("_force")]
    return re.sub(r"_x\d+$", "", name)


def load_geom(name, k, with_ecs=False, geom_dir=BASE):
    z = np.load(os.path.join(geom_dir, name + ".npz"))
    ob, om, ecs = z["obst_bare"].astype(bool), z["obst_myelin"].astype(bool), z["ecs_map"].astype(bool)
    if k > 1:
        up = lambda a: np.repeat(np.repeat(a, k, axis=0), k, axis=1)
        ob, om, ecs = up(ob), up(om), up(ecs)
    return (ob, om, ecs) if with_ecs else (ob, om)


def gradient_xy(a):
    """Periodic x on axis 0; nonperiodic y on axis 1."""
    return (np.roll(a, -1, axis=0) - np.roll(a, 1, axis=0)) / 2, np.gradient(a, axis=1)


def field_stats(ux, uy, obst, nu, uref, scale_nm, wall):
    """Statistics over the fluid nodes, for each near-wall exclusion in BANDS_UM (fields and gradients on the whole domain).

    The top and bottom walls leave a straight channel between the wall and the cells, which in MY+ carries 19-45 % of the flux in the
    outer 0.5 um on each side (5 % of the height); the main columns (no suffix) leave out 0.5 um next to each wall,
    the suffixed columns give the whole domain (_full) and 0.2 / 1.0 um for the sensitivity.  darcy*: mean x-velocity over the same rows,
    solids counted as zero (superficial velocity)."""
    ux, uy = ux.astype(np.float64), uy.astype(np.float64)
    fl = ~obst
    ly = ux.shape[1]
    out = {"solid_speed_max": float(np.sqrt(ux[obst] ** 2 + uy[obst] ** 2).max()) / uref if obst.any() else 0.0,
           "porosity": float(fl.mean())}
    speed = np.sqrt(ux ** 2 + uy ** 2)
    width_nm = ndimage.distance_transform_edt(fl) * 2.0 * scale_nm
    uw = speed * width_nm
    ke = 0.5 * (ux ** 2 + uy ** 2)
    gx, gy = gradient_xy(ke)
    flux = np.sqrt((ux * gx) ** 2 + (uy * gy) ** 2)
    del gx, gy
    dux_dx, dux_dy = gradient_xy(ux)
    duy_dx, duy_dy = gradient_xy(uy)
    g2 = dux_dx ** 2 + dux_dy ** 2 + duy_dx ** 2 + duy_dy ** 2
    vort = np.abs(duy_dx - dux_dy)
    div = np.abs(dux_dx + duy_dy)
    del dux_dx, dux_dy, duy_dx, duy_dy
    for suffix, band_um in BANDS_UM.items():
        rows = np.ones(ly, bool)
        b = int(round(band_um / (scale_nm / 1000.0)))
        if b > 0:
            rows[wall:wall + b] = False
            rows[ly - wall - b:ly - wall] = False
        m = fl & rows[None, :]
        out[f"vel{suffix}"] = float(speed[m].mean()) / uref
        out[f"ke{suffix}"] = float(ke[m].mean()) / uref ** 2
        out[f"flux{suffix}"] = float(flux[m].mean()) / uref ** 3
        out[f"diss{suffix}"] = float(nu * g2[m].mean()) / uref ** 2
        out[f"uw{suffix}"] = float(uw[m].mean()) / uref
        out[f"vort_abs{suffix}"] = float(vort[m].mean()) / uref
        out[f"darcy{suffix}"] = float(ux[:, rows].mean()) / uref
        if suffix == "":
            out["width_nm_mean"] = float(width_nm[m].mean())
            out["gradu_rms"] = float(np.sqrt(g2[m].mean())) / uref
            out["div_abs"] = float(div[m].mean()) / uref
            out["ux_abs"] = float(np.abs(ux[m]).mean()) / uref
            out["uy_abs"] = float(np.abs(uy[m]).mean()) / uref
    return out


def block_mean(a, k):
    n0, n1 = a.shape[0] // k, a.shape[1] // k
    return a[:n0 * k, :n1 * k].reshape(n0, k, n1, k).mean(axis=(1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep-cases", default="1:stratum_radiatum,1:stratum_oriens")
    ap.add_argument("--min-mem-gb", type=float, default=8.0)
    ap.add_argument("--prefix", default="frc32x2")
    ap.add_argument("--run-dirs", default="runs", help="comma-separated, relative to lbm_trial; the first copy of a geometry is used")
    ap.add_argument("--geom-dir", default=BASE)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    out_dir = args.out
    geom_dir = args.geom_dir if os.path.isabs(args.geom_dir) else os.path.join(BASE, args.geom_dir)
    rep_cases = {(int(c.split(":")[0]), c.split(":")[1]) for c in args.rep_cases.split(",")}
    os.makedirs(out_dir, exist_ok=True)
    pat = re.compile(re.escape(args.prefix) + r"_(\d+)_(\w+?)(_dup)?\.json$")
    copies = {}
    for d in args.run_dirs.split(","):
        dpath = os.path.join(BASE, d)
        if not os.path.isdir(dpath):
            continue
        for f in sorted(os.listdir(dpath)):
            m = pat.match(f)
            if m and m.group(2) in LAYERS and os.path.exists(os.path.join(dpath, f[:-5] + "_fields.npz")):
                copies.setdefault((int(m.group(1)), m.group(2)), []).append(os.path.join(dpath, f[:-5]))
    jobs = sorted(copies)
    print(f"{len(jobs)} runs ({sum(len(v) for v in copies.values())} files)", flush=True)
    for key in jobs:
        if len(copies[key]) > 1:
            ref = json.load(open(copies[key][0] + ".json"))
            for other in copies[key][1:]:
                o = json.load(open(other + ".json"))
                print(f"  {key}: also {other}: speed ratio to the copy used, MY- {o['norm_vel_bare'] / ref['norm_vel_bare']:.6f}, "
                      f"MY+ {o['norm_vel_myelin'] / ref['norm_vel_myelin']:.6f}; steps {o['steps']} vs {ref['steps']}", flush=True)
    partial = os.path.join(out_dir, "s1_fig1_metrics.partial.csv")
    done = set()
    if os.path.exists(partial):
        with open(partial) as f:
            done = {(int(r["sim_index"]), r["layer"]) for r in csv.DictReader(f)}
        print(f"resuming: {len(done)} geometries already in {partial}", flush=True)
    for rep, layer in jobs:
        if (rep, layer) in done:
            continue
        while mem_available_gb() < args.min_mem_gb:
            print(f"waiting for memory ({mem_available_gb():.1f} GB available)", flush=True)
            time.sleep(60)
        t0 = time.time()
        stem = copies[(rep, layer)][0]
        meta = json.load(open(stem + ".json"))
        k, nu, uref = int(meta["upsample"]), float(meta["nu_lb"]), float(meta["u_ref"])
        z = np.load(stem + "_fields.npz")
        gname = geom_name(meta)
        ob, om = load_geom(gname, k, geom_dir=geom_dir)
        row = {"sim_index": rep, "layer_short": LAYERS[layer], "layer": layer, "geometry": gname, "converged": meta["converged"],
               "steps": meta["steps"], "u_ref": uref, "nu_lb": nu, "scale_um": meta["scale_um"], "source": os.path.relpath(stem, BASE)}
        for cond, obst in (("bare", ob), ("myelin", om)):
            ux, uy = z[f"ux_{cond}"], z[f"uy_{cond}"]
            if ux.shape != obst.shape:
                raise SystemExit(f"{stem}: field {ux.shape} vs mask {obst.shape}")
            for key, v in field_stats(ux, uy, obst, nu, uref, float(meta["scale_um"]) * 1000.0, int(meta["wall"])).items():
                row[f"{key}_{cond}"] = v
        row["check_vel_bare_json"] = meta["norm_vel_bare"]
        row["check_vel_myelin_json"] = meta["norm_vel_myelin"]
        row["check_ok"] = all(abs(row[f"vel_full_{c}"] / row[f"check_vel_{c}_json"] - 1) < 1e-4 and row[f"solid_speed_max_{c}"] == 0
                              for c in ("bare", "myelin"))
        if not row["check_ok"]:
            print(f"WARNING {rep} {layer}: speeds do not match the run summary or the solid nodes move", flush=True)
        new_file = not os.path.exists(partial)
        with open(partial, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                w.writeheader()
            w.writerow(row)
        if (rep, layer) in rep_cases:
            ob1, om1, ecs1 = load_geom(gname, 1, with_ecs=True, geom_dir=geom_dir)
            monitors = {key: z[key] for key in z.files if key.startswith("monitor_")}
            np.savez_compressed(os.path.join(out_dir, f"rep_fields_{rep}_{layer}.npz"),
                                **{f"{c}_{cond}": block_mean(z[f"{c}_{cond}"].astype(np.float64), k).astype(np.float32) / uref
                                   for c in ("ux", "uy") for cond in ("bare", "myelin")},
                                obst_bare=ob1, obst_myelin=om1, ecs_map=ecs1, scale_um=np.float64(meta["scale_um"]) * k,
                                u_ref=np.float64(uref), check_interval=np.int64(meta["check_interval"]), **monitors)
        print(f"{rep} {layer}: whole-domain vel MY- {row['vel_full_bare']:.4g} MY+ {row['vel_full_myelin']:.4g} (json {row['check_vel_bare_json']:.4g} "
              f"{row['check_vel_myelin_json']:.4g}), interior MY- {row['vel_bare']:.4g} MY+ {row['vel_myelin']:.4g}, solid |u| max "
              f"{row['solid_speed_max_bare']:.2g}/{row['solid_speed_max_myelin']:.2g}, {time.time() - t0:.0f} s", flush=True)
        del z
    with open(partial) as f:
        reader = csv.DictReader(f)
        keys = reader.fieldnames
        rows = sorted(reader, key=lambda r: (int(r["sim_index"]), r["layer"]))
    with open(os.path.join(out_dir, "s1_fig1_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", os.path.join(out_dir, "s1_fig1_metrics.csv"), len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
