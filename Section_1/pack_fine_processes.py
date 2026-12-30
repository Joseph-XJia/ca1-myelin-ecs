# -*- coding: utf-8 -*-
"""Dense Section 1 geometries : the pore space of each of the 32 geometry pairs is filled with small discs that
stand for the thin processes missing from the original geometry (unmyelinated axons, spines, fine glial processes; diameters 300, 200,
150 and 100 nm, largest first), each keeping a minimum gap to every solid.  The ECS volume fraction then approaches in vivo values while
the pore space stays connected (disjoint solid islands cannot cut a 2-D pore space; uniform narrowing disconnected it near alpha 0.30).

The original cell profiles and myelin are kept.  The 0.01 um masks are first divided into 2 x 2 pixels (0.005 um, the LBM lattice of
Section 1), so that a 20 nm gap spans 4 lattice nodes.  Discs are placed in the MY+ pore space and the same discs are added to MY-, whose
pore space contains that of MY+, so the gaps hold in both.  Placement in batches: random centres where the distance to the nearest solid
is >= r + gap (periodic in x, the flow direction; the walls in y are solid), centres of one batch >= 2r + gap apart, repeated until no
centre is left for that radius.  The filling saturates, so the volume fraction is an outcome, not a target.  One fixed seed per geometry.

Outputs in OUT/gap<gap>/:
  <case>.npz, <case>.ref.json     LBM input (obst_bare, obst_myelin, ecs_map, lx, ly, wall, scale), as read by lbm_trt.load_case
  homog_<case>.npz                S2 input (ecs, bare pore masks), as read by homog32.py
  Section_1/Simulation_<r>_<layer>_New/ecs_volume_data.json
                                  S3-S6 input: same fields and normalisation as the published files ("independent_porosity_normalized_v2":
                                  porosities divided by the mean MY+ porosity of the layer's eight geometries)
  dense_summary.csv

    python pack_fine_processes.py --src <dir of the 0.01 um masks> --out <dir> --gap-nm 20 [--workers 6]
"""
import argparse
import csv
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy import ndimage

LAYERS = ["stratum_oriens", "pyramidal_layer", "stratum_radiatum", "stratum_lacunosum"]
RADII_NM = (150, 100, 75, 50)
UPSAMPLE = 2
BATCH_CANDIDATES = 40000


def source_name(r, layer):
    # repeat 1 SP: the 02-01 geometry that Sections 2-6 use (the LBM results.npz of 08-03 differs)
    return "Simulation_1_pyramidal_layer_g0201" if (r, layer) == (1, "pyramidal_layer") else f"Simulation_{r}_{layer}"


def disc_offsets(r):
    rr = int(math.ceil(r))
    yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    m = xx ** 2 + yy ** 2 <= r ** 2
    return xx[m], yy[m]


def edt_periodic_x(solid, pad):
    """Distance (px) from every pixel to the nearest solid pixel, periodic along axis 0 (x)."""
    p = np.pad(solid, ((pad, pad), (0, 0)), mode="wrap")
    return ndimage.distance_transform_edt(~p)[pad:-pad]


def fill_radius(solid, r, gap, rng, pad):
    lx, ly = solid.shape
    ox, oy = disc_offsets(r)
    sep = 2.0 * r + gap
    cell = max(1, int(sep / math.sqrt(2.0)))
    reach = int(math.ceil(sep / cell))
    offsets = range(-reach, reach + 1)
    if sep > lx or pad < math.ceil(r + gap):
        raise ValueError("Insufficient periodic domain or padding for the requested spacing")
    n_total = 0
    while True:
        cand = np.flatnonzero(edt_periodic_x(solid, pad) >= r + gap)
        if cand.size == 0:
            return n_total
        cand = rng.permutation(cand)[:BATCH_CANDIDATES]
        grid, acc = {}, []
        for c in cand:
            x, y = divmod(int(c), ly)
            gx, gy = x // cell, y // cell
            ok = True
            for dx in offsets:
                for dy in offsets:
                    q = grid.get((gx + dx, gy + dy))
                    if q is not None:
                        ddx = q[0] - x
                        if ddx * ddx + (q[1] - y) ** 2 < sep * sep:
                            ok = False
                            break
                if not ok:
                    break
            if ok:
                grid[(gx, gy)] = (x, y)
                # Insert translated centres, not wrapped grid indices: the
                # last bin can be narrower than a cell when lx % cell != 0.
                if x < sep:
                    grid[((x + lx) // cell, gy)] = (x + lx, y)
                if x + sep > lx:
                    grid[((x - lx) // cell, gy)] = (x - lx, y)
                acc.append((x, y))
        if not acc:
            return n_total
        for x, y in acc:
            ys = y + oy
            xs = (x + ox) % lx
            if ys.min() < 0 or ys.max() >= ly or solid[xs, ys].any():
                raise RuntimeError("Clipped or overlapping fine process")
            solid[xs, ys] = True
        n_total += len(acc)


def largest_cluster(pore):
    lab, n = ndimage.label(pore)
    return float(np.bincount(lab.ravel())[1:].max() / pore.sum()) if n else 0.0


def build_case(args):
    src_dir, out_dir, gap_nm, r, layer = args
    t0 = time.time()
    name = source_name(r, layer)
    z = np.load(os.path.join(src_dir, name + ".npz"))
    up = lambda a: np.repeat(np.repeat(a.astype(bool), UPSAMPLE, axis=0), UPSAMPLE, axis=1)
    ob, om = up(z["obst_bare"]), up(z["obst_myelin"])
    wall, scale = int(z["wall"]) * UPSAMPLE, float(z["scale"]) / UPSAMPLE
    lx, ly = om.shape
    if (ob.shape != om.shape or np.any(ob & ~om) or wall <= 0 or
            not (ob[:, :wall].all() and ob[:, -wall:].all())):
        raise ValueError(f"Non-nested masks or invalid walls: {name}")
    px_nm = scale * 1000.0
    gap = gap_nm / px_nm
    pad = int(math.ceil(max(RADII_NM) / px_nm + gap)) + 2
    layer_idx = LAYERS.index(layer)
    rng = np.random.default_rng(20261213 + 1000 * int(gap_nm) + 10 * r + layer_idx)
    a_p0, a_m0 = float(1 - om.mean()), float(1 - ob.mean())
    sp = om.copy()
    counts = {}
    for r_nm in RADII_NM:
        counts[r_nm] = fill_radius(sp, r_nm / px_nm, gap, rng, pad)
    discs = sp & ~om
    expected = sum(n * len(disc_offsets(radius / px_nm)[0]) for radius, n in counts.items())
    if discs.sum() != expected or np.any(discs & ob):
        raise RuntimeError(f"Paired masks do not contain the intended fine-process area: {name}")
    sm = ob | discs
    a_p, a_m = float(1 - sp.mean()), float(1 - sm.mean())
    interior = np.ones_like(sp)
    interior[:, :wall] = False
    interior[:, ly - wall:] = False
    big_p, big_m = largest_cluster(~sp & interior), largest_cluster(~sm & interior)
    case = f"dense{int(gap_nm)}_{r}_{layer}"
    np.savez_compressed(os.path.join(out_dir, case + ".npz"), obst_bare=sm, obst_myelin=sp, ecs_map=~sp, lx=np.int64(lx),
                        ly=np.int64(ly), wall=np.int64(wall), scale=np.float64(scale))
    ref = {"source": name + ".npz", "packing_version": "periodic-x-v2", "fine_area_px": int(expected),
           "dense_fill": {"gap_nm": gap_nm, "radii_nm": list(RADII_NM), "discs": {str(k): v for k, v in counts.items()},
           "upsample": UPSAMPLE, "seed": 20261213 + 1000 * int(gap_nm) + 10 * r + layer_idx},
           "porosity_myelin_before": a_p0, "porosity_bare_before": a_m0, "porosity_myelin": a_p, "porosity_bare": a_m}
    with open(os.path.join(out_dir, case + ".ref.json"), "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=1)
    np.savez_compressed(os.path.join(out_dir, "homog_" + case + ".npz"), ecs=~sp, bare=~sm, scale_um=np.float64(scale), mat=np.str_(name),
                        packing_version="periodic-x-v2", gap_nm=gap_nm,
                        repeat=np.int64(r), layer=np.str_(layer), wall_thickness=np.int64(wall))
    return dict(case=case, repeat=r, layer=layer, source=name, gap_nm=gap_nm, porosity_myelin_before=a_p0, porosity_bare_before=a_m0,
                porosity_myelin=a_p, porosity_bare=a_m, ratio_before=a_m0 / a_p0, ratio=a_m / a_p,
                **{f"discs_d{2 * k}": v for k, v in counts.items()}, largest_cluster_myelin=big_p, largest_cluster_bare=big_m,
                seconds=time.time() - t0)


def write_ecs_jsons(rows, out_dir, gap_nm):
    if len(rows) != 32 or {(x["repeat"], x["layer"]) for x in rows} != {
            (i, layer) for i in range(1, 9) for layer in LAYERS}:
        raise ValueError("ECS normalisation requires eight unique geometries per sublayer")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for layer in LAYERS:
        lr = [x for x in rows if x["layer"] == layer]
        ref = float(np.mean([x["porosity_myelin"] for x in lr]))
        for x in lr:
            folder = os.path.join(out_dir, "Section_1", f"Simulation_{x['repeat']}_{layer}_New")
            os.makedirs(folder, exist_ok=True)
            payload = {layer: {
                "myelin_layers_low": 2, "myelin_layers_high_pyramidal": 16, "myelin_layers_high_interneuron": 8,
                "porosity_bare": x["porosity_bare"], "porosity_myelin": x["porosity_myelin"], "ecs_fraction_bare": x["porosity_bare"],
                "ecs_volume_factor": x["porosity_bare"] / x["porosity_myelin"], "current_layer": layer, "timestamp": stamp,
                "regenerated_from": "pack_fine_processes.py", "packing_version": "periodic-x-v2",
                "section1_sim_index": x["repeat"], "mech1_endpoint": "MY_minus",
                "mech1_pair_repeat_index": x["repeat"] - 1, "mech1_pair_sim_indices": [x["repeat"]], "mech1_partner_sim_index": None,
                "mech1_v_MY_plus": x["porosity_myelin"] / ref, "mech1_v_MY_minus": x["porosity_bare"] / ref,
                "mech1_ref_myelin_porosity": ref, "mech1_assignment_rule": "independent_porosity_normalized_v2",
                "geometry": f"dense_gap{int(gap_nm)}nm", "source_geometry": x["source"]}}
            with open(os.path.join(folder, "ecs_volume_data.json"), "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gap-nm", type=float, required=True, choices=(20, 38))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="", help="comma list r:layer to build a subset (no JSONs written)")
    args = ap.parse_args()
    out_dir = os.path.join(args.out, f"gap{int(args.gap_nm)}")
    os.makedirs(out_dir, exist_ok=False)
    cases = [(r, l) for r in range(1, 9) for l in LAYERS]
    if args.only:
        cases = [(int(s.split(":")[0]), s.split(":")[1]) for s in args.only.split(",")]
    jobs = [(args.src, out_dir, args.gap_nm, r, l) for r, l in cases]
    with Pool(args.workers) as pool:
        rows = []
        for row in pool.imap_unordered(build_case, jobs):
            rows.append(row)
            print(f"{row['case']}: alpha MY+ {row['porosity_myelin_before']:.3f} -> {row['porosity_myelin']:.3f}, MY- "
                  f"{row['porosity_bare_before']:.3f} -> {row['porosity_bare']:.3f}, ratio {row['ratio_before']:.2f} -> {row['ratio']:.2f}, "
                  f"largest cluster {row['largest_cluster_myelin']:.4f}/{row['largest_cluster_bare']:.4f}, {row['seconds']:.0f} s", flush=True)
    rows.sort(key=lambda x: (x["repeat"], LAYERS.index(x["layer"])))
    with open(os.path.join(out_dir, "dense_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if not args.only:
        write_ecs_jsons(rows, out_dir, args.gap_nm)
        print("wrote", len(rows), "ecs_volume_data.json files under", os.path.join(out_dir, "Section_1"))


if __name__ == "__main__":
    main()
