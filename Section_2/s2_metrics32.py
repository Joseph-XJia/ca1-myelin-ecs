# -*- coding: utf-8 -*-
"""Structure metrics of the manuscript's S2 pipeline (geometry_metrics: width distribution, constrictivity, percolation, connectivity, specific
surface) for the 32 formal ECS masks, as saved and with the boundary walls removed.

    python s2_metrics32.py SECTION2_DIR MASK.npz OUT.json

Together with the homogenisation of homog32.py (alpha, lambda, D*/D_free, T10/T50/T90) this gives the columns of the S2 table (Fig 2, Supplementary
Fig 2) for the geometry without the LBM walls.  The metrics are geometric (they do not use a solver).
"""
import json
import os
import sys
import time

import numpy as np
from skimage.morphology import medial_axis

section2 = sys.argv[1]
mask_path = os.path.abspath(sys.argv[2])
out_path = os.path.abspath(sys.argv[3])
sys.path.insert(0, section2)
os.chdir(section2)
import s2.l1_device.geometry_metrics as gmmod  # noqa: E402

geometry_metrics = gmmod.geometry_metrics

z = np.load(mask_path, allow_pickle=False)
if str(z["packing_version"]) != "periodic-x-v2":
    raise ValueError("Not a seam-corrected mask")
dx_m = float(z["scale_um"]) * 1e-6
out = {"mask": os.path.basename(mask_path), "dx_m": dx_m, "repeat": int(z["repeat"]),
       "layer": str(z["layer"]), "packing_version": str(z["packing_version"]), "gap_nm": int(z["gap_nm"])}
t0 = time.time()


def clean(d):
    return {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) else (bool(v) if isinstance(v, (bool, np.bool_)) else None))
            for k, v in d.items()}


for cond, key in (("MYplus", "ecs"), ("MYminus", "bare")):
    pore = z[key]
    trimmed = pore[:, ~(~pore).all(axis=0)]
    trimmed = trimmed[~(~trimmed).all(axis=1), :]
    for case, m in (("as_saved", pore), ("walls_removed", trimmed)):
        g, w = geometry_metrics(m, dx_m, return_width=True)
        out[f"{cond}_{case}"] = clean(g)
        if case == "walls_removed":
            skeleton, distance = medial_axis(m, return_distance=True, rng=0)
            widths = distance[skeleton] * (2 * dx_m * 1e9)
            p10, p90 = np.percentile(widths, [10, 90])
            out[f"{cond}_medial"] = dict(alpha=float(m.mean()), p10_nm=float(p10), p90_nm=float(p90),
                                          cv=float(widths.std()/widths.mean()), constrictivity=float((p10/p90)**2))
            del skeleton, distance, widths
        wv = np.asarray(w, dtype=float)
        wv = wv[np.isfinite(wv) & (wv > 0)]
        if wv.size:
            q = np.percentile(wv * 1e9 if wv.max() < 1e-3 else wv, [10, 25, 50, 75, 90])
            out[f"{cond}_{case}"]["width_percentiles_nm_10_25_50_75_90"] = [float(x) for x in q]
        print(cond, case, {k: out[f"{cond}_{case}"].get(k) for k in ("width_cv", "constrictivity", "largest_cc_frac", "specific_surface_um_inv")}, flush=True)
out["seconds"] = time.time() - t0
json.dump(out, open(out_path, "w", encoding="utf-8"), indent=1)
print("done", f"{out['seconds']:.0f}s")
