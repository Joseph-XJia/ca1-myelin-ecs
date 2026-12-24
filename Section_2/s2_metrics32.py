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

section2 = sys.argv[1]
mask_path = os.path.abspath(sys.argv[2])
out_path = os.path.abspath(sys.argv[3])
sys.path.insert(0, section2)
os.chdir(section2)
import s2.l1_device.geometry_metrics as gmmod  # noqa: E402

gmmod._NDIMAGE = True                  # the monolith's global (a star import does not carry names with a leading underscore)
geometry_metrics = gmmod.geometry_metrics

z = np.load(mask_path, allow_pickle=True)
dx_m = float(z["scale_um"]) * 1e-6
out = {"mask": os.path.basename(mask_path), "dx_m": dx_m}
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
        wv = np.asarray(w, dtype=float)
        wv = wv[np.isfinite(wv) & (wv > 0)]
        if wv.size:
            q = np.percentile(wv * 1e9 if wv.max() < 1e-3 else wv, [10, 25, 50, 75, 90])
            out[f"{cond}_{case}"]["width_percentiles_nm_10_25_50_75_90"] = [float(x) for x in q]
        print(cond, case, {k: out[f"{cond}_{case}"].get(k) for k in ("width_cv", "constrictivity", "largest_cc_frac", "specific_surface_um_inv")}, flush=True)
out["seconds"] = time.time() - t0
json.dump(out, open(out_path, "w", encoding="utf-8"), indent=1)
print("done", f"{out['seconds']:.0f}s")
