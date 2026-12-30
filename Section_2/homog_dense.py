# -*- coding: utf-8 -*-
"""Homogenisation of the dense Section 1 geometries: walls removed, periodic edges, MY+ and MY-, with the solver of homog32.py
(algebraic multigrid, tolerance 1e-8).  Input from Section_1/pack_fine_processes.py (homog_<case>.npz, 0.005 um).

    python homog_dense.py inputs/homog_<case>.npz results/<case>.json
"""
import json
import sys
import time

import numpy as np

from homog32 import breakthrough_ms, homogenise, strip_full_lines


def main() -> None:
    t0 = time.time()
    z = np.load(sys.argv[1], allow_pickle=False)
    if str(z["packing_version"]) != "periodic-x-v2" or int(z["gap_nm"]) not in (20, 38):
        raise ValueError("Expected the seam-corrected dense masks")
    scale = float(z["scale_um"])
    out = {"source": str(z["mat"]), "repeat": int(z["repeat"]), "layer": str(z["layer"]), "scale_um": scale,
           "packing_version": str(z["packing_version"]), "gap_nm": int(z["gap_nm"]),
           "wall_thickness": int(z["wall_thickness"]), "input": sys.argv[1]}
    for key, cond in (("ecs", "MYplus"), ("bare", "MYminus")):
        pore = strip_full_lines(z[key].astype(bool))
        res = homogenise(pore)
        res.update(breakthrough_ms(res["Dstar_over_Dfree"], pore.shape[1] * scale))
        res["shape"] = list(pore.shape)
        out[cond] = {"walls_removed": res}
    out["seconds"] = time.time() - t0
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("done", sys.argv[1], f"{out['seconds']:.0f}s")


if __name__ == "__main__":
    main()
