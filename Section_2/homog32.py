# -*- coding: utf-8 -*-
"""Homogenisation of the 32 formal ECS masks without the boundary walls, and with the pore space narrowed.

    python homog32.py MASK.npz OUT.json            one condition (repeat, layer): MY+ and MY- masks from extract_masks32.py
    python homog32.py --selftest

Same closure problem as the manuscript (Section 2.3.2; periodic cell problem on the pore-pixel graph, solved with algebraic multigrid; the
independent solver of homog_diag.py, self-tested and in agreement with the manuscript's lambda_y).  Cases for each of the two conditions:
  as_saved       the masks as the LBM saved them (two solid columns of 2 px at each side: the walls of the LBM), periodic edges
  walls_removed  fully solid rows/columns removed (the walls), periodic edges
  narrowN        walls_removed, then the pore space narrowed by N px (N = 1, 2, 3, 4, 6, 8) = the solid grown by N px (Euclidean distance > N px;
                 1 px = 10 nm), to bring the pore fraction towards in vivo values
Output per case: alpha, lambda_x, lambda_y, lambda (mean of the two M), D*/Dfree, Dx/Dy, prismatic-3D estimates, largest pore cluster, T10/T50/T90 of the
analytic breakthrough (erfc, semi-infinite medium, distance L = width of the domain, D_free = 0.5 um^2/ms as in the manuscript).
"""
import json
import sys
import time

import numpy as np
import pyamg
import scipy.sparse as sp
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import connected_components
from scipy.special import erfcinv

D_FREE_UM2_MS = 0.5          # glutamate, as in the manuscript (5e-10 m2/s)


def homogenise(pore: np.ndarray, tol: float = 1e-8) -> dict:
    pore = np.asarray(pore, dtype=bool)
    if pore.ndim != 2 or not pore.any() or not 0 < tol < 1:
        raise ValueError("A nonempty 2-D pore mask and a relative tolerance are required")
    n_total = pore.size
    alpha = float(pore.mean())
    idx = -np.ones(pore.shape, dtype=np.int64)
    n = int(pore.sum())
    idx[pore] = np.arange(n)
    edges = {}
    for ax in (0, 1):
        nb = np.roll(idx, -1, axis=ax)
        ok = (idx >= 0) & (nb >= 0)
        edges[ax] = (idx[ok], nb[ok])
    rows = np.concatenate([edges[0][0], edges[1][0]])
    cols = np.concatenate([edges[0][1], edges[1][1]])
    adj = sp.coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    adj = (adj + adj.T).tocsr()
    _, labels = connected_components(adj, directed=False)
    largest = float(np.bincount(labels).max() / n)
    lap = (sp.diags(np.asarray(adj.sum(axis=1)).ravel()) - adj).tocsr()
    # The production estimate is the flux on pore-pore edges, per total
    # lattice area. The graph Laplacian has a constant null mode.
    reg = 1e-9
    system = lap + reg * sp.identity(n, format="csr")
    ml = pyamg.smoothed_aggregation_solver(system, max_coarse=500)
    m, residual = {}, {}
    for ax in (0, 1):
        i, j = edges[ax]
        c = (np.bincount(i, minlength=n) - np.bincount(j, minlength=n)).astype(float)
        norm = np.linalg.norm(c)
        chi = ml.solve(c, tol=tol, accel="cg", maxiter=1000) if norm else np.zeros_like(c)
        residual[ax] = float(np.linalg.norm(system @ chi - c) / norm) if norm else 0.0
        if not np.isfinite(residual[ax]) or residual[ax] > tol:
            raise RuntimeError(f"Unconverged homogenisation axis {ax}: {residual[ax]:.4g} > {tol}")
        m[ax] = float((1.0 + chi[j] - chi[i]).sum() / n_total)
    m0, m1 = m[0], m[1]
    mean_m = 0.5 * (m0 + m1)
    return {
        "alpha": alpha, "largest_cluster_fraction": largest, "M_axis0": m0, "M_axis1": m1,
        "coordinate_order": "xy", "regularisation": reg, "relative_tolerance": tol,
        "relative_residual": [residual[0], residual[1]],
        "lambda_axis0": float(np.sqrt(alpha / m0)) if m0 > 0 else float("inf"),
        "lambda_axis1": float(np.sqrt(alpha / m1)) if m1 > 0 else float("inf"),
        "lambda": float(np.sqrt(alpha / mean_m)) if mean_m > 0 else float("inf"),
        "Dstar_over_Dfree": mean_m / alpha,
        "D_axis0_over_D_axis1": m0 / m1 if m1 > 0 else float("inf"),
        "lambda_3D_prismatic": float(np.sqrt(3 * alpha / (m0 + m1 + alpha))),
        "Dstar3D_over_Dfree": (m0 + m1 + alpha) / (3 * alpha),
    }


def breakthrough_ms(dstar_ratio: float, length_um: float) -> dict:
    d = dstar_ratio * D_FREE_UM2_MS
    out = {}
    for name, x in (("T10", 0.1), ("T50", 0.5), ("T90", 0.9)):
        out[name + "_ms"] = float(length_um ** 2 / (4.0 * d * erfcinv(x) ** 2)) if d > 0 else float("inf")
    return out


def strip_full_lines(pore: np.ndarray) -> np.ndarray:
    solid = ~pore
    return pore[np.ix_(~solid.all(axis=1), ~solid.all(axis=0))]


def run_condition(pore: np.ndarray, scale_um: float, cases=(1, 2, 3, 4, 6, 8)) -> dict:
    out = {}
    res = homogenise(pore); res.update(breakthrough_ms(res["Dstar_over_Dfree"], pore.shape[1] * scale_um)); out["as_saved"] = res
    stripped = strip_full_lines(pore)
    res = homogenise(stripped); res.update(breakthrough_ms(res["Dstar_over_Dfree"], stripped.shape[1] * scale_um)); out["walls_removed"] = res
    out["walls_removed"]["shape"] = list(stripped.shape)
    dist = distance_transform_edt(stripped)
    for k in cases:
        p = dist > k
        res = homogenise(p); res.update(breakthrough_ms(res["Dstar_over_Dfree"], p.shape[1] * scale_um)); out[f"narrow{k}"] = res
    return out


def selftest() -> None:
    full = np.ones((64, 64), bool)
    r = homogenise(full)
    assert abs(r["M_axis0"] - 1) < 1e-6 and abs(r["M_axis1"] - 1) < 1e-6, r
    stripes = np.ones((64, 64), bool)
    stripes[::2, :] = False
    r = homogenise(stripes)
    assert abs(r["M_axis1"] - 0.5) < 1e-6 and r["M_axis0"] < 1e-6, r
    print("selftest ok")


def main() -> None:
    if sys.argv[1] == "--selftest":
        selftest()
        return
    t0 = time.time()
    z = np.load(sys.argv[1], allow_pickle=True)
    scale = float(z["scale_um"])
    out = {"source": str(z["mat"]), "repeat": int(z["repeat"]), "layer": str(z["layer"]), "scale_um": scale,
           "wall_thickness": int(z["wall_thickness"])}
    out["MYplus"] = run_condition(z["ecs"], scale)
    out["MYminus"] = run_condition(z["bare"], scale)
    out["seconds"] = time.time() - t0
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("done", sys.argv[1], f"{out['seconds']:.0f}s")


if __name__ == "__main__":
    main()
