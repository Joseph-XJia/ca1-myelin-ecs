# -*- coding: utf-8 -*-
# Layer: L1_device
# Role: ECS geometry metrics.
from __future__ import annotations
from s2.l2_pipeline.homo_runtime import *  # noqa: F401,F403

from s2.l1_device.homogenize_core import homogenize, analytic_btc, t50_from_Dstar, tX_from_Dstar, _save_fig_data

def geometry_metrics(mask, dx_m, return_width=False):
    mask = np.asarray(mask, dtype=bool)
    out = dict(alpha=float(mask.mean()))
    width_arr = np.array([])
    if not _NDIMAGE or mask.sum() == 0:
        out.update(width_cv=0.0, width_p10_nm=0.0, width_p90_nm=0.0, constrictivity=0.0,
                   largest_cc_frac=0.0, n_components=0, specific_surface_um_inv=0.0,
                   percolates_x=False, percolating_frac=0.0)
        return (out, width_arr) if return_width else out

    edt = ndi.distance_transform_edt(mask)
    width_arr = 2.0 * edt[mask] * dx_m * 1e9  # nm
    w_mean = float(width_arr.mean())
    w_std = float(width_arr.std())
    out["width_cv"] = float(w_std / w_mean) if w_mean > 1e-12 else 0.0
    p10 = float(np.percentile(width_arr, 10))
    p90 = float(np.percentile(width_arr, 90))
    out["width_p10_nm"] = p10
    out["width_p90_nm"] = p90
    out["constrictivity"] = float((p10 / p90) ** 2) if p90 > 1e-12 else 0.0

    lab, n = ndi.label(mask)
    if n > 0:
        sizes = np.bincount(lab.ravel())[1:]
        out["largest_cc_frac"] = float(sizes.max() / sizes.sum())
        out["n_components"] = int(n)
        left_labels = set(np.unique(lab[:, 0]).tolist()) - {0}
        right_labels = set(np.unique(lab[:, -1]).tolist()) - {0}
        perc_labels = left_labels & right_labels
        out["percolates_x"] = bool(len(perc_labels) > 0)
        out["percolating_frac"] = float(sum(sizes[int(l) - 1] for l in perc_labels) / sizes.sum()) \
            if perc_labels else 0.0
    else:
        out["largest_cc_frac"] = 0.0; out["n_components"] = 0
        out["percolates_x"] = False; out["percolating_frac"] = 0.0

    obst = ~mask
    faces = (int(np.sum(mask[:, :-1] & obst[:, 1:])) + int(np.sum(mask[:, 1:] & obst[:, :-1])) +
             int(np.sum(mask[:-1, :] & obst[1:, :])) + int(np.sum(mask[1:, :] & obst[:-1, :])))
    ecs_px = int(mask.sum())
    out["specific_surface_um_inv"] = float(faces / (ecs_px * dx_m) / 1e6) if ecs_px else 0.0
    return (out, width_arr) if return_width else out


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
def _make_parallel_stripes(H=200, W=200, open_frac=0.5, axis="x"):
    mask = np.zeros((H, W), dtype=bool)
    if axis == "x":
        n_open = int(round(open_frac * H))
        mask[:n_open, :] = True
    else:
        n_open = int(round(open_frac * W))
        mask[:, :n_open] = True
    return mask


def _make_cylinders(H=300, W=300, obstacle_frac=0.1, radius=8, seed=0):
    rng = np.random.default_rng(seed)
    mask = np.ones((H, W), dtype=bool)
    yy, xx = np.mgrid[0:H, 0:W]
    target_obst = obstacle_frac * H * W
    placed = 0.0
    attempts = 0
    centers = []
    while placed / (H * W) < obstacle_frac and attempts < 20000:
        attempts += 1
        cy, cx = rng.integers(0, H), rng.integers(0, W)
        if any((cy - oy) ** 2 + (cx - ox) ** 2 < (2.2 * radius) ** 2 for oy, ox in centers):
            continue
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
        mask[disk] = False
        centers.append((cy, cx))
        placed = float((~mask).sum())
    return mask


def run_validation():
    print("=== Section_2 均质化 自验证基准 ===", flush=True)
    ok = True

    m0 = np.ones((128, 128), dtype=bool)
    r0 = homogenize(m0)
    print(f"[1] 无障碍      : α={r0['alpha']:.3f} M={r0['M']:.4f} λ={r0['lam']:.4f}  (期望 M=1, λ=1)")
    ok &= abs(r0["M"] - 1.0) < 1e-3 and abs(r0["lam"] - 1.0) < 1e-3

    for of in (0.5, 0.3):
        ms = _make_parallel_stripes(200, 200, open_frac=of, axis="x")
        rs = homogenize(ms)
        print(f"[2] 平行条纹 α≈{of:.2f}: α={rs['alpha']:.3f} Mxx(沿通道)={rs['Mxx']:.4f} "
              f"Myy(跨)={rs['Myy']:.4f}  (期望 Mxx≈α, Myy≈0)")
        ok &= abs(rs["Mxx"] - rs["alpha"]) < 0.02 and abs(rs["Myy"]) < 0.02

    for ofrac in (0.05, 0.10, 0.20):
        mc = _make_cylinders(300, 300, obstacle_frac=ofrac, radius=7, seed=1)
        rc = homogenize(mc)
        a = rc["alpha"]
        M_mg = a / (2.0 - a)
        lam_mg = np.sqrt(a / M_mg)
        print(f"[3] 圆柱 障碍≈{ofrac:.2f}: α={a:.3f} M={rc['M']:.4f}(MG={M_mg:.4f}) "
              f"λ={rc['lam']:.4f}(MG={lam_mg:.4f})")
        ok &= abs(rc["M"] - M_mg) < 0.05

    print(f"\n自验证 {'全部通过 ✓' if ok else '存在偏差 ✗（请检查）'}", flush=True)
    return ok


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #

