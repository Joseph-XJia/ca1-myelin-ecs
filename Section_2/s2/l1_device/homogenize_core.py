# -*- coding: utf-8 -*-
# Layer: L1_device
# Role: Cell-problem homogenization.
from __future__ import annotations
from s2.l2_pipeline.homo_runtime import *  # noqa: F401,F403

def _solve_cell_problem(mask: np.ndarray, d: int, tol: float = 1e-6, maxiter: int = 3000):
    H, W = mask.shape
    N_total = H * W
    pore_lin = np.flatnonzero(mask.ravel())
    Np = pore_lin.size
    if Np == 0:
        return np.zeros((H, W)), 0.0
    idx = -np.ones(H * W, dtype=np.int64)
    idx[pore_lin] = np.arange(Np)
    idx = idx.reshape(H, W)

    east = np.roll(mask, -1, axis=1)
    south = np.roll(mask, -1, axis=0)
    ppx = mask & east
    ppy = mask & south
    idx_e = np.roll(idx, -1, axis=1)
    idx_s = np.roll(idx, -1, axis=0)

    ix = idx[ppx]; jx = idx_e[ppx]
    iy = idx[ppy]; jy = idx_s[ppy]

    I = np.concatenate([ix, jx, iy, jy])
    J = np.concatenate([jx, ix, jy, iy])
    A = sp.coo_matrix((-np.ones(I.size), (I, J)), shape=(Np, Np)).tocsr()
    deg = -np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg) + A).tocsr()

    if d == 0:  # x
        plus_pore = mask & np.roll(mask, -1, axis=1)
        minus_pore = mask & np.roll(mask, +1, axis=1)
    else:       # y
        plus_pore = mask & np.roll(mask, -1, axis=0)
        minus_pore = mask & np.roll(mask, +1, axis=0)
    b = (plus_pore.astype(np.float64) - minus_pore.astype(np.float64))[mask]
    b -= b.mean()

    eps = 1e-6 * (deg.mean() if deg.size else 1.0)
    L_reg = (L + eps * sp.eye(Np, format="csr")).tocsr()

    if _SOLVER == "direct":
        chi = spla.spsolve(L_reg, b)
    else:
        dinv = np.where(deg > 0, 1.0 / np.maximum(deg, 1e-12), 0.0)
        Mprec = spla.LinearOperator((Np, Np), matvec=lambda v: dinv * v)
        chi, info = spla.cg(L_reg, b, rtol=tol, atol=0.0, maxiter=maxiter, M=Mprec)
        if info != 0:
            chi, _ = spla.cg(L_reg, b, rtol=max(tol, 1e-5), atol=0.0, maxiter=maxiter * 2, M=Mprec)
    chi -= chi.mean()

    chi_grid = np.zeros((H, W), dtype=np.float64)
    chi_grid[mask] = chi

    diff_x = np.roll(chi_grid, -1, axis=1) - chi_grid
    diff_y = np.roll(chi_grid, -1, axis=0) - chi_grid
    cx = 1.0 if d == 0 else 0.0
    cy = 1.0 if d == 1 else 0.0
    s = ((diff_x[ppx] + cx) ** 2).sum() + ((diff_y[ppy] + cy) ** 2).sum()
    M_dd = float(s / N_total)
    return chi_grid, M_dd


def homogenize(mask: np.ndarray, D_free: float = 1.0, tol: float = 1e-6, maxiter: int = 3000):
    mask = np.asarray(mask, dtype=bool)
    alpha = float(mask.mean())
    _, Mxx = _solve_cell_problem(mask, 0, tol=tol, maxiter=maxiter)
    _, Myy = _solve_cell_problem(mask, 1, tol=tol, maxiter=maxiter)
    M = 0.5 * (Mxx + Myy)
    M = max(M, 1e-12)
    D_bulk = D_free * M
    D_star = D_free * M / max(alpha, 1e-12)
    lam = float(np.sqrt(max(alpha, 1e-12) / M))
    Dstar_x = D_free * Mxx / max(alpha, 1e-12)
    Dstar_y = D_free * Myy / max(alpha, 1e-12)
    D_aniso_ratio = float(Dstar_x / max(Dstar_y, 1e-30))
    return dict(alpha=alpha, M=M, Mxx=Mxx, Myy=Myy,
                D_bulk=D_bulk, D_star=D_star, lam=lam, D_free=D_free,
                Dstar_x=Dstar_x, Dstar_y=Dstar_y, D_aniso_ratio=D_aniso_ratio)


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
def analytic_btc(D_star: float, L: float, t: np.ndarray):
    t = np.asarray(t, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        arg = L / (2.0 * np.sqrt(np.maximum(D_star * t, 1e-300)))
        F = erfc(arg)
    F[t <= 0] = 0.0
    return F


def t50_from_Dstar(D_star: float, L: float) -> float:
    k = erfcinv(0.5)
    return float(L ** 2 / (4.0 * k ** 2 * D_star))


def tX_from_Dstar(D_star: float, L: float, frac: float) -> float:
    k = erfcinv(frac)
    if k <= 0 or D_star <= 0:
        return float("inf")
    return float(L ** 2 / (4.0 * k ** 2 * D_star))


def _save_fig_data(png_path: str, **arrays):
    npz_path = os.path.splitext(png_path)[0] + "_data.npz"
    clean = {}
    for k, v in arrays.items():
        if isinstance(v, (list, tuple)) and v and isinstance(v[0], str):
            clean[k] = np.array(v, dtype=object)
        else:
            try:
                clean[k] = np.asarray(v)
            except Exception:
                clean[k] = np.asarray(v, dtype=object)
    np.savez_compressed(npz_path, **clean)
    print(f"  绘图数据已保存: {npz_path}")
    return npz_path


