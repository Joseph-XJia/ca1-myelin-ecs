# -*- coding: utf-8 -*-
"""Revised S2 table with the columns of Section_2/Homogenization_Results/homogenization_results.csv, for the 32 formal geometries with the
LBM boundary walls removed (revision; the submitted table was computed on the masks with the walls).

Sources (figures_data/s2_homog32/, fetched from homog32/results/):
  <r>_<layer>.json       homog32.py: closure problem on the pore-pixel graph, AMG, 'walls_removed' case (alpha, M along axis 0/1, lambda, D*/D_free,
                         T10/T50/T90 of the analytic breakthrough with D_free = 0.5 um^2/ms over the width of the domain)
  geom_<r>_<layer>.json  s2_metrics32.py: the manuscript's geometry_metrics on the same masks, 'walls_removed' case
Column definitions follow s2/l2_pipeline/homogenization_batch.py and s2/l1_device/homogenize_core.py of the submitted pipeline:
  x is array axis 1 (Mxx = M_axis1), y is array axis 0; lamx = sqrt(alpha/Mxx); aniso = |Mxx - Myy| / (Mxx + Myy); D* = D_free M / alpha;
  D_aniso_ratio = D*_x / D*_y; "bare" = MY-, "myelin" = MY+.

    python figures/S2/build_rev_csv.py
"""
import csv
import json
from pathlib import Path

REV = Path(__file__).resolve().parents[3]
DATA = REV / "figures_data" / "s2_homog32"
OUT = DATA / "homogenization_results_rev.csv"
SUBMITTED = DATA / "homogenization_results_SUBMITTED.csv"
D_FREE = 5e-10
LAYERS = ("stratum_oriens", "pyramidal_layer", "stratum_radiatum", "stratum_lacunosum")


def cond_values(h: dict, g: dict) -> dict:
    a = h["alpha"]
    mxx, myy = h["M_axis1"], h["M_axis0"]
    m = 0.5 * (mxx + myy)
    return dict(
        alpha=a, lam=h["lambda"], lamx=(a / mxx) ** 0.5, lamy=(a / myy) ** 0.5, aniso=abs(mxx - myy) / (mxx + myy), M=m,
        Dstar=D_FREE * m / a, DstarRatio=m / a, Dstar_x=D_FREE * mxx / a, Dstar_y=D_FREE * myy / a, D_aniso_ratio=mxx / myy,
        width_cv=g["width_cv"], width_p10_nm=g["width_p10_nm"], width_p90_nm=g["width_p90_nm"], constrictivity=g["constrictivity"],
        percolates_x=g["percolates_x"], percolating_frac=g["percolating_frac"], largest_cc_frac=g["largest_cc_frac"],
        n_components=int(g["n_components"]), ssa_um_inv=g["specific_surface_um_inv"],
        T10_ms=h["T10_ms"], T50_ms=h["T50_ms"], T90_ms=h["T90_ms"],
    )


def main() -> None:
    header = next(csv.reader(open(SUBMITTED, encoding="utf-8-sig")))
    rows = []
    for r in range(1, 9):
        for layer in LAYERS:
            h = json.load(open(DATA / f"{r}_{layer}.json", encoding="utf-8"))
            g = json.load(open(DATA / f"geom_{r}_{layer}.json", encoding="utf-8"))
            assert h["repeat"] == r and h["layer"] == layer, (h["repeat"], h["layer"])
            mp = cond_values(h["MYplus"]["walls_removed"], g["MYplus_walls_removed"])
            mm = cond_values(h["MYminus"]["walls_removed"], g["MYminus_walls_removed"])
            assert abs(mp["alpha"] - g["MYplus_walls_removed"]["alpha"]) < 1e-9 and abs(mm["alpha"] - g["MYminus_walls_removed"]["alpha"]) < 1e-9
            hh, ww = h["MYplus"]["walls_removed"]["shape"]
            row = dict(file=Path(h["source"]).name, sublayer=layer, repeat=r, H=hh, W=ww, dx_nm=h["scale_um"] * 1e3,
                       L_um=ww * h["scale_um"], neuro="GLU", D_free=D_FREE)
            for k in ("alpha", "lam"):
                row[f"{k}_bare"], row[f"{k}_myelin"] = mm[k], mp[k]
            row.update(lamx_bare=mm["lamx"], lamy_bare=mm["lamy"], lamx_myelin=mp["lamx"], lamy_myelin=mp["lamy"])
            for k in ("aniso", "M", "Dstar", "DstarRatio"):
                row[f"{k}_bare"], row[f"{k}_myelin"] = mm[k], mp[k]
            row.update(Dstar_x_bare=mm["Dstar_x"], Dstar_y_bare=mm["Dstar_y"], Dstar_x_myelin=mp["Dstar_x"], Dstar_y_myelin=mp["Dstar_y"])
            for k in ("D_aniso_ratio", "width_cv"):
                row[f"{k}_bare"], row[f"{k}_myelin"] = mm[k], mp[k]
            row.update(width_p10_nm_bare=mm["width_p10_nm"], width_p90_nm_bare=mm["width_p90_nm"],
                       width_p10_nm_myelin=mp["width_p10_nm"], width_p90_nm_myelin=mp["width_p90_nm"])
            for k in ("constrictivity", "percolates_x", "percolating_frac", "largest_cc_frac", "n_components", "ssa_um_inv"):
                row[f"{k}_bare"], row[f"{k}_myelin"] = mm[k], mp[k]
            for t in ("T10", "T50", "T90"):
                row[f"{t}_bare_ms"], row[f"{t}_myelin_ms"] = mm[f"{t}_ms"], mp[f"{t}_ms"]
            row["T50_ratio_MYplus_over_MYminus"] = mp["T50_ms"] / mm["T50_ms"]
            assert set(row) == set(header), sorted(set(header) ^ set(row))
            rows.append(row)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")

    def mean_sd(vals):
        n = len(vals)
        mu = sum(vals) / n
        return mu, (sum((v - mu) ** 2 for v in vals) / (n - 1)) ** 0.5

    sub = list(csv.DictReader(open(SUBMITTED, encoding="utf-8-sig")))
    print(f"{'column':22s} {'submitted MY+':>16s} {'submitted MY-':>16s} {'revised MY+':>16s} {'revised MY-':>16s}")
    for col in ("alpha", "lam", "DstarRatio", "D_aniso_ratio", "aniso", "constrictivity", "M", "ssa_um_inv", "width_cv", "T50", "T90"):
        out = []
        for table in (sub, rows):
            for tag in ("myelin", "bare"):
                key = f"{col}_{tag}_ms" if col in ("T50", "T90") else f"{col}_{tag}"
                mu, sd = mean_sd([float(x[key]) for x in table])
                out.append(f"{mu:9.4g} ± {sd:<5.2g}")
        print(f"{col:22s} " + " ".join(f"{s:>16s}" for s in out))


if __name__ == "__main__":
    main()
