# -*- coding: utf-8 -*-
"""S2 table of the dense geometries, with the
columns of the submitted homogenization_results.csv, so that the submitted plotting scripts can be used unchanged.

Sources:
  D:/Revision_NIMG_work/homog_dense_results/dense<gap>_<r>_<layer>.json       homog_dense.py (closure problem, AMG, walls removed)
  D:/Revision_NIMG_work/geom_dense/results/geom_dense<gap>_<r>_<layer>.json   s2_metrics32.py (geometry_metrics, walls removed)
Column definitions as in build_rev_csv.py (x = array axis 1; "bare" = MY-, "myelin" = MY+).

    python figures/S2/build_dense_csv.py 20      (or 38)
"""
import csv
import json
import sys
from pathlib import Path

from build_rev_csv import D_FREE, LAYERS, SUBMITTED, cond_values

REV = Path(__file__).resolve().parents[3]
HOMOG = Path(r"D:\Revision_NIMG_work\homog_dense_results")
GEOM = Path(r"D:\Revision_NIMG_work\geom_dense\results")


def main() -> None:
    gap = int(sys.argv[1])
    out = REV / "figures_data" / "s2_homog_dense" / f"homogenization_results_dense{gap}_full.csv"
    header = next(csv.reader(open(SUBMITTED, encoding="utf-8-sig")))
    rows = []
    for r in range(1, 9):
        for layer in LAYERS:
            h = json.load(open(HOMOG / f"dense{gap}_{r}_{layer}.json", encoding="utf-8"))
            g = json.load(open(GEOM / f"geom_dense{gap}_{r}_{layer}.json", encoding="utf-8"))
            assert h["repeat"] == r and h["layer"] == layer, (h["repeat"], h["layer"])
            mp = cond_values(h["MYplus"]["walls_removed"], g["MYplus_walls_removed"])
            mm = cond_values(h["MYminus"]["walls_removed"], g["MYminus_walls_removed"])
            for c, gg in ((mp, g["MYplus_walls_removed"]), (mm, g["MYminus_walls_removed"])):
                assert abs(c["alpha"] - gg["alpha"]) < 1e-9, (r, layer, c["alpha"], gg["alpha"])
            hh, ww = h["MYplus"]["walls_removed"]["shape"]
            row = dict(file=f"dense{gap}_{r}_{layer}", sublayer=layer, repeat=r, H=hh, W=ww, dx_nm=h["scale_um"] * 1e3,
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
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
