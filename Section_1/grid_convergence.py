# Grid test of S1: the 5 um x 5 um sub-region of dense20_1_stratum_radiatum at the production lattice (5 nm, x1) and
# refined 2x and 4x (2.5, 1.25 nm; scale_um in the json is already the refined spacing).  Prints permeability in physical units
# (k_lu * dx^2, nm^2), the two ratios used in the paper, the
# differences from x4, the Richardson estimate (observed order p from x1, x2, x4) and the grid convergence index of ASME V&V 20 (Celik et al., 2008;
# three grids, refinement ratio 2, safety factor 1.25), in % of the value at 5 nm and at 1.25 nm.
import json, math, sys
base = sys.argv[1] if len(sys.argv) > 1 else "runs"
R = {}
for u in (1, 2, 4):
    d = json.load(open(f"{base}/frcD20sub_1_stratum_radiatum_x{u}.json"))
    dx = 1000 * d["scale_um"]
    R[u] = dict(steps=d["steps"], conv=d["converged"], h=d["wall_time_s"] / 3600, res=d["crit_myelin"]["resid"],
                k_bare=d["permeability_lu_bare"] * dx * dx, k_my=d["permeability_lu_myelin"] * dx * dx,
                darcy=d["darcy_ratio_bare_over_myelin"], vel=d["ratio_bare_over_myelin"], lx=d["lx"], dx=dx,
                u_my=d["norm_vel_myelin"], u_bare=d["norm_vel_bare"])
for u, r in R.items():
    print(f"x{u}: dx {r['dx']:.3f} nm ({R[u]['dx'] * u:.1f} nm x {u}), {r['lx']} nodes, {r['steps']} steps, converged {r['conv']}, {r['h']:.2f} h, resid MY+ {r['res']:.1e}")
print(f"{'':22s}{'x1':>12s}{'x2':>12s}{'x4':>12s}{'x1 vs x4':>10s}{'x2 vs x4':>10s}{'p':>7s}{'Richardson':>12s}{'x1 vs R':>9s}"
      f"{'x1->x2':>9s}{'x2->x4':>9s}{'GCI x1':>9s}{'GCI x4':>9s}")
for key, name in (("k_my", "k MY+ (nm^2)"), ("k_bare", "k MY- (nm^2)"), ("u_my", "speed MY+ (u_ref)"), ("u_bare", "speed MY- (u_ref)"),
                  ("darcy", "Darcy ratio MY-/MY+"), ("vel", "velocity ratio")):
    f1, f2, f4 = (R[u][key] for u in (1, 2, 4))
    a, b = f1 - f2, f2 - f4
    if a * b > 0 and abs(b) > 0:
        p = math.log(a / b) / math.log(2)
        fr = f4 - b / (2 ** p - 1)
        ps, rs, e1 = f"{p:7.2f}", f"{fr:12.6g}", f"{100 * (f1 / fr - 1):+8.2f}%"
        gc = f"{125 * abs(f1 - fr) / abs(f1):8.1f}%{125 * abs(f4 - fr) / abs(f4):8.1f}%" if p > 0 else "       --       --"
    else:
        ps, rs, e1, gc = "     --", "          --", "      --", "       --       --"
    print(f"{name:22s}{f1:12.6g}{f2:12.6g}{f4:12.6g}{100 * (f1 / f4 - 1):+9.2f}%{100 * (f2 / f4 - 1):+9.2f}%{ps}{rs}{e1}"
          f"{100 * (f2 / f1 - 1):+8.2f}%{100 * (f4 / f2 - 1):+8.2f}%{gc}")
