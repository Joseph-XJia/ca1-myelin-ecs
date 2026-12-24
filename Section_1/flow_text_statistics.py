#!/usr/bin/env python3
"""Numbers for the Results text of Section 1 from the filled-geometry runs.  Server port of the local scripts
tmp_burst/s1s2_text_stats.py (S1 part), s1_phi_fit.py, s1_power_balance.py, s1_band_sens.py and s1_phys_scale_D.py, reading the table of
flow_statistics.py (--prefix frcD20 / frcD38).

    python flow_text_statistics.py METRICS_DIR S2_CSV [--D 5e-10]

METRICS_DIR: flow_statistics.csv and rep_fields_1_stratum_oriens.npz.  S2_CSV: homogenization_results_dense20_full.csv (alpha, D*/D_free of
the same geometries, for the tissue-scale Peclet number).  Paired t-test on the raw values (as in the submission), Wilcoxon signed-rank and
Shapiro-Wilk on the differences beside it; fold = mean(MY-) / mean(MY+).  Interior statistics leave out 0.5 um next to the top and bottom walls.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import ndimage, stats

LAYERS = ["SO", "SP", "SR", "SLM"]


def p_str(p):
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.4f}" if p < 0.01 else f"p = {p:.3f}"


def compare(df, plus, minus, label, fmt="{:.3g}"):
    a, b = df[plus].to_numpy(float), df[minus].to_numpy(float)
    t, p = stats.ttest_rel(b, a)
    w = stats.wilcoxon(b, a).pvalue
    sw = stats.shapiro(b - a).pvalue
    print(f"{label}: MY+ {fmt.format(a.mean())} ± {fmt.format(a.std(ddof=1))}; MY- {fmt.format(b.mean())} ± {fmt.format(b.std(ddof=1))}; "
          f"fold {b.mean() / a.mean():.3g} (per geometry {np.min(b / a):.3g}-{np.max(b / a):.3g}, geometric mean {np.exp(np.mean(np.log(b / a))):.3g}); "
          f"paired t({len(a) - 1}) = {t:.2f}, {p_str(p)}; Wilcoxon {p_str(w)}; Shapiro on differences p = {sw:.3f}; MY- > MY+ in {int((b > a).sum())}/{len(a)}")
    per = []
    for lay in LAYERS:
        m = (df["layer_short"] == lay).to_numpy()
        aa, bb = a[m], b[m]
        tt, pp = stats.ttest_rel(bb, aa)
        sw2 = stats.shapiro(bb - aa).pvalue
        pw = stats.wilcoxon(bb, aa).pvalue
        per.append(f"{lay} {bb.mean() / aa.mean():.3g}x (t {p_str(pp)}, Shapiro {sw2:.2f}, Wilcoxon {p_str(pw)})")
    print("    per sublayer: " + "; ".join(per))


def fit(x, y):
    lx, ly = np.log(x), np.log(y)
    b, a = np.polyfit(lx, ly, 1)
    r2 = 1 - np.sum((ly - (a + b * lx)) ** 2) / np.sum((ly - ly.mean()) ** 2)
    return np.exp(a), b, r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("metrics_dir")
    ap.add_argument("s2_csv")
    ap.add_argument("--D", type=float, default=5e-10)
    args = ap.parse_args()
    m = pd.read_csv(os.path.join(args.metrics_dir, "s1_fig1_metrics.csv"))
    print(f"== {args.metrics_dir}: {len(m)} geometries, per layer {m.layer_short.value_counts().to_dict()}")
    print(f"converged {int(m.converged.sum())}/{len(m)}; steps {int(m.steps.min())}-{int(m.steps.max())} (median {int(m.steps.median())}); "
          f"checks against the run summaries ok: {int(m.check_ok.sum())}/{len(m)}")
    for plus, minus, label, fmt in [("vel_myelin", "vel_bare", "mean pore speed / u_ref", "{:.4g}"),
                                    ("darcy_myelin", "darcy_bare", "Darcy (superficial) velocity / u_ref", "{:.4g}"),
                                    ("ke_myelin", "ke_bare", "kinetic energy / u_ref^2", "{:.3g}"),
                                    ("flux_myelin", "flux_bare", "energy flux / u_ref^3", "{:.3g}"),
                                    ("diss_myelin", "diss_bare", "dissipation / u_ref^2", "{:.3g}"),
                                    ("vort_abs_myelin", "vort_abs_bare", "|vorticity| / u_ref (per lattice spacing)", "{:.3g}"),
                                    ("uw_myelin", "uw_bare", "|u| w / u_ref (nm)", "{:.4g}"),
                                    ("porosity_myelin", "porosity_bare", "porosity (fluid fraction of the domain)", "{:.4f}"),
                                    ("vel_full_myelin", "vel_full_bare", "mean pore speed, whole domain / u_ref", "{:.4g}")]:
        compare(m, plus, minus, label, fmt)
    uw_m = m.uw_myelin.mean()
    compare(m.assign(pe_m=m.uw_myelin / uw_m, pe_b=m.uw_bare / uw_m), "pe_m", "pe_b", "relative Pe (|u| w over the pooled MY+ mean)", "{:.3g}")

    print("\n== near-wall bands (rows next to the top and bottom walls left out of the means)")
    for suf, name in (("", "0.5 um (main)"), ("_full", "none"), ("_b0p2", "0.2 um"), ("_b1p0", "1.0 um")):
        print(f"  {name:14s}: mean speed fold {m[f'vel{suf}_bare'].mean() / m[f'vel{suf}_myelin'].mean():.3g}, Darcy fold "
              f"{m[f'darcy{suf}_bare'].mean() / m[f'darcy{suf}_myelin'].mean():.3g}")
    ly = 4000
    for cond, name in (("myelin", "MY+"), ("bare", "MY-")):
        for suf, b in (("", 100), ("_b0p2", 40), ("_b1p0", 200)):
            share = 1 - m[f"darcy{suf}_{cond}"] * (ly - 2 * b) / (m[f"darcy_full_{cond}"] * ly)
            print(f"  share of the flow through the outer {b * 0.005:.1f} um on each side, {name}: mean {100 * share.mean():.1f} % "
                  f"(range {100 * share.min():.1f}-{100 * share.max():.1f} %; per layer " +
                  ", ".join(f"{L} {100 * share[m.layer_short == L].mean():.1f}" for L in LAYERS) + ")")

    print("\n== Stokes power balance: porosity-weighted dissipation ratio vs Darcy ratio")
    for suf, name in (("", "interior"), ("_full", "whole domain")):
        wb, wm = m[f"diss{suf}_bare"] * m.porosity_bare, m[f"diss{suf}_myelin"] * m.porosity_myelin
        dr = m[f"darcy{suf}_bare"] / m[f"darcy{suf}_myelin"]
        per = (wb / wm) / dr
        print(f"  {name}: weighted dissipation fold {wb.mean() / wm.mean():.3g}, Darcy fold {m[f'darcy{suf}_bare'].mean() / m[f'darcy{suf}_myelin'].mean():.3g}; "
              f"per geometry ratio/ratio median {np.median(per):.3f}, range {per.min():.3f}-{per.max():.3f}")

    print("\n== speed against ECS volume fraction (log-log least squares)")
    for col, name in (("vel", "interior speed"), ("vel_full", "whole-domain speed")):
        phi = np.r_[m.porosity_myelin, m.porosity_bare]
        v = np.r_[m[f"{col}_myelin"], m[f"{col}_bare"]]
        a0, b0, r0 = fit(phi, v)
        ap_, bp, rp = fit(m.porosity_myelin.values, m[f"{col}_myelin"].values)
        am, bm, rm = fit(m.porosity_bare.values, m[f"{col}_bare"].values)
        print(f"  {name}: pooled v = {a0:.3g} phi^{b0:.2f} (R2 {r0:.3f}, n {len(phi)}); MY+ phi^{bp:.2f} (R2 {rp:.3f}); MY- phi^{bm:.2f} (R2 {rm:.3f})")
        for ratio, rname in ((m.porosity_bare.mean() / m.porosity_myelin.mean(), "S1 porosity ratio of means"), (2.18, "S2 alpha ratio 2.18")):
            print(f"    {rname} {ratio:.3f}: predicted fold MY+ fit {ratio ** bp:.2f}, MY- fit {ratio ** bm:.2f}, pooled {ratio ** b0:.2f}; "
                  f"measured {m[f'{col}_bare'].mean() / m[f'{col}_myelin'].mean():.2f}")
    print(f"  porosity MY+ {m.porosity_myelin.min():.3f}-{m.porosity_myelin.max():.3f}, MY- {m.porosity_bare.min():.3f}-{m.porosity_bare.max():.3f}")

    print(f"\n== physical scale, D = {args.D:g} m2/s (pressure gradient scaled so that the pooled interior MY+ Darcy velocity equals the literature value)")
    dm = m.darcy_myelin.mean()
    rep = os.path.join(args.metrics_dir, "rep_fields_1_stratum_oriens.npz")
    z = np.load(rep) if os.path.exists(rep) else None
    for um_min, name in ((0.25, "best estimate (Hladky & Barrand 2019)"), (50.0, "upper bound (Ray et al. 2019)")):
        s = um_min * 1e-6 / 60.0 / dm
        pm, pb = [], []
        for L in LAYERS:
            g = m[m.layer_short == L]
            pm.append((s * g.uw_myelin * 1e-9 / args.D).mean())
            pb.append((s * g.uw_bare * 1e-9 / args.D).mean())
        print(f"  {um_min} um/min, {name}: layer-mean Pe MY+ {min(pm):.2e}-{max(pm):.2e}, MY- {min(pb):.2e}-{max(pb):.2e}; "
              f"mean pore speed MY+ {s * m.vel_myelin.mean() * 1e6:.3g} um/s, MY- {s * m.vel_bare.mean() * 1e6:.3g} um/s")
        if z is not None:
            ly_z = z["ux_bare"].shape[1]
            cut = int(round(0.5 / float(z["scale_um"]))) + 4
            rows = np.ones(ly_z, bool)
            rows[:cut] = False
            rows[ly_z - cut:] = False
            for cond in ("bare", "myelin"):
                ux, uy, ob = z[f"ux_{cond}"].astype(float), z[f"uy_{cond}"].astype(float), z[f"obst_{cond}"].astype(bool)
                w_nm = ndimage.distance_transform_edt(~ob) * 2 * float(z["scale_um"]) * 1000
                pe = s * np.sqrt(ux ** 2 + uy ** 2) * w_nm * 1e-9 / args.D
                v = pe[(~ob) & rows[None, :]]
                print(f"    SO repeat 1 interior, {'MY-' if cond == 'bare' else 'MY+'}: local Pe 99th percentile {np.percentile(v, 99):.2e}, max {v.max():.2e}")
    s2 = pd.read_csv(args.s2_csv)
    LS = {"stratum_oriens": "SO", "pyramidal_layer": "SP", "stratum_radiatum": "SR", "stratum_lacunosum": "SLM",
          "stratum_lacunosum_moleculare": "SLM", "lacunosum_moleculare": "SLM"}
    s2["layer_short"] = s2.sublayer.map(lambda x: LS.get(x, x))
    x = m.merge(s2, left_on=["layer_short", "sim_index"], right_on=["layer_short", "repeat"])
    print(f"  tissue scale: Pe_L = q L / (alpha D*), L = 100 um, alpha and D*/D_free of the same geometry (S2; matched {len(x)} of {len(m)})")
    for um_min in (0.25, 50.0):
        q_p = um_min * 1e-6 / 60
        cells, lp, lm = [], [], []
        for L in LAYERS:
            g = x[x.layer_short == L]
            q_m = q_p * g.darcy_bare / g.darcy_myelin
            pe_p = (q_p * 100e-6 / (g.alpha_myelin * g.DstarRatio_myelin * args.D)).median()
            pe_m = (q_m * 100e-6 / (g.alpha_bare * g.DstarRatio_bare * args.D)).median()
            cells.append(f"{L} MY+ {pe_p:.2g} MY- {pe_m:.2g}")
            lp.append(pe_p)
            lm.append(pe_m)
        print(f"    {um_min} um/min: " + " | ".join(cells) + f"  => MY+ {min(lp):.2g}-{max(lp):.2g}, MY- {min(lm):.2g}-{max(lm):.2g}")


if __name__ == "__main__":
    main()
