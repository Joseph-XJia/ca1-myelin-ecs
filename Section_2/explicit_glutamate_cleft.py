"""Explicit glutamate release-diffusion-clearance at a single synapse, MY+ versus MY- .

Use the full-precision pooled values from the current 32 matched geometries per spacing. Scenarios:
  packed_20nm               measured alpha and D*/D_free for the 20 nm input
  packed_20nm_invivo_lambda same alpha, MY+ D*/D_free = 1/1.6^2 (tortuosity measured in tissue), MY- scaled by the model ratio
  packed_38nm               measured alpha and D*/D_free for the 38 nm input
Outputs go to release_model_results/ next to this file.

Axisymmetric finite-volume model (r, z >= 0, mirror symmetry about the cleft mid-plane):
  - synaptic cleft: free solution (alpha = 1), D = d_cleft_ratio * D_free, radius R_c, height h;
  - pre- and postsynaptic elements: impermeable cylinders of radius R_c and height element_height on either side;
  - everything else: homogenised neuropil with ECS volume fraction alpha and effective diffusivity D* (from Section 2);
  - first-order transporter uptake in the neuropil only; absorbing outer boundary;
  - instantaneous release of q_molecules at the cleft centre.
Receptor readouts use two-state kinetics dr/dt = a C (1 - r) - b r (Destexhe, Mainen & Sejnowski 1994):
  AMPA a = 1.1 /mM/ms, b = 0.19 /ms; NMDA a = 0.072, b = 0.0066; GABA_A a = 5.0, b = 0.18.
The receptor time course is driven by the mean concentration over the postsynaptic density (r < psd_radius) or, for
extrasynaptic receptors, over the neuropil shell 0.4-0.6 um from the release site.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

OUT = Path(__file__).resolve().parent / "release_model_results"
MOLEC_PER_UM3_IN_MM = 1.0 / 6.02214076e5
trapz = getattr(np, "trapezoid", None) or np.trapz

RECEPTORS = {"AMPA": (1.1, 0.19), "NMDA": (0.072, 0.0066), "GABA_A": (5.0, 0.18)}

def pooled(gap):
    root = Path(os.environ.get("S2_RESULTS", Path(__file__).resolve().parents[1] / "results/homogenisation"))
    values = {"MY+": [], "MY-": []}
    for r in range(1, 9):
        for layer in ("stratum_oriens", "pyramidal_layer", "stratum_radiatum", "stratum_lacunosum"):
            path = root / f"dense{gap}_{r}_{layer}.json"
            doc = json.loads(path.read_text(encoding="utf-8"))
            if (doc["packing_version"], doc["gap_nm"], doc["repeat"], doc["layer"]) != ("periodic-x-v2", gap, r, layer):
                raise ValueError(f"Wrong geometry in {path}")
            for tag, key in (("MY+", "MYplus"), ("MY-", "MYminus")):
                m = doc[key]["walls_removed"]
                if not (m["coordinate_order"] == "xy" and max(m["relative_residual"]) <= 1e-8
                        and 0 < m["alpha"] < 1 and 0 < m["Dstar_over_Dfree"] <= 1):
                    raise ValueError(f"Invalid or unconverged diffusion input in {path}")
                values[tag].append((m["alpha"], m["Dstar_over_Dfree"]))
    return {tag: tuple(map(float, np.mean(v, axis=0))) for tag, v in values.items()}


def scenarios():
    data = pooled(20)
    ap, dp = data["MY+"]
    am, dm = data["MY-"]
    calibrated = {"MY+": (ap, 1 / 1.6**2), "MY-": (am, dm / dp / 1.6**2)}
    return (("packed_20nm", data), ("packed_20nm_invivo_lambda", calibrated), ("packed_38nm", pooled(38)))
# w(N) = m + (1 - m) (N / N_norm)^1.4 for 0 < N < N_norm (production code); MY- uses N = 2 wraps.
MAPPING_WEIGHT_FLOOR_EXC = 0.28 + 0.72 * (2 / 16) ** 1.4
MAPPING_WEIGHT_FLOOR_INH = 0.70 + 0.30 * (2 / 8) ** 1.4


@dataclass(frozen=True)
class Params:
    alpha: float
    dstar_ratio: float
    alpha_ref: float
    d_free: float = 0.5  # um^2/ms, 5e-10 m^2/s as in the manuscript
    d_cleft_ratio: float = 1.0
    cleft_radius: float = 0.15
    cleft_height: float = 0.020
    element_height: float = 0.30
    q_molecules: float = 3000.0
    k_uptake_ref: float = 1.0  # 1/ms at alpha_ref
    uptake_scales_with_alpha: bool = True  # fixed transporter number per tissue volume -> k proportional to 1/alpha
    r_max: float = 3.0
    z_max: float = 3.0
    psd_radius: float = 0.10
    release_ms: float = 0.0  # 0 = instantaneous; otherwise constant-rate release over this duration
    t_end: float = 50.0


def _graded(x0: float, x1: float, h0: float, growth: float, h_max: float) -> list[float]:
    edges, h = [x0], h0
    while edges[-1] < x1 - 1e-12:
        edges.append(min(edges[-1] + h, x1))
        h = min(h * growth, h_max)
    if x1 - edges[-2] < 0.3 * h0 and len(edges) > 2:
        edges.pop(-2)
    return edges


def build_grid(p: Params, refine: float = 1.0):
    hf = 0.01 / refine
    n_c = max(2, round(p.cleft_radius / hf))
    r_edges = list(np.linspace(0.0, p.cleft_radius, n_c + 1))
    r_edges += list(np.arange(p.cleft_radius + hf, 0.6 + 1e-12, hf))
    r_edges += _graded(r_edges[-1], p.r_max, hf, 1.12, 0.1 / refine)[1:]
    half_h = p.cleft_height / 2
    n_z = max(2, round(4 * refine))
    z_edges = list(np.linspace(0.0, half_h, n_z + 1))
    top = half_h + p.element_height
    z_edges += _graded(half_h, top, half_h / n_z, 1.15, 0.02 / refine)[1:]
    z_edges += _graded(top, p.z_max, 0.02 / refine, 1.12, 0.1 / refine)[1:]
    return np.array(r_edges), np.array(z_edges)


def simulate(p: Params, refine: float = 1.0, dt_scale: float = 1.0) -> dict:
    re_, ze = build_grid(p, refine)
    rc, zc = 0.5 * (re_[1:] + re_[:-1]), 0.5 * (ze[1:] + ze[:-1])
    nr, nz = len(rc), len(zc)
    R, Z = np.meshgrid(rc, zc, indexing="ij")
    half_h = p.cleft_height / 2
    cleft = (R < p.cleft_radius) & (Z < half_h)
    solid = (R < p.cleft_radius) & (Z >= half_h) & (Z < half_h + p.element_height)
    active = ~solid

    alpha = np.where(cleft, 1.0, p.alpha)
    diff = np.where(cleft, p.d_free * p.d_cleft_ratio, p.d_free * p.dstar_ratio)
    ad = np.where(active, alpha * diff, 0.0)
    vol = np.pi * (re_[1:] ** 2 - re_[:-1] ** 2)[:, None] * np.diff(ze)[None, :]
    cap = np.where(active, alpha * vol, 0.0)
    k_up = p.k_uptake_ref * (p.alpha_ref / p.alpha if p.uptake_scales_with_alpha else 1.0)
    uptake = np.where(active & ~cleft, k_up, 0.0)

    idx = -np.ones((nr, nz), dtype=int)
    idx[active] = np.arange(active.sum())
    n = int(active.sum())
    rows, cols, vals = [], [], []
    diag = np.zeros(n)

    def couple(a, b, g):
        rows.extend([a, b])
        cols.extend([b, a])
        vals.extend([-g, -g])
        diag[a] += g
        diag[b] += g

    for i in range(nr - 1):
        area = 2 * np.pi * re_[i + 1] * np.diff(ze)
        d1, d2 = re_[i + 1] - rc[i], rc[i + 1] - re_[i + 1]
        ok = active[i] & active[i + 1]
        g = np.zeros(nz)
        g[ok] = area[ok] / (d1 / ad[i, ok] + d2 / ad[i + 1, ok])
        for j in np.nonzero(ok)[0]:
            couple(idx[i, j], idx[i + 1, j], g[j])
    ring = np.pi * (re_[1:] ** 2 - re_[:-1] ** 2)
    for j in range(nz - 1):
        d1, d2 = ze[j + 1] - zc[j], zc[j + 1] - ze[j + 1]
        ok = active[:, j] & active[:, j + 1]
        g = np.zeros(nr)
        g[ok] = ring[ok] / (d1 / ad[ok, j] + d2 / ad[ok, j + 1])
        for i in np.nonzero(ok)[0]:
            couple(idx[i, j], idx[i, j + 1], g[i])
    for j in range(nz):
        if active[-1, j]:
            diag[idx[-1, j]] += 2 * np.pi * re_[-1] * (ze[j + 1] - ze[j]) * ad[-1, j] / (re_[-1] - rc[-1])
    for i in range(nr):
        if active[i, -1]:
            diag[idx[i, -1]] += ring[i] * ad[i, -1] / (ze[-1] - zc[-1])

    lap = sp.csc_matrix((vals, (rows, cols)), shape=(n, n)) + sp.diags(diag)
    m = cap[active]
    k_m = (uptake * cap)[active]

    release = cleft & (R < 0.0125)
    rel_idx = idx[release]
    c_rel = (p.q_molecules / 2) * MOLEC_PER_UM3_IN_MM / vol[release].sum()
    c = np.zeros(n)
    if p.release_ms <= 0:
        c[rel_idx] = c_rel

    psd = (cleft & (R < p.psd_radius))[active]
    w_psd = vol[active][psd] / vol[active][psd].sum()
    annulus = (cleft & (R >= 0.5 * p.psd_radius) & (R < p.psd_radius))[active]
    w_ann = vol[active][annulus] / vol[active][annulus].sum()
    dist = np.sqrt(R**2 + Z**2)
    shell = (active & ~cleft & (dist >= 0.4) & (dist <= 0.6))[active]
    w_shell = cap[active][shell] / cap[active][shell].sum()

    schedule = [(0.002, 2e-5), (0.05, 2e-4), (1.0, 2e-3), (10.0, 1e-2), (p.t_end, 5e-2)]
    t = 0.0
    ts, c_psd, c_ann, c_shell, amount = [0.0], [c[psd] @ w_psd], [c[annulus] @ w_ann], [c[shell] @ w_shell], [m @ c]
    for t_stop, dt in schedule:
        dt *= dt_scale
        steps = int(round((t_stop - t) / dt))
        if steps <= 0:
            continue
        solve = spla.splu((sp.diags(m / dt + k_m) + lap).tocsc()).solve
        for _ in range(steps):
            if p.release_ms > 0 and t < p.release_ms:
                c[rel_idx] += c_rel * (min(t + dt, p.release_ms) - t) / p.release_ms
            c = solve(m / dt * c)
            t += dt
            ts.append(t)
            c_psd.append(c[psd] @ w_psd)
            c_ann.append(c[annulus] @ w_ann)
            c_shell.append(c[shell] @ w_shell)
            amount.append(m @ c)
    return {
        "t": np.array(ts),
        "c_psd": np.array(c_psd),
        "c_annulus": np.array(c_ann),
        "c_shell": np.array(c_shell),
        "amount": np.array(amount),
        "n_cells": n,
    }


def receptor(t: np.ndarray, conc: np.ndarray, a: float, b: float) -> np.ndarray:
    r = np.zeros_like(t)
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        cm = 0.5 * (conc[k] + conc[k - 1])
        rate = a * cm + b
        r_inf = a * cm / rate
        r[k] = r_inf + (r[k - 1] - r_inf) * np.exp(-rate * dt)
    return r


def metrics(res: dict) -> dict:
    t, cp, ca, cs = res["t"], res["c_psd"], res["c_annulus"], res["c_shell"]
    i_pk = int(np.argmax(ca))
    after = np.nonzero(ca[i_pk:] <= ca[i_pk] / np.e)[0]
    out = {
        "psd_peak_mM": float(ca[i_pk]),
        "psd_t_peak_ms": float(t[i_pk]),
        "psd_decay_1e_ms": float(t[i_pk + after[0]] - t[i_pk]) if after.size else float("nan"),
        "psd_integral_mM_ms": float(trapz(cp, t)),
        "psd_conc_at_1ms_mM": float(np.interp(1.0, t, cp)),
        "extra_peak_uM": float(cs.max() * 1e3),
        "extra_integral_uM_ms": float(trapz(cs, t) * 1e3),
    }
    for name, (a, b) in RECEPTORS.items():
        r = receptor(t, cp, a, b)
        out[f"{name}_peak"] = float(r.max())
        out[f"{name}_integral_ms"] = float(trapz(r, t))
    r_ex = receptor(t, cs, *RECEPTORS["NMDA"])
    out["extraNMDA_peak"] = float(r_ex.max())
    out["extraNMDA_integral_ms"] = float(trapz(r_ex, t))
    out["mass_left_at_end"] = float(res["amount"][-1] / res["amount"].max())
    return out


def pair(scenario: dict, **overrides) -> tuple[dict, dict, dict, dict]:
    a_pos, d_pos = scenario["MY+"]
    a_neg, d_neg = scenario["MY-"]
    base = {"alpha_ref": a_pos, **overrides}
    p_pos = Params(alpha=a_pos, dstar_ratio=d_pos, **base)
    p_neg = Params(alpha=a_neg, dstar_ratio=d_neg, **base)
    r_pos, r_neg = simulate(p_pos), simulate(p_neg)
    return r_pos, r_neg, metrics(r_pos), metrics(r_neg)


KEYS = [
    ("psd_peak_mM", "Peak glutamate, PSD rim (50-100 nm)"),
    ("psd_integral_mM_ms", "Time-integrated glutamate at PSD"),
    ("AMPA_peak", "AMPA peak occupancy"),
    ("AMPA_integral_ms", "AMPA occupancy integral"),
    ("NMDA_peak", "NMDA peak occupancy"),
    ("NMDA_integral_ms", "NMDA occupancy integral"),
    ("GABA_A_integral_ms", "GABA_A kinetics (occupancy integral)"),
    ("extraNMDA_integral_ms", "Extrasynaptic NMDA occupancy integral"),
]


def main() -> None:
    LABELS = scenarios()
    MODEL_2D = LABELS[0][1]
    OUT.mkdir(exist_ok=False)
    results = {}
    traces = {}
    for label, scen in LABELS:
        r_pos, r_neg, m_pos, m_neg = pair(scen)
        results[label] = {"MY+": m_pos, "MY-": m_neg, "ratio": {k: m_neg[k] / m_pos[k] for k, _ in KEYS}}
        if label != "packed_38nm":
            traces[label] = (r_pos, r_neg)
        np.savez_compressed(OUT / f"traces_{label}.npz", t_pos=r_pos["t"], c_psd_pos=r_pos["c_psd"], c_shell_pos=r_pos["c_shell"],
                            t_neg=r_neg["t"], c_psd_neg=r_neg["c_psd"], c_shell_neg=r_neg["c_shell"],
                            c_rim_pos=r_pos["c_annulus"], c_rim_neg=r_neg["c_annulus"])

    sens_rows = []
    variations = [
        ("baseline", {}),
        ("cleft radius 0.10 um", {"cleft_radius": 0.10, "psd_radius": 0.07}),
        ("cleft radius 0.20 um", {"cleft_radius": 0.20, "psd_radius": 0.13}),
        ("cleft height 15 nm", {"cleft_height": 0.015}),
        ("cleft height 25 nm", {"cleft_height": 0.025}),
        ("D in cleft 0.5 x D_free", {"d_cleft_ratio": 0.5}),
        ("D in cleft 0.2 x D_free", {"d_cleft_ratio": 0.2}),
        ("release over 0.1 ms", {"release_ms": 0.1}),
        ("uptake 0.2 /ms", {"k_uptake_ref": 0.2}),
        ("uptake 5 /ms", {"k_uptake_ref": 5.0}),
        ("uptake not scaled by alpha", {"uptake_scales_with_alpha": False}),
        ("1000 molecules", {"q_molecules": 1000.0}),
        ("5000 molecules", {"q_molecules": 5000.0}),
        ("element height 0.1 um", {"element_height": 0.10}),
        ("element height 0.6 um", {"element_height": 0.60}),
        ("D_free 0.76 um2/ms (25 C)", {"d_free": 0.76}),
        ("D_free 0.96 um2/ms (35 C)", {"d_free": 0.96}),
    ]
    for name, ov in variations:
        _, _, m_pos, m_neg = pair(MODEL_2D, **ov)
        row = {"variation": name}
        row.update({k: m_neg[k] / m_pos[k] for k, _ in KEYS})
        sens_rows.append(row)

    convergence = {}
    for state, (alpha, dstar) in MODEL_2D.items():
        p_chk = Params(alpha=alpha, dstar_ratio=dstar, alpha_ref=MODEL_2D["MY+"][0])
        m_coarse = results["packed_20nm"][state]
        m_fine = metrics(simulate(p_chk, refine=2.0, dt_scale=0.5))
        convergence[state] = {k: abs(m_fine[k] / m_coarse[k] - 1) for k, _ in KEYS}

    summary = {
        "assumptions": asdict(Params(alpha=MODEL_2D["MY+"][0], dstar_ratio=MODEL_2D["MY+"][1], alpha_ref=MODEL_2D["MY+"][0])),
        "scenarios": {lab: scen for lab, scen in LABELS},
        "mapping_weight_at_2_wraps_excitatory": MAPPING_WEIGHT_FLOOR_EXC,
        "mapping_weight_at_2_wraps_inhibitory": MAPPING_WEIGHT_FLOOR_INH,
        "inverse_alpha_ratio_model_2D": MODEL_2D["MY+"][0] / MODEL_2D["MY-"][0],
        "results": results,
        "convergence_rel_change_refine2_dt_half": convergence,
    }
    (OUT / "explicit_glutamate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(OUT / "explicit_glutamate_sensitivity.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["variation"] + [k for k, _ in KEYS])
        w.writeheader()
        w.writerows(sens_rows)

    publish(traces, summary, sens_rows)


def publish(traces, summary, sens_rows):
    plot(traces, summary["results"], sens_rows)
    with redirect_stdout(StringIO()) as capture:
        report(summary, sens_rows)
    text = capture.getvalue()
    (OUT / "run.log").write_text(text, encoding="utf-8")
    print(text, end="")


def report(summary, sens_rows):
    results = summary["results"]
    convergence = summary["convergence_rel_change_refine2_dt_half"]
    print("MY-/MY+ ratios (packed 20 nm | packed 20 nm, in vivo lambda | packed 38 nm):")
    for k, lab in KEYS:
        print(f"  {lab:42s} {results['packed_20nm']['ratio'][k]:6.3f} | {results['packed_20nm_invivo_lambda']['ratio'][k]:6.3f}"
              f" | {results['packed_38nm']['ratio'][k]:6.3f}")
    print(f"  mapping at 2 wraps (exc / inh): {MAPPING_WEIGHT_FLOOR_EXC:.3f} / {MAPPING_WEIGHT_FLOOR_INH:.3f} ; "
          f"inverse-alpha ratio: {summary['inverse_alpha_ratio_model_2D']:.3f}")
    for lab in ("packed_20nm", "packed_20nm_invivo_lambda"):
        mp = results[lab]["MY+"]
        print(f"{lab} MY+: peak {mp['psd_peak_mM']:.2f} mM at {mp['psd_t_peak_ms']*1e3:.1f} us, decay(1/e) "
              f"{mp['psd_decay_1e_ms']*1e3:.0f} us, AMPA peak {mp['AMPA_peak']:.3f}, mass left {mp['mass_left_at_end']:.3g}")
        mn = results[lab]["MY-"]
        print(f"{lab} MY-: peak {mn['psd_peak_mM']:.2f} mM at {mn['psd_t_peak_ms']*1e3:.1f} us, decay(1/e) "
              f"{mn['psd_decay_1e_ms']*1e3:.0f} us, AMPA peak {mn['AMPA_peak']:.3f}")
    print("sensitivity (range of MY-/MY+ across variations):")
    for k, lab in KEYS:
        v = [r[k] for r in sens_rows]
        print(f"  {lab:42s} {min(v):6.3f} - {max(v):6.3f}")
    for state, errors in convergence.items():
        print("convergence (max rel change, grid x2 & dt/2):", state, f"{max(errors.values()):.3%}")


def plot(traces: dict, results: dict, sens_rows: list) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(11, 9.2))
    colors = {"MY+": "0.35", "MY-": "#c0392b"}
    styles = {"packed_20nm": "-", "packed_20nm_invivo_lambda": "--"}
    names = {"packed_20nm": "packed geometry (20 nm gap)", "packed_20nm_invivo_lambda": "same, tissue tortuosity 1.6"}
    for lab, (r_pos, r_neg) in traces.items():
        for cond, res in (("MY+", r_pos), ("MY-", r_neg)):
            t = res["t"][1:]
            ax[0, 0].loglog(t, res["c_psd"][1:], styles[lab], color=colors[cond], label=f"{cond}, {names[lab]}")
            ax[1, 0].loglog(t, np.maximum(res["c_shell"][1:] * 1e3, 1e-6), styles[lab], color=colors[cond])
            if lab == "packed_20nm":
                for rec, ls in (("AMPA", "-"), ("NMDA", ":")):
                    r = receptor(res["t"], res["c_psd"], *RECEPTORS[rec])
                    ax[0, 1].semilogx(t, r[1:], ls, color=colors[cond], label=f"{rec}, {cond}")
    ax[0, 0].set(xlabel="Time after release (ms)", ylabel="Glutamate at PSD (mM)", title="a  Cleft concentration over the PSD",
                 xlim=(1e-4, 50), ylim=(1e-6, 10))
    ax[0, 0].legend(fontsize=7, frameon=False)
    ax[0, 1].set(xlabel="Time after release (ms)", ylabel="Receptor occupancy (fraction)", title="b  Postsynaptic receptors (20 nm packing)",
                 xlim=(1e-3, 50))
    ax[0, 1].legend(fontsize=7, frameon=False)
    ax[1, 0].set(xlabel="Time after release (ms)", ylabel="Glutamate 0.4–0.6 μm from release (μM)",
                 title="c  Extrasynaptic concentration", xlim=(1e-3, 50), ylim=(1e-3, None))

    labels = [lab for _, lab in KEYS]
    y = np.arange(len(KEYS))
    for off, lab, col in ((-0.18, "packed_20nm", "0.35"), (0.18, "packed_20nm_invivo_lambda", "#2e79b5")):
        ax[1, 1].barh(y + off, [results[lab]["ratio"][k] for k, _ in KEYS], height=0.34, color=col, label=names[lab])
    lo = [min(r[k] for r in sens_rows) for k, _ in KEYS]
    hi = [max(r[k] for r in sens_rows) for k, _ in KEYS]
    ax[1, 1].hlines(y - 0.18, lo, hi, color="k", lw=1)
    ax[1, 1].axvline(MAPPING_WEIGHT_FLOOR_EXC, color="#c0392b", ls="--", lw=1,
                     label=f"2-wrap weight, excitatory ({MAPPING_WEIGHT_FLOOR_EXC:.3f})")
    ax[1, 1].axvline(MAPPING_WEIGHT_FLOOR_INH, color="#c0392b", ls=":", lw=1,
                     label=f"2-wrap weight, inhibitory ({MAPPING_WEIGHT_FLOOR_INH:.3f})")
    ax[1, 1].axvline(1.0, color="0.6", lw=0.8)
    ax[1, 1].set_yticks(y, labels, fontsize=8)
    ax[1, 1].invert_yaxis()
    ax[1, 1].set(xlabel="MY- / MY+ ratio", title="d  Explicit model vs reduced-order mapping", xlim=(0, 1.15))
    ax[1, 1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.13), ncol=2)
    fig.text(0.01, 0.005, "Black bars: sensitivity range (20 nm packing). "
             "Release of 3000 molecules; D_free = 0.5 μm²/ms; first-order uptake 1/ms at MY+ α.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "explicit_glutamate_MYpos_vs_MYneg.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "explicit_glutamate_MYpos_vs_MYneg.svg", bbox_inches="tight")
    fig.savefig(OUT / "explicit_glutamate_MYpos_vs_MYneg.tiff", dpi=900, bbox_inches="tight",
                pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)


def replot():
    """Recreate Supplementary Fig. 9 and its log from the checked, archived traces."""
    summary = json.loads((OUT / "explicit_glutamate_summary.json").read_text(encoding="utf-8"))
    if set(summary["convergence_rel_change_refine2_dt_half"]) != {"MY+", "MY-"}:
        raise ValueError("Both convergence checks are required")
    traces = {}
    for name, geometry in scenarios():
        for cond in geometry:
            np.testing.assert_allclose(summary["scenarios"][name][cond], geometry[cond])
        with np.load(OUT / f"traces_{name}.npz", allow_pickle=False) as z:
            curve = []
            for suffix, cond in (("pos","MY+"),("neg","MY-")):
                res = {k:z[f"{k}_{suffix}"] for k in ("t","c_psd","c_shell","c_rim")}
                np.testing.assert_allclose(res["c_rim"].max(),summary["results"][name][cond]["psd_peak_mM"])
                np.testing.assert_allclose(trapz(res["c_psd"],res["t"]),
                                           summary["results"][name][cond]["psd_integral_mM_ms"])
                curve.append(res)
            if name != "packed_38nm":
                traces[name] = curve
    with (OUT / "explicit_glutamate_sensitivity.csv").open(encoding="utf-8-sig") as fh:
        rows = [{k:float(row[k]) for k,_ in KEYS} for row in csv.DictReader(fh)]
    if len(rows) != 17:
        raise ValueError("Expected the baseline and all 16 perturbations")
    publish(traces, summary, rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["--replot"]:
        replot()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Usage: explicit_glutamate_cleft_dense.py [--replot]")
