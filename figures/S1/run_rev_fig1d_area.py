# -*- coding: utf-8 -*-
"""Fig 4.1D, upper chart: area composition of the MY+ sections per sublayer, mean +- SD of the 8 geometries.

The chart splits the section by what occupies it rather than by cell type:
pre-fill profiles (typed processes, somata and other processes, without their myelin), myelin, the fine processes of the fill
 and the ECS.  On the 0.005 um lattice of the filled geometry, wall columns removed as in run_rev_fig1d_composition.py
(so the ECS part is the volume fraction of the panel below it):
  ECS             pore of the filled geometry (obst_myelin of dense20_<rep>_<layer>.npz)
  fine processes  solid of the filled geometry that is pore in the source geometry (source obst_myelin, 2 x 2 nodes per pixel)
  myelin          myelin_volume_fraction.MYplus_percent of myelin_statistics_summary_<layer>.json (as Fig 4.1E)
  coarse          solid of the source geometry minus the myelin
The masks do not separate an axon from its myelin, hence the JSON for the myelin.  Check: the extra myelin of MY+ over MY- in the masks
(source obst_myelin & ~obst_bare) against MYplus - MYminus of the JSON.

    S1_DENSE_DIR=<dir of dense20_*.npz> S1_SOURCE_DIR=<dir of Simulation_*.npz> S1_MYELIN_JSON_DIR=<dir of the JSON> \
    FIG_OUT_DIR=<dir> python figures/S1/run_rev_fig1d_area.py
"""
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REV = Path(__file__).resolve().parents[3]
DENSE = Path(os.environ.get("S1_DENSE_DIR", REV / "geom_dense"))
SOURCE = Path(os.environ.get("S1_SOURCE_DIR", REV / "geom_source"))
JSON_DIR = Path(os.environ.get("S1_MYELIN_JSON_DIR", REV / "figures_data" / "s1_fig1e"))
OUT = Path(os.environ.get("FIG_OUT_DIR", REV / "figures_rev" / "Fig1"))
LAYERS = [("SO", "stratum_oriens"), ("SP", "pyramidal_layer"), ("SR", "stratum_radiatum"), ("SLM", "stratum_lacunosum")]
# greys of Fig 4.1C (coarse 0.45, fill 0.80) and a blue of its ECS colour map
# All layers include separately placed somata, with one much larger soma in SP.
PARTS = [("coarse", "Pre-fill profiles\n(including somata)", "0.45"), ("myelin", "Myelin", "0.15"), ("fine", "Fine processes", "0.80"),
         ("ecs", "ECS", plt.cm.Blues(0.5))]

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 7, "font.weight": "bold",
                     "axes.labelweight": "bold", "axes.linewidth": 0.8, "svg.fonttype": "none"})


def fractions(layer, rep, mvf):
    case = f"dense20_{rep}_{layer}"
    solid = np.load(DENSE / f"{case}.npz")["obst_myelin"].astype(bool)
    ref = json.load(open(DENSE / f"{case}.ref.json"))
    src = np.load(SOURCE / ref["source"])
    k = solid.shape[0] // src["obst_myelin"].shape[0]
    s_my, s_bare = (np.repeat(np.repeat(src[key].astype(bool), k, axis=0), k, axis=1) for key in ("obst_myelin", "obst_bare"))
    if s_my.shape != solid.shape or (s_my & ~solid).any():
        raise SystemExit(f"{case}: source solid {s_my.shape} does not sit inside the filled solid {solid.shape}")
    keep = ~solid.all(axis=0)
    solid, s_my, s_bare = solid[:, keep], s_my[:, keep], s_bare[:, keep]
    myelin = mvf["MYplus_percent"] / 100.0
    return {"coarse": float(s_my.mean()) - myelin, "myelin": myelin, "fine": float((solid & ~s_my).mean()), "ecs": float((~solid).mean()),
            "extra_myelin_mask": float((s_my & ~s_bare).mean()), "extra_myelin_json": (mvf["MYplus_percent"] - mvf["MYminus_percent"]) / 100.0,
            "source": ref["source"]}


def main():
    keys = [k for k, _, _ in PARTS]
    vals = np.full((len(LAYERS), len(PARTS), 8), np.nan)
    rows = []
    for i, (short, layer) in enumerate(LAYERS):
        stats_ = json.load(open(JSON_DIR / f"myelin_statistics_summary_{short}.json", encoding="utf-8"))["statistics"]
        for s in sorted(stats_, key=lambda s: s["sim_index"]):
            f = fractions(layer, s["sim_index"], s["myelin_volume_fraction"])
            vals[i, :, s["sim_index"] - 1] = [f[k] for k in keys]
            rows.append((short, s["sim_index"], f))
            print(f"{short} {s['sim_index']}: " + ", ".join(f"{k} {f[k]:.4f}" for k in keys)
                  + f"; extra myelin MY+ over MY- mask {f['extra_myelin_mask']:.4f} / json {f['extra_myelin_json']:.4f} ({f['source']})",
                  flush=True)
    cache = OUT / "Fig1d_widths_MYplus.npz"
    if cache.exists():
        alpha = np.load(cache, allow_pickle=True)["alpha"].item()
        d = max(abs(f["ecs"] - alpha[(short, rep)]) for short, rep, f in rows)
        print(f"ECS part against the volume fractions of {cache.name}: max |difference| {d:.2e}")
    diff = np.array([f["extra_myelin_mask"] - f["extra_myelin_json"] for _, _, f in rows])
    print(f"extra myelin, mask - json: {diff.mean():+.4f} on average (range {diff.min():+.4f} to {diff.max():+.4f})")

    mean, sd = vals.mean(axis=2), vals.std(axis=2, ddof=1)
    for i, (short, _) in enumerate(LAYERS):
        print(f"{short}: " + ", ".join(f"{k} {100 * mean[i, j]:.1f} +- {100 * sd[i, j]:.1f} %" for j, k in enumerate(keys)))
    pooled = vals.transpose(1, 0, 2).reshape(len(PARTS), -1)
    print("pooled (n = 32): " + ", ".join(f"{k} {100 * pooled[j].mean():.1f} +- {100 * pooled[j].std(ddof=1):.1f} %" for j, k in enumerate(keys)))
    solid_share = vals[:, 2, :] / (1.0 - vals[:, 3, :])
    print("fine processes as a share of the solid: " + ", ".join(f"{s} {100 * solid_share[i].mean():.0f} %" for i, (s, _) in enumerate(LAYERS)))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "Fig1d_area_composition_MYplus.csv", "w", encoding="utf-8") as fh:
        fh.write("layer,sim_index," + ",".join(keys) + ",extra_myelin_mask,extra_myelin_json,source\n")
        for short, rep, f in rows:
            fh.write(f"{short},{rep}," + ",".join(f"{f[k]:.6f}" for k in keys)
                     + f",{f['extra_myelin_mask']:.6f},{f['extra_myelin_json']:.6f},{f['source']}\n")

    fig, ax = plt.subplots(figsize=(3.0, 1.35))
    y = np.arange(len(LAYERS))
    left = np.zeros(len(LAYERS))
    for j, (_, label, color) in enumerate(PARTS):
        ax.barh(y, 100 * mean[:, j], left=left, height=0.7, color=color, edgecolor="white", linewidth=0.5, label=label, zorder=2,
                xerr=100 * sd[:, j], error_kw={"ecolor": "black", "elinewidth": 0.5, "capsize": 1.5, "capthick": 0.5, "zorder": 3})
        left += 100 * mean[:, j]
    ax.set_yticks(y)
    ax.set_yticklabels([s for s, _ in LAYERS])
    ax.invert_yaxis()
    # The rightmost segment ends at 100%; retain both halves of its SD bar.
    ax.set_xlim(0, 100 + 100 * sd[:, -1].max() + 1)
    ax.set_xlabel("Area fraction of the section (%)", fontsize=7, fontweight="bold")
    leg = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=6.5, handlelength=1.0, handleheight=1.0,
                    borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_fontweight("bold")
    ax.tick_params(labelsize=7, width=0.8, length=3)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for ext, kw in ((".png", {"dpi": 600}), (".svg", {}), (".tiff", {"dpi": 900, "pil_kwargs": {"compression": "tiff_lzw"}})):
        fig.savefig(str(OUT / "Fig1d_area_composition_MYplus") + ext, bbox_inches="tight", pad_inches=0.03, facecolor="white", **kw)
    plt.close(fig)
    print("saved Fig1d_area_composition_MYplus")


if __name__ == "__main__":
    main()
