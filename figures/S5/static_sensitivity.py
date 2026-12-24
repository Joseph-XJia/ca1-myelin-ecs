"""Recount final S5 sensitivity arms without rerunning neurons.

Example: python static_sensitivity.py results/ <out>
Only finished runs with matching manifests enter the inventory. Summaries
and panels use complete eight-repeat arms, never partial positive controls.
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _tiff_export_patch  # noqa: F401
from s5_inputs import BATCH, GROUPS, REPEATS, RunIndex, read_json
from spike_train_qc import load_unmerged_trains, collapse_hard_refractory
from s5_stats import _test, holm_adjust

DOSE = ["normal_L32", "normal_L42", "normal_L53", "normal_L63"]
MATCHED = ["sens_novar", "sens_refrac3novar"]
SENS = ["sens_refrac3", "sens_i2p1p5", "sens_p2ix0.25", "sens_p2ix0.5", "sens_p2ix0.75"]
POS = ["pos_exc4of6", "pos_exc5of6", "pos_inhx0p5", "pos_inhx2"]
MAP = [f"map_{name}_L{level}" for level in ("42", "53") for name in ("off", "strong", "expl")]
DESIGN = {
    BATCH: GROUPS,
    "s5u2_dose_d20cap06_n500": DOSE,
    "s5u2_r2map_d20cap06_n500": MAP,
    "s5u2_sens_d20cap06_n500": SENS,
    "s5_matched_novar_1217": MATCHED,
    "s5u_ipsp_sens_d20cap06_n500": ["layer_L63", "ecs_L63", "ecs_high"],
    "s5u2_r2pos_d20cap06_n500": POS,
}
TYPES = ("pyramidal", "interneuron")
RA = "normal_high"
COLORS = ("#366B9B", "#8D518D")
PANEL_W_IN = float(os.environ.get("S8_PANEL_WIDTH_IN", 4.1))


def runs(base, index):
    roots = [base / "runs", *sorted(base.glob("runs_a800_s5/*/runs"))]
    missing = []
    for batch, tags in DESIGN.items():
        for tag in tags:
            for r in REPEATS:
                if (tag.startswith("ecs_") and r > 3) or (tag == "normal_L63" and r <= 3):
                    continue
                census = "csds" if tag.startswith("csds_") else "normal"
                paths = [d / batch / f"{tag}_r{r}" / f"sim_run_{r}_{census}" for d in roots]
                # A partial rsync can copy the completion marker before the
                # event files. Do not count such a copy, even after a rerun.
                paths = [p for p in paths if all(f.is_file() and f.stat().st_size for f in (
                    p / "run_done.json", p / "run_manifest.json",
                    p / "data" / f"sim_spike_trains_{census}.mat"))]
                if not paths and tag in POS + MATCHED:
                    missing.append(f"{tag}_r{r}")
                    continue
                if len(paths) != 1:
                    raise ValueError(f"{tag} r{r}: expected one complete run, got {paths}")
                src = paths[0]
                m = read_json(src / "run_manifest.json")
                done = read_json(src / "run_done.json")
                sw = m["switches"]
                overrides = sw["NIMG_REV_MECH1_OVERRIDES"]
                env = m["environment"]
                hold = (["level", *map(int, tag[-2:])] if "_L" in tag else
                        ["phase", "minimum" if tag.endswith("_low") else "initial"])
                ref = read_json(index.data[f"{census}_high"][r].parent / "run_manifest.json")
                if tag in MATCHED:
                    # Older sensitivity controls skipped two RNG draws and
                    # changed leak variation too. Never mix those with these.
                    if not (m["git"]["commit"] or "").startswith("13ae65f+s5matched-"):
                        raise ValueError(f"Not a matched-draw control: {src}")
                    for ct in TYPES:
                        for k in ("soma_gl_hh_S_cm2", "soma_el_hh_mV"):
                            current = m["network"]["model_probe"][ct][k]
                            previous = ref["network"]["model_probe"][ct][k]
                            if not np.isclose(current["mean"], previous["mean"], rtol=1e-10, atol=1e-12):
                                raise ValueError(f"Leak probe mismatch for {ct} {k}: {src}")
                scale = m["recurrent_scale"]
                i2p = {"sens_i2p1p5": 1.5, "pos_inhx0p5": .5, "pos_inhx2": 2}.get(tag, 1)
                p2i = float(tag.split("p2ix")[1]) if "p2ix" in tag else 1
                if not all([
                    m["status"] == done["status"] == "completed",
                    m["repeat"] == done["run_index"] == r, m["group"] == census,
                    m["total_time_ms"] == 5000, m["num_cells"] == 500,
                    m["integrator"]["h_dt_ms"] == 0.00625, m["integrator"]["h_celsius"] == 15,
                    sw["NIMG_REV_ECS_DATA_DIR"] == "data/extracellular_fraction/gap_20nm",
                    overrides["ECS_ABSOLUTE_MAX_DILUTION"] == .6,
                    overrides.get("IPSP_EREV_LAYER_BASED", 1) == int(tag == "layer_L63"),
                    sw["NIMG_REV_MYELIN_HOLD"] == hold, sw["NIMG_REV_S6_CENSUS"] == census,
                    (m["network_seed"], m["schaffer_seed"]) == index.seeds[r],
                    m["network"]["structure_sha1"] == ref["network"]["structure_sha1"],
                    float(env["SECTION6_NETCON_REFRAC_MS_OVERRIDE"]) == (3 if "refrac3" in tag else 2),
                    int(env.get("SECTION6_DISABLE_NABAR_KBAR_VARIATION", 0)) == int("novar" in tag),
                    scale["pyramidal->interneuron"] == p2i, scale["interneuron->pyramidal"] == i2p,
                    m["schaffer"]["syn_per_pyr"] == {"pos_exc4of6": 4, "pos_exc5of6": 5}.get(tag, 6),
                    overrides.get("PRESYNAPTIC_WEIGHT_SCALE_MIN_E", .28) ==
                    (1 if "map_off" in tag else .14 if "map_strong" in tag else .70 if "map_expl" in tag else .28),
                ]):
                    raise ValueError(f"Unexpected design: {src}")
                yield tag, r, src, m
    if len(missing) > 0:
        print("Excluded until complete:", ", ".join(missing))


def rates(base, index):
    rows = []
    for tag, r, path, m in runs(base, index):
        file = path / "data" / f"sim_spike_trains_{m['group']}.mat"
        cells, dur = load_unmerged_trains(file)
        for ct in TYPES:
            if len(cells[ct]) != m["network"]["cell_type_counts"][ct]:
                raise ValueError(f"Cell count mismatch: {file}")
            row = dict(tag=tag, repeat=r, cell_type=ct, network_seed=m["network_seed"],
                       input_seed=m["schaffer_seed"], n_cells=len(cells[ct]), source=str(path))
            for w in (2, 3, 5, 8, 10, 15, 20):
                n = sum(len(collapse_hard_refractory(x, w)) for x in cells[ct])
                row[f"hz_{w}ms"] = 1000 * n / (dur * len(cells[ct]))
            rows.append(row)
    df = pd.DataFrame(rows)
    # ecs_high r1–3 duplicate the high reference; count each seed once.
    # ecs_L63 r1–3 and normal_L63 r4–8 use the same ECS rule, not layer_L63.
    df["arm"] = df.tag.replace({"ecs_L63": "normal_L63"})
    return df


def draw(out, name, vectors, labels, ylabel, reference=None):
    fig, axs = plt.subplots(1, 2, figsize=(PANEL_W_IN, 2.25), layout="constrained")
    for ax, y, color, title in zip(axs, vectors, COLORS, ("Pyramidal", "Interneuron")):
        if y.shape != (8, len(labels)) or not np.isfinite(y).all():
            raise ValueError(f"Incomplete panel: {name}")
        x = np.arange(len(labels))
        if reference is not None:
            ax.axhline(reference, lw=.65, color=".48", ls="--")
        ax.plot(x, y.T, color=color, alpha=.24, lw=.65)
        ax.errorbar(x, y.mean(0), yerr=y.std(0, ddof=1)/np.sqrt(8), color=color, lw=1,
                    marker="o", markersize=3.2, capsize=2, zorder=5)
        ax.set_xticks(x, labels, rotation=35, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        if name != "SuppFig8b_refractory_decomposition":
            ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=500, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--waveform-ratios", type=Path, required=True)
    args = parser.parse_args()
    idx = RunIndex(args.base / "runs" / BATCH, test=False)
    df = rates(args.base, idx)
    n = df.groupby(["arm", "cell_type"]).repeat.nunique()
    complete = sorted(k for k in df.arm.unique() if all(n[k, ct] == 8 for ct in TYPES))
    wide = df.set_index(["arm","cell_type","repeat"]).sort_index()
    if not wide.index.is_unique:
        raise ValueError("Duplicate seed in an arm")

    def value(arm, w=3):
        if arm not in complete:
            raise ValueError(f"Cannot report incomplete arm {arm}")
        return np.vstack([wide.loc[(arm, ct), f"hz_{w}ms"].reindex(REPEATS) for ct in TYPES])

    main_data = pd.read_csv(args.summary).set_index(["group", "repeat"])
    for g in GROUPS:
        for j, var in enumerate(["fr_pyr_mean", "fr_int_mean"]):
            np.testing.assert_allclose(value(g)[j], main_data.loc[g, var].reindex(REPEATS), atol=1e-10)
    args.out.mkdir(parents=True, exist_ok=False)
    df.to_csv(args.out / "inventory_rates.csv", index=False)
    ready = df[df.arm.isin(complete)]
    ready.groupby(["arm", "cell_type"])[[k for k in df if k.startswith("hz_")]].mean().to_csv(
        args.out / "mean_rates_complete.csv")
    contrasts = []
    for targets, baseline in ((SENS + MATCHED, RA), (POS, RA), (DOSE, RA),
                              (["layer_L63"], "normal_L63"),
                              ([k for k in MAP if k.endswith("42")], "normal_L42"),
                              ([k for k in MAP if k.endswith("53")], "normal_L53")):
        for j, ct in enumerate(TYPES):
            tested = []
            for arm in targets:
                if arm not in complete:
                    continue
                x, y = value(baseline)[j], value(arm)[j]
                tested.append(dict(arm=arm, baseline=baseline, cell_type=ct, baseline_hz=x.mean(),
                                   arm_hz=y.mean(), **_test(y-x, REPEATS)))
            if len(tested) == len(targets) or targets == SENS + MATCHED:
                # Unavailable contrasts cannot shrink the seven planned tests.
                ps = [z["p"] for z in tested] + [np.nan] * (len(targets) - len(tested))
                for row, p in zip(tested, holm_adjust(ps)):
                    row["p_holm"] = p
                contrasts.extend(tested)
    pd.DataFrame(contrasts).to_csv(args.out / "paired_sensitivity.csv", index=False)
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 8,
                         "axes.labelweight": "bold", "axes.titleweight": "bold", "svg.fonttype": "none"})
    hz = "Rate (Hz/cell)"
    stack = lambda arms: np.stack([value(a) for a in arms], axis=-1)
    # a: transmission refractory varied, counting rule always fixed at 3 ms.
    matched = set(MATCHED) <= set(complete)
    if matched:
        draw(args.out, "SuppFig8a_refractory", stack([RA, "sens_refrac3", *MATCHED]),
             ["2 ms +", "3 ms +", "2 ms −", "3 ms −"], hz)
    # b: first change counting on the very same train, then change transmission.
    parts = []
    paired = []
    for label, ref, var in (("var+", RA, "sens_refrac3"), ("var−", *MATCHED)):
        if label == "var−" and not matched:
            continue
        count = value(ref, 3) - value(ref, 2)
        transmission = value(var, 3) - value(ref, 3)
        np.testing.assert_allclose(count + transmission, value(var, 3) - value(ref, 2))
        parts.extend((count, transmission))
        for kind, data in (("counting", count), ("transmission", transmission)):
            for ct, a in zip(TYPES, data):
                paired.append(dict(variation=label, cell_type=ct, component=kind, **_test(a, REPEATS)))
    pd.DataFrame(paired).to_csv(args.out / "refractory_decomposition.csv", index=False)
    if matched:
        draw(args.out, "SuppFig8b_refractory_decomposition", np.stack(parts, axis=-1),
             ["Count +", "Trans. +", "Count −", "Trans. −"], "Δ rate (Hz/cell)", 0)
    draw(args.out, "SuppFig8d_pyr_to_int", stack(["sens_p2ix0.25","sens_p2ix0.5","sens_p2ix0.75", RA]),
         ["0.25×", "0.5×", "0.75×", "1×"], hz)
    if "pos_inhx2" in complete:
        draw(args.out, "SuppFig8e_int_to_pyr", stack([RA, "sens_i2p1p5", "pos_inhx2"]),
             ["1×", "1.5×", "2×"], hz)
    # The old hybrid demonstration is not a contrast for this full-morphology batch.
    draw(args.out, "SuppFig8f_full_morphology_dose", stack(["normal_low", *DOSE, RA]),
         ["Low", "3/2", "4/2", "5/3", "6/3", "High"], hz)
    ratios = pd.read_csv(args.waveform_ratios)
    if set(ratios.source_batch) != {BATCH}:
        raise ValueError("Unmatched waveform data")
    waves = [ratios[ratios.cell_type == ct].pivot(index="repeat",columns="group",values="ratio")
             .loc[list(REPEATS), list(GROUPS)].to_numpy() for ct in TYPES]
    draw(args.out, "SuppFig5h_waveform_detectability", waves,
         ["G1-Low", "G2-Low", "G1-High", "G2-High"], "Centre / flank", 1)
    report = dict(counter="discard [0,200) ms, exclude the 5 s endpoint, last-kept 3 ms dead time",
                  nruns=len(df)//2, complete_arms=complete,
                  pending={k:sorted(set(REPEATS) - set(df.loc[df.arm == k, 'repeat'])) for k in POS + MATCHED
                           if k not in complete})
    (args.out / "inventory.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
