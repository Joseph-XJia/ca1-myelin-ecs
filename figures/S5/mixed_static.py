"""REML random-intercept sensitivity for the balanced S5 2x2 design.

Four observations per Schaffer seed, saturated fixed-effects means. Orthogonal
projection onto the seed means and the within-seed deviations gives the exact
REML solution, including a constrained zero random-intercept variance. This
avoids treating a failed numerical optimisation as evidence for either model.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from s5_inputs import GROUPS, REPEATS, RunIndex
from s5_stats import CONTRASTS, analyse, holm_adjust


def balanced_reml(y):
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or y.shape[1] != 4 or y.shape[0] < 2 or not np.isfinite(y).all():
        raise ValueError("The closed-form REML solution requires complete seed blocks")
    n, k = y.shape
    means = y.mean(axis=0)
    residuals = y - means
    intercepts = residuals.mean(axis=1)
    ms_between = k * (intercepts @ intercepts) / (n - 1)
    ss_within = np.square(residuals - intercepts[:, None]).sum()
    sigma2 = ss_within / ((n - 1) * (k - 1))
    tau2 = (ms_between - sigma2) / k
    if tau2 <= 0:
        tau2 = 0.0
        sigma2 = np.square(residuals).sum() / (k * (n - 1))
    return means, float(sigma2), float(tau2)


def evaluate(key, y, ids):
    if GROUPS != ("normal_low", "csds_low", "normal_high", "csds_high"):
        raise ValueError("Contrast order is tied to the four specified group names")
    full = np.isfinite(y).all(1)
    n = int(full.sum())
    design = {"myelination": [-.5, -.5, .5, .5], "glial_composition": [-.5, .5, -.5, .5],
              "interaction": [1, -1, -1, 1]}
    for a, b, name in CONTRASTS:
        v = np.zeros(4)
        v[GROUPS.index(a)], v[GROUPS.index(b)] = -1, 1
        design[name] = v
    ref = analyse(y, ids)
    paired = [*ref["effects"].values(), *ref["pairs"]]
    if n == len(REPEATS):
        means, sigma2, tau2 = balanced_reml(y)
    else:
        sigma2 = tau2 = np.nan
    rows = []
    for (name, c), direct in zip(design.items(), paired):
        row = dict(metric=key, contrast=name, n_complete=n, n_paired=direct["n"],
                   input_seeds=";".join(str(i) for i in np.asarray(ids)[full]),
                   positive=direct["n_positive"], negative=direct["n_negative"], zero=direct["n_zero"],
                   paired_estimate=direct["mean_difference"], paired_p=direct["p"],
                   paired_p_holm=direct["p_holm"], residual_var=sigma2, intercept_var=tau2,
                   estimate=np.nan, se=np.nan, ci95_low=np.nan, ci95_high=np.nan, wald_p=np.nan,
                   wald_p_holm=np.nan, wald_log10_p=np.nan, status="incomplete_factorial")
        if n == len(REPEATS):
            # Every tested contrast sums to zero: random intercept cancels.
            beta = float(means @ c)
            np.testing.assert_allclose(beta, direct["mean_difference"], rtol=1e-9, atol=1e-10)
            se = np.sqrt(sigma2 * np.dot(c, c) / n)
            if se > 0 and np.ptp(y @ c) > 0:
                logp = np.log(2) + stats.norm.logsf(abs(beta / se))
                row.update(estimate=beta, se=se, ci95_low=beta - 1.96 * se, ci95_high=beta + 1.96 * se,
                           wald_p=np.exp(logp), wald_log10_p=logp / np.log(10),
                           status="boundary_tau_zero" if tau2 == 0 else "ok")
            else:
                row.update(estimate=beta, status="no_contrast_variation")
        rows.append(row)
    for row, p in zip(rows[3:], holm_adjust([d["wald_p"] for d in rows[3:]])):
        row["wald_p_holm"] = p
    for i, row in enumerate(rows):
        lhs, rhs = (("paired_p", "wald_p") if i < 3 else ("paired_p_holm", "wald_p_holm"))
        row["same_005_decision"] = (bool((row[lhs] < .05) == (row[rhs] < .05))
                                     if np.isfinite([row[lhs], row[rhs]]).all() else None)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("panels", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    index = RunIndex(args.inputs, test=False)
    ids = [index.seeds[r][1] for r in REPEATS]
    if len(set(ids)) != len(REPEATS):
        p.error("Missing or repeated input seeds")
    extra = args.panels / "S5_extra"
    rows = []
    for path in ["s5_all_metrics_values.csv", "nonlinear_dynamics/s5_nonlinear_values.csv",
                 "s5_lfp_curve_values.csv"]:
        frame = pd.read_csv(extra / path)
        for key, g in frame.groupby("metric"):
            if key == "rqa_rr":  # target set by construction
                continue
            block = g.pivot(index="repeat", columns="group", values="value")
            if set(block.index) != set(REPEATS) or set(block.columns) != set(GROUPS) or len(g) != 32:
                raise ValueError(f"{key}: expected 32 unique observations")
            rows.extend(dict(source=path, **result) for result in
                        evaluate(key, block.loc[list(REPEATS), list(GROUPS)].to_numpy(), ids))
    all_tests = pd.DataFrame(rows)
    # Do not export machine underflow as an exact zero probability.
    for col in ("wald_p","wald_p_holm"):
        all_tests.loc[all_tests[col] == 0, col] = np.nan
    all_tests.to_csv(args.output, index=False, mode="x")
    print(all_tests.groupby("status").size())
    print(all_tests[(all_tests.metric.isin(["fr_pyr", "fr_int", "psd_theta", "psd_beta",
            "psd_gamma","ppc_int_theta"])) & all_tests.contrast.isin(["myelination", "glial_composition", "interaction"])][
            ["metric","contrast","positive","negative","estimate","paired_p","wald_p","status"]].to_string(index=False))


if __name__ == "__main__":
    main()
