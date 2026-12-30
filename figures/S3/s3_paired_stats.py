"""One analysis for the S3 text and panels. No simulation or writes to the input tree.

Server: s3_paired_stats.py <figsrc/s3_c06> <new output directory>
The input is the existing merged table, checked against the 272 production records.
"""
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import stats


PRODUCTION = Path(os.environ.get("S3_PRODUCTION", os.environ.get(
    "S3_SRC", Path(__file__).resolve().parents[2] / "results/ca1-only-soma-20-terminal0-v1/production/static/baseline")))
CSV_NAME = "neuron_specific_myelin_complete_summary.MERGED_final.csv"
WRAPS = {"p": (2, 3, 4, 5, 6, 8, 10, 12, 14, 16), "i": tuple(range(2, 9))}
CONNECTIONS = {"p_p": "P-P", "p_i": "P-I", "i_p": "I-P", "i_i": "I-I"}
SUCCESS = "synaptic_transmission_success"
LAYER = "myelin_layers"
CV = "conduction_velocity"
AMP = "single_psp_amplitude"
WAVEFORMS = ("psp_variability_index", "psp_total_energy", "rise_time", "decay_time",
             "max_dv_dt", "half_width", "psp_time_to_peak")
# (unit, excitatory panel, inhibitory panel); half-width is discussed, not plotted.
METRICS = {
    CV: ("m/s", "Fig3b", "Fig3c"),
    "terminal_ap_peak": ("mV", "Fig3d", "Fig3e"),
    AMP: ("mV", "Fig3h", "Fig3i"),
    "psp_variability_index_gated": ("1", "SuppFig3a", "SuppFig3f"),
    "psp_total_energy_gated": ("mV²·ms", "SuppFig3b", "SuppFig3g"),
    "rise_time_gated": ("ms", "SuppFig3c", "SuppFig3h"),
    "decay_time_gated": ("ms", "SuppFig3d", "SuppFig3i"),
    "max_dv_dt_gated": ("mV/ms", "SuppFig3e", "SuppFig3j"),
    "half_width_gated": ("ms", "", ""),
    "psp_time_to_peak_gated": ("ms", "", ""),
    "ap_safety_factor": ("1", "", ""),
}


def read_production(src):
    """Fail closed on a stale merged table, foreign batch, duplicate or missing repeat."""
    merged = Path(src) / "merged" / "myelin_wraps_gradient"
    df = pd.read_csv(merged / CSV_NAME, low_memory=False, float_precision="round_trip")
    fields = ["pre_type", "post_type", "conn_abbrev", LAYER, "repeat", "repeat_index", SUCCESS,
              "ap_propagation_success", "cv_measured_ok", "psp_present", CV, "terminal_ap_peak",
              AMP, "ap_safety_factor", *WAVEFORMS]
    rows = {}
    for k in range(8):
        prod = PRODUCTION / f"prod_r{k}"
        if not (Path(src) / prod.name).samefile(prod):
            raise ValueError(f"Not the final S3 batch: {prod.name}")
        for code in CONNECTIONS:
            for layer in WRAPS[code[0]]:
                rel = Path(f"layer_{layer}_{code}") / f"repeat_{k + 1}"
                folder = prod / "myelin_wraps_gradient" / rel
                pkl = folder / "metrics.pkl"
                with pkl.open("rb") as f:
                    data = pickle.load(f)
                if (data["conn_abbrev"], data[LAYER], data["repeat_index"], data["repeat"]) != (code, layer, k, k + 1):
                    raise ValueError(f"Metadata mismatch: {pkl}")
                if not (merged / rel / "signals_minimal.npz").samefile(folder / "signals_minimal.npz"):
                    raise ValueError(f"Unverified trace: {rel}")
                rows[str(pkl.relative_to(PRODUCTION))] = {col: data.get(col) for col in fields}
    expected = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    actual = df.set_index("_source_file", verify_integrity=True)[fields].sort_index()
    pd.testing.assert_frame_equal(actual, expected, check_names=False, check_dtype=False,
                                  rtol=1e-13, atol=1e-15)
    if len(df) != 272 or df.duplicated(["conn_abbrev", LAYER, "repeat"]).any():
        raise ValueError("Expected 34 distinct conditions × repeats 1–8")
    return df


def prepare_metrics(frame):
    """Never replace missing shape metrics or valid tiny inhibitory amplitudes with zero."""
    df = frame.copy()
    for flag in (SUCCESS, "psp_present", "cv_measured_ok"):
        if df[flag].isna().any() or not df[flag].isin([True, False]).all():
            raise ValueError(f"Missing or invalid {flag}")
        df[flag] = df[flag].astype(bool)
    for col in (CV, "terminal_ap_peak", AMP, "ap_safety_factor", *WAVEFORMS):
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    # The extractor stores 0.0 when there was no measurable conduction velocity.
    df[CV] = df[CV].where(df.cv_measured_ok & df[CV].gt(0))
    df[AMP] = df[AMP].where(df[SUCCESS], 0.0)
    gate = df.psp_present & df[AMP].abs().gt(0.1)
    for col in WAVEFORMS:
        df[col + "_gated"] = df[col].where(gate)
    return df


def myminus_layer(group):
    """Use *all* repeat IDs to choose MY−, before any metric-specific exclusions."""
    counts = group.groupby(LAYER)["repeat"].nunique()
    complete = counts.eq(group["repeat"].nunique()) & group.groupby(LAYER)[SUCCESS].all()
    if not complete.any():
        raise ValueError("No wrap level with complete transmission in all repeats")
    return int(complete[complete].index.min())


def paired_test(delta):
    """MY+ minus MY− on complete pairs only; no p-value for untestable data."""
    result = dict(shapiro_w=np.nan, shapiro_p=np.nan, test_name="not tested", statistic=np.nan,
                  df=np.nan, p=np.nan, note="")
    if len(delta) < 3:
        result["note"] = "fewer than 3 complete pairs"
        return result
    if not np.any(delta):
        result["note"] = "all differences zero"
        return result
    if np.ptp(delta) > 0:
        result["shapiro_w"], result["shapiro_p"] = stats.shapiro(delta)
    if result["shapiro_p"] > 0.05:
        t, p = stats.ttest_1samp(delta, 0.0, alternative="two-sided")
        result.update(test_name="paired t", statistic=t, df=len(delta) - 1, p=p)
    elif np.count_nonzero(delta) >= 3:
        # SciPy 1.15: exact for the 8 untied, nonzero differences in both IPSP comparisons.
        w, p = stats.wilcoxon(delta, zero_method="wilcox", alternative="two-sided", method="auto")
        result.update(test_name="Wilcoxon signed-rank", statistic=w, p=p)
    else:
        result["note"] = "fewer than 3 nonzero signed ranks"
    return result


def compare(group, metric, lo=None):
    """Keep group sizes separate from the count of repeat-matched pairs.  lo: lower level other than MY−."""
    lo, hi = lo or myminus_layer(group), int(group[LAYER].max())
    if lo == hi:
        raise ValueError("MY− and MY+ are the same level")
    wide = group.pivot(index="repeat", columns=LAYER, values=metric)[[lo, hi]].sort_index()
    a, b = wide[lo].dropna(), wide[hi].dropna()
    delta = (wide[hi] - wide[lo]).dropna()
    return dict(myminus_layer=lo, myplus_layer=hi, n_minus=len(a), mean_minus=a.mean(), sem_minus=a.sem(),
                n_plus=len(b), mean_plus=b.mean(), sem_plus=b.sem(), n_pairs=len(delta),
                paired_ids=";".join(map(str, delta.index)), n_nonzero=int(np.count_nonzero(delta)),
                mean_difference=delta.mean(), sem_difference=delta.sem(),
                fold_plus_over_minus=b.mean() / a.mean() if len(delta) >= 3 and a.mean() != 0 else np.nan,
                **paired_test(delta.to_numpy()))


def trend_rows(group, metric):
    valid = group.dropna(subset=[metric, LAYER])
    if metric.endswith("_gated"):
        # SuppFig3f–j: keep the L2 singleton in the group table, not in a plotted
        # trend or a fictitious MY− comparison at L3.
        valid = valid[valid.groupby(LAYER)[metric].transform("size").ge(2)]
    return valid


def rho(group, metric):
    # Midranks for ties, e.g. all failed P-P/P-I PSP amplitudes. No independence test.
    if group[LAYER].nunique() < 2 or group[metric].nunique() < 2:
        return np.nan
    return group[LAYER].rank().corr(group[metric].rank())


def describe_trend(group, metric, success_only=True):
    valid = group.dropna(subset=[metric, LAYER])
    view = trend_rows(group, metric)
    fit = view[view[SUCCESS]] if success_only else view
    slope, intercept = (np.polyfit(fit[LAYER], fit[metric], 1) if fit[LAYER].nunique() >= 3
                        else (np.nan, np.nan))
    return dict(n=len(view), n_repeats=view["repeat"].nunique(), wraps=";".join(map(str, sorted(view[LAYER].unique()))),
                rho=rho(view, metric), n_all_valid=len(valid), rho_all_valid=rho(valid, metric),
                ols_n=len(fit), ols_min_layer=fit[LAYER].min(), ols_max_layer=fit[LAYER].max(),
                ols_slope=slope, ols_intercept=intercept)


def export_tables(raw, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = prepare_metrics(raw)
    for col in WAVEFORMS:
        gated = col + "_gated"
        if gated in raw:
            np.testing.assert_allclose(data[gated], raw[gated], equal_nan=True)
    trials = data[["conn_abbrev", LAYER, "repeat", SUCCESS, "ap_propagation_success",
                   "cv_measured_ok", "psp_present", *METRICS, "_source_file"]].copy()
    trials["cv_raw"], trials["amplitude_raw"] = raw[CV], raw[AMP]
    trials.to_csv(out / "s3_repeat_values.csv", index=False)
    comparisons, correlations, layers, rates = [], [], [], []
    for code, label in CONNECTIONS.items():
        group = data[data.conn_abbrev == code]
        for layer, g in group.groupby(LAYER):
            k, n = int(g[SUCCESS].sum()), len(g)
            ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
            rates.append(dict(connection=label, layer=layer, n=n, success=k, success_rate=k/n,
                              wilson_low=ci.low, wilson_high=ci.high, ap_failed=int((~g.ap_propagation_success).sum()),
                              release_failed=int((g.ap_propagation_success & ~g[SUCCESS]).sum())))
        for metric, (unit, exc, inh) in METRICS.items():
            key = dict(connection=label, panel=exc if code[0] == "p" else inh, metric=metric, unit=unit)
            paired, trend = compare(group, metric), describe_trend(group, metric)
            comparisons.append({**key, **paired, "rho": trend["rho"], "rho_n": trend["n"]})
            correlations.append({**key, **trend})
            for layer, values in group.groupby(LAYER)[metric]:
                layers.append(dict(**key, layer=layer, n_total=len(values), n=values.count(),
                                   mean=values.mean(), sem=values.sem()))
    for name, rows in (("paired", comparisons), ("correlations", correlations),
                       ("by_layer", layers), ("success", rates)):
        pd.DataFrame(rows).to_csv(out / f"s3_{name}.csv", index=False)
    # Supp Fig 3f-j: lowest level at which all eight inhibitory PSPs pass the 0.1 mV gate, against 8 wraps.
    rows = []
    for code in ("i_p", "i_i"):
        group = data[data.conn_abbrev == code]
        gated = group[group["max_dv_dt_gated"].notna()].groupby(LAYER)["repeat"].nunique()
        lo = int(gated[gated == group["repeat"].nunique()].index.min())
        rows += [dict(connection=CONNECTIONS[code], panel=METRICS[m][2], metric=m, unit=METRICS[m][0], **compare(group, m, lo))
                 for m in METRICS if m.endswith("_gated")]
    pd.DataFrame(rows).to_csv(out / "s3_paired_inhibitory_waveform.csv", index=False)
    (out / "README.txt").write_text(
        f"S3: {PRODUCTION}; 34 conditions × 8 repeats, checked against metrics.pkl and trace links.\n"
        "s3_paired.csv: MY− = lowest wrap level with 8/8 transmission; MY+ = highest. "
        "Means/SEMs use each group's finite values. Differences are MY+ minus MY− by repeat ID.\n"
        "Two-sided, unadjusted: Shapiro–Wilk on differences, paired t if p > 0.05, otherwise Wilcoxon "
        "signed-rank (exact for both IPSP amplitudes). Blank p means no test; blank SEM means n < 2.\n"
        "s3_correlations.csv: pooled Spearman rho is descriptive. n counts observations, not independent repeats. "
        "OLS uses transmitting trials within the plotted range, no inferential p or band.\n"
        "s3_by_layer.csv and s3_repeat_values.csv: only finite measured CV > 0; failed transmission = 0 for amplitude, "
        "not for shape. Gate: psp_present and |single PSP| > 0.1 mV. IPSP dV/dt is the signed minimum.\n"
        "Inhibitory waveform comparisons use the first level with all eight gated observations. "
        "Trends exclude singleton levels; use the exported valid counts for this batch.\n"
        "s3_success.csv: proportions and Wilson 95% limits. Fig3f traces: mean ± SD across 8 repeats, "
        "not single trials; other continuous panels use mean ± SEM.\n", encoding="utf-8")
    print(f"Validated {len(raw)} records; {len(comparisons)} comparisons, {len(layers)} groups -> {out}")


if __name__ == "__main__":
    export_tables(read_production(Path(sys.argv[1])), Path(sys.argv[2]))
