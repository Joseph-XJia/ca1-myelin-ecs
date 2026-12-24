"""Shared S5 repeated-measures contrasts. The independent unit is a repeat.

All four conditions of a repeat share input and network seeds. They are not
four independent observations, nor are cells/time bins extra replicates.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import stats

from s5_inputs import GROUPS, aligned_repeats

# The signed difference is always second minus first. No diagonal contrasts.
CONTRASTS = (
    ("normal_low", "csds_low", "glial_composition_at_low"),
    ("normal_high", "csds_high", "glial_composition_at_high"),
    ("normal_low", "normal_high", "myelination_at_G1"),
    ("csds_low", "csds_high", "myelination_at_G2"),
)
EFFECTS = ("myelination", "glial_composition", "interaction")


def to_matrix(table, key, blocks):
    """Align by (group, repeat); missing metrics are NaN, missing runs are errors."""
    store = table[key]
    aligned_repeats(store, blocks)
    return np.asarray([[store[g][r] for g in GROUPS] for r in blocks], float)


def holm_adjust(pvals):
    """Retain the full planned family size; an untestable pair stays untestable."""
    p = np.asarray(pvals, float)
    idx = np.flatnonzero(np.isfinite(p))
    order = idx[np.argsort(p[idx])]
    out = np.full(p.shape, np.nan)
    out[order] = np.minimum(1.0, np.maximum.accumulate(
        p[order] * (p.size - np.arange(order.size))))
    return out


def _test(diff, blocks):
    """Two-sided one-sample t on within-repeat differences (= paired t)."""
    valid = np.isfinite(diff)
    d = diff[valid]
    n = d.size
    ids = np.asarray(blocks)[valid]
    mean = float(d.mean()) if n else np.nan
    sd = float(d.std(ddof=1)) if n > 1 else np.nan
    row = dict(n=n, repeat_ids=";".join(map(str, ids)), n_positive=int((d > 0).sum()),
               n_negative=int((d < 0).sum()), n_zero=int((d == 0).sum()),
               mean_difference=mean, sd_difference=sd, df=n - 1 if n > 1 else np.nan,
               t=np.nan, p=np.nan, dz=np.nan, partial_eta2=np.nan, p_holm=np.nan)
    if n < 2:
        row["status"] = "insufficient_pairs"
    elif np.all(d == 0):
        # No t statistic exists. Conservatively count this as no evidence,
        # keeping its full place in the Holm family.
        row.update(status="all_zero_no_t", p=1.0)
    elif np.ptp(d) <= 32 * np.finfo(float).eps * np.max(np.abs(d)):
        row["status"] = "constant_difference_no_t"
    else:
        t = float(mean / (sd / np.sqrt(n)))
        row.update(status="ok", t=t, p=float(2 * stats.t.sf(abs(t), n - 1)),
                   dz=float(mean / sd), partial_eta2=t ** 2 / (t ** 2 + n - 1))
    return row


def analyse(mat, blocks):
    """Three 1-df within-repeat effects, then four simple effects per outcome.

    The factorial tests use complete 2x2 blocks. Each simple comparison uses
    its own finite pairs, not two independently filtered columns. True zeros
    (including both-silent pairs) stay in denominators and direction counts.
    """
    mat = np.asarray(mat, float)
    if mat.shape != (len(blocks), 4) or len(set(blocks)) != len(blocks):
        raise ValueError("Expected a repeat x GROUPS matrix with distinct repeat IDs")
    if np.isinf(mat).any():
        raise ValueError("Infinite measurements are invalid; use NaN for undefined values")
    values = dict(zip(GROUPS, mat.T))
    g1 = values["normal_high"] - values["normal_low"]
    g2 = values["csds_high"] - values["csds_low"]
    low = values["csds_low"] - values["normal_low"]
    high = values["csds_high"] - values["normal_high"]
    effects = dict(myelination=_test((g1 + g2) / 2, blocks),
                   glial_composition=_test((low + high) / 2, blocks),
                   interaction=_test(g2 - g1, blocks))
    pairs = [_test(values[b] - values[a], blocks) for a, b, _ in CONTRASTS]
    adj = holm_adjust([pair["p"] for pair in pairs])
    for pair, p in zip(pairs, adj):
        pair["p_holm"] = p
    return dict(effects=effects, pairs=pairs, p_adj=adj, blocks=list(blocks), matrix=mat)


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_results(stub, results, metadata=None):
    """One row per outcome, seven auditable contrasts, and all keyed raw values."""
    if not results:
        raise ValueError("No S5 outcomes selected")
    summaries, contrasts, values = [], [], []
    for key, res in results.items():
        mat, blocks = res["matrix"], res["blocks"]
        summary = {"metric": key, **(metadata or {}).get(key, {}),
                   "n_complete_blocks": res["effects"]["myelination"]["n"]}
        for j, g in enumerate(GROUPS):
            col = mat[:, j]
            finite = col[np.isfinite(col)]
            summary[f"{g}_n"] = finite.size
            summary[f"{g}_mean"] = np.mean(finite) if finite.size else np.nan
            summary[f"{g}_sd"] = np.std(finite, ddof=1) if finite.size > 1 else np.nan
            for r, v in zip(blocks, col):
                values.append(dict(metric=key, group=g, repeat=r, value=v))
        for name, row in res["effects"].items():
            summary[f"p_{name}"] = row["p"]
            summary[f"partial_eta2_{name}"] = row["partial_eta2"]
            contrasts.append(dict(metric=key, family="factorial", contrast=name,
                                  first="", second="", **row))
        for (a, b, name), row in zip(CONTRASTS, res["pairs"]):
            summary[f"p_holm_{name}"] = row["p_holm"]
            contrasts.append(dict(metric=key, family="paired_holm4", contrast=name,
                                  first=a, second=b, **row))
        summaries.append(summary)
        print(f"{key}: complete blocks={summary['n_complete_blocks']}/{len(blocks)}, "
              f"pair n={[p['n'] for p in res['pairs']]}, "
              f"Holm(4)={res['p_adj']}")
    for suffix, rows in (("stats", summaries), ("contrasts", contrasts), ("values", values)):
        _write_csv(Path(f"{stub}_{suffix}.csv"), rows)
