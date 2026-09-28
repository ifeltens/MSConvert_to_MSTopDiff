"""
bead_comparison.py

How do the bead-based cleanup preparations compare with ONE ANOTHER on precursor
signal (companion to precursor_snr.py, which compares each of them with MCW)?

Two questions, each with a test AND an effect size, because with hundreds of
paired proteoforms a difference can be highly significant yet small:

  1. Do the eight bead preparations differ at all?
     Friedman test across the preparations on the proteoforms measured in EVERY
     one of them (complete cases), with Kendall's W as the effect size -- the
     agreement between proteoforms on how the preparations rank (0 = none,
     1 = every proteoform ranks them identically). Mean rank per preparation is
     reported alongside.
  2. Which preparations differ, and by how much?
     Every pair of preparations, paired per proteoform over the proteoforms
     identified in both: median fold, IQR, fraction of proteoforms higher in the
     second preparation, two-sided Wilcoxon signed-rank (BH-corrected within a
     metric) and the matched-pairs rank-biserial correlation r -- the paired
     analogue of Cliff's delta used in physiochemical_stats.py: the proportion of
     paired differences favouring one preparation minus the proportion favouring
     the other, weighted by rank.

Both are run for the instrument S/N (the primary metric of precursor_snr.py) and
the apex MS1 intensity.

Caveat: one LC-MS run per preparation, so a difference between two preparations
is confounded with run-to-run variation; differences of tens of percent should
be read with that in mind, whereas several-fold differences are unlikely to be
injection noise.

Input : results/tables/precursor_snr_matched.csv   (run precursor_snr.py first)
Outputs:
  precursor_snr_bead_friedman.csv   one row per metric: n, k, chi2, p, Kendall's W
  precursor_snr_bead_ranks.csv      per metric x preparation: mean rank, median
  precursor_snr_bead_pairwise.csv   per metric x pair: paired summary + effect size

Run:  conda run -n tdms python src/identification/bead_comparison.py
"""
from __future__ import annotations
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from precursor_snr import REFERENCE, adjust_valid_pvalues, paired_log2_ratios
from precursor_snr_figure import bead_conditions, load_matched
from proteoform_physiochemical_props import TABLES_DIR

# Metrics compared: matched-table column, paired log2-ratio column, label.
METRICS = [("VendorSNR", "Log2VendorSNR", "instrument S/N"),
           ("ApexIntensity", "Log2Intensity", "apex MS1 intensity")]
# The preparation the console report is centred on (the manuscript's preferred one).
FOCUS = "MagReSyn 0.5% TFA"
MIN_PAIRS_FOR_TEST = 3


def effect_magnitude(r: float) -> str:
    """Cohen's conventions for a correlation-type effect size."""
    a = abs(r)
    if np.isnan(a):
        return "n/a"
    if a < 0.1:
        return "negligible"
    if a < 0.3:
        return "small"
    if a < 0.5:
        return "medium"
    return "large"


def rank_biserial(diffs: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation of paired differences:
    (sum of ranks of positive diffs - sum of ranks of negative diffs) / total,
    ranks taken over |diff| of the non-zero differences. +1 = every pair higher,
    -1 = every pair lower, 0 = no tendency. NaN without non-zero differences."""
    d = np.asarray(diffs, float)
    d = d[np.isfinite(d) & (d != 0)]
    if d.size == 0:
        return float("nan")
    ranks = stats.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def kendalls_w(values: pd.DataFrame) -> float:
    """Kendall's coefficient of concordance for a blocks x conditions table
    (rows = proteoforms, columns = preparations), tie-corrected."""
    n, k = values.shape
    ranks = values.rank(axis=1)
    rank_sums = ranks.sum(axis=0).to_numpy()
    s = float(((rank_sums - rank_sums.mean()) ** 2).sum())
    # tie correction: sum over rows of sum(t^3 - t) for each group of t ties
    ties = 0.0
    for _, row in ranks.iterrows():
        counts = row.value_counts().to_numpy()
        ties += float((counts ** 3 - counts).sum())
    denominator = n ** 2 * (k ** 3 - k) - n * ties
    return 12.0 * s / denominator if denominator > 0 else float("nan")


def friedman_with_effect_size(values: pd.DataFrame) -> dict:
    """Friedman test across the columns of a complete blocks x conditions table,
    with Kendall's W."""
    chi2, p = stats.friedmanchisquare(*[values[c] for c in values.columns])
    w = kendalls_w(values)
    return dict(n=int(values.shape[0]), k=int(values.shape[1]),
                friedman_chi2=float(chi2), p=float(p), kendalls_w=float(w),
                w_magnitude=effect_magnitude(w))


def complete_cases(matched: pd.DataFrame, conditions: list[str],
                   column: str) -> pd.DataFrame:
    """Proteoform x condition table of `column`, restricted to proteoforms with a
    positive, finite value in EVERY condition."""
    wide = (matched[matched["Condition"].isin(conditions)]
            .pivot_table(index="ChemicalProteoformId", columns="Condition",
                         values=column, aggfunc="first")
            .reindex(columns=conditions))
    wide = wide.where(wide > 0)
    return wide.dropna()


def paired_effect(log2_ratios: np.ndarray) -> dict:
    """Paired summary of log2(B / A) ratios: n, median fold with IQR, fraction of
    proteoforms higher in B, Wilcoxon p and the rank-biserial effect size."""
    v = np.asarray(log2_ratios, float)
    v = v[np.isfinite(v)]
    p = float("nan")
    if v.size >= MIN_PAIRS_FOR_TEST and np.any(v != 0):
        p = float(stats.wilcoxon(v).pvalue)
    q25, med, q75 = (np.percentile(v, [25, 50, 75]) if v.size
                     else (float("nan"),) * 3)
    r = rank_biserial(v)
    return dict(n=int(v.size), median_fold=float(2.0 ** med),
                q25_fold=float(2.0 ** q25), q75_fold=float(2.0 ** q75),
                frac_higher=float(np.mean(v > 0)) if v.size else float("nan"),
                wilcoxon_p=p, rank_biserial=r, r_magnitude=effect_magnitude(r))


def pairwise_table(matched: pd.DataFrame, conditions: list[str]) -> pd.DataFrame:
    """Every pair (A, B) once, per metric, as log2(B / A). BH across the pairs of
    one metric."""
    rows = []
    for _, ratio_col, label in METRICS:
        recs = []
        for a, b in combinations(conditions, 2):
            pairs = paired_log2_ratios(matched, a, b)
            recs.append(dict(Metric=label, A=a, B=b,
                             **paired_effect(pairs[ratio_col].to_numpy())))
        # a pair with too few proteoforms is NaN: BH the tested ones only
        p_adj = adjust_valid_pvalues([rec["wilcoxon_p"] for rec in recs])
        rows += [{**rec, "wilcoxon_p_BH": float(q)} for rec, q in zip(recs, p_adj)]
    return pd.DataFrame(rows)


def friedman_tables(matched: pd.DataFrame,
                    conditions: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per metric, one row per metric x preparation with mean rank)."""
    tests, ranks = [], []
    for column, _, label in METRICS:
        wide = complete_cases(matched, conditions, column)
        tests.append(dict(Metric=label, **friedman_with_effect_size(wide)))
        mean_rank = wide.rank(axis=1).mean()
        for cond in conditions:
            ranks.append(dict(Metric=label, Condition=cond,
                              mean_rank=float(mean_rank[cond]),
                              median=float(wide[cond].median()), n=len(wide)))
    return pd.DataFrame(tests), pd.DataFrame(ranks)


def relative_to(pairwise: pd.DataFrame, focus: str) -> pd.DataFrame:
    """The pairs involving `focus`, every one expressed as other / focus."""
    sub = pairwise[(pairwise["A"] == focus) | (pairwise["B"] == focus)].copy()
    flip = sub["B"] == focus                  # stored as focus / other: invert
    q25, q75 = sub["q25_fold"].copy(), sub["q75_fold"].copy()
    sub.loc[flip, "median_fold"] = 1.0 / sub.loc[flip, "median_fold"]
    sub.loc[flip, "q25_fold"] = 1.0 / q75[flip]
    sub.loc[flip, "q75_fold"] = 1.0 / q25[flip]
    sub.loc[flip, "frac_higher"] = 1.0 - sub.loc[flip, "frac_higher"]
    sub.loc[flip, "rank_biserial"] = -sub.loc[flip, "rank_biserial"]
    sub["Other"] = np.where(flip, sub["A"], sub["B"])
    return sub


def main() -> None:
    matched, _, _, _ = load_matched()
    conditions = list(bead_conditions())
    if REFERENCE in conditions or FOCUS not in conditions:
        raise SystemExit(f"Bead conditions {conditions} must exclude {REFERENCE} "
                         f"and include {FOCUS}")

    tests, ranks = friedman_tables(matched, conditions)
    pairwise = pairwise_table(matched, conditions)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tests.to_csv(TABLES_DIR / "precursor_snr_bead_friedman.csv", index=False)
    ranks.round(4).to_csv(TABLES_DIR / "precursor_snr_bead_ranks.csv", index=False)
    pairwise.to_csv(TABLES_DIR / "precursor_snr_bead_pairwise.csv", index=False)

    pd.set_option("display.width", 220)
    print("Friedman test across the bead preparations (complete cases):\n")
    show = tests.copy()
    show["p"] = show["p"].map(lambda v: f"{v:.2e}")
    print(show.round(3).to_string(index=False))
    print("\nMean rank per preparation (higher = higher value):\n")
    print(ranks.pivot(index="Condition", columns="Metric", values="mean_rank")
          .reindex(conditions).round(2).to_string())
    print(f"\nPairwise, relative to {FOCUS} (fold = other / {FOCUS}):\n")
    focus = relative_to(pairwise, FOCUS)
    focus["wilcoxon_p_BH"] = focus["wilcoxon_p_BH"].map(lambda v: f"{v:.2e}")
    cols = ["Metric", "Other", "n", "median_fold", "q25_fold", "q75_fold",
            "frac_higher", "rank_biserial", "r_magnitude", "wilcoxon_p_BH"]
    print(focus[cols].round(2).to_string(index=False))
    print("\nWrote: precursor_snr_bead_friedman.csv, precursor_snr_bead_ranks.csv, "
          "precursor_snr_bead_pairwise.csv")


if __name__ == "__main__":
    main()
