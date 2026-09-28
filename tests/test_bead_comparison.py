"""Unit tests for the effect-size and pairing helpers in bead_comparison.py
(synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

from bead_comparison import (complete_cases, friedman_with_effect_size,
                             kendalls_w, paired_effect, pairwise_table,
                             rank_biserial)


def test_rank_biserial_is_plus_one_when_every_pair_increases():
    assert rank_biserial(np.array([0.5, 1.0, 2.0])) == pytest.approx(1.0)


def test_rank_biserial_is_zero_for_symmetric_changes():
    assert rank_biserial(np.array([-2.0, -1.0, 1.0, 2.0])) == pytest.approx(0.0)


def test_rank_biserial_ignores_zero_differences():
    assert rank_biserial(np.array([0.0, 0.0, 1.0])) == pytest.approx(1.0)


def test_rank_biserial_is_nan_without_nonzero_differences():
    assert np.isnan(rank_biserial(np.array([0.0, 0.0])))


def test_kendalls_w_is_one_for_perfectly_consistent_ranking():
    # every proteoform ranks the conditions the same way -> W = 1
    values = pd.DataFrame({"A": [1, 2, 3], "B": [2, 3, 4], "C": [3, 4, 5]})

    assert kendalls_w(values) == pytest.approx(1.0)


def test_kendalls_w_is_low_for_inconsistent_ranking():
    values = pd.DataFrame({"A": [1, 3, 2], "B": [2, 1, 3], "C": [3, 2, 1]})

    assert kendalls_w(values) == pytest.approx(0.0)


def test_friedman_with_effect_size_reports_n_k_chi2_p_w():
    values = pd.DataFrame({"A": [1, 2, 3, 4], "B": [2, 3, 4, 5], "C": [3, 4, 5, 6]})

    row = friedman_with_effect_size(values)

    assert row["n"] == 4 and row["k"] == 3
    assert row["kendalls_w"] == pytest.approx(1.0)
    assert 0.0 < row["p"] < 0.05


def test_complete_cases_keeps_proteoforms_measured_in_every_condition():
    matched = pd.DataFrame({"ChemicalProteoformId": [1, 1, 2, 2, 3],
                            "Condition": ["A", "B", "A", "B", "A"],
                            "VendorSNR": [10.0, 20.0, 5.0, np.nan, 1.0]})

    wide = complete_cases(matched, ["A", "B"], "VendorSNR")

    assert wide.index.tolist() == [1]
    assert wide.columns.tolist() == ["A", "B"]


def test_paired_effect_summarises_a_log2_ratio_vector():
    row = paired_effect(np.array([1.0, 1.0, 2.0, -0.5]))

    assert row["n"] == 4
    assert row["median_fold"] == pytest.approx(2.0)
    assert row["frac_higher"] == pytest.approx(0.75)
    assert 0.0 < row["rank_biserial"] <= 1.0
    assert 0.0 <= row["wilcoxon_p"] <= 1.0


def make_matched(rows):
    return pd.DataFrame(rows, columns=["ChemicalProteoformId", "Condition",
                                       "ObsIndex", "ApexIntensity", "ApexSNR",
                                       "VendorSNR"])


def test_pairwise_table_underpowered_pair_does_not_poison_the_family():
    rows = []
    for pf in range(1, 6):
        rows.append((pf, "A", 10 + pf, 1e8, 10.0, 10.0))
        rows.append((pf, "B", 20 + pf, 2e8, 20.0, 20.0 + pf))
    rows.append((1, "C", 31, 1e8, 15.0, 15.0))          # one pair only
    out = pairwise_table(make_matched(rows), ["A", "B", "C"])

    snr = out[out["Metric"] == "instrument S/N"].set_index(["A", "B"])
    assert snr.loc[("A", "B"), "n"] == 5
    assert np.isfinite(snr.loc[("A", "B"), "wilcoxon_p_BH"])
    assert np.isnan(snr.loc[("A", "C"), "wilcoxon_p_BH"])
