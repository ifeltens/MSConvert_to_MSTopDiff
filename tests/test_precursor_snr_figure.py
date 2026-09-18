"""Unit tests for the data-shaping helpers behind fig_precursor_snr_proteoforms
(synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

from precursor_snr_figure import (consistent_movers, fold_change_shares,
                                  ratio_matrix, short_label)


def test_fold_change_shares_split_at_two_fold():
    log2 = pd.Series([2.0, 1.5, 0.5, 0.0, -0.9, -1.1, -3.0, np.nan])

    shares = fold_change_shares(log2)

    assert shares["gain"] == pytest.approx(2 / 7)
    assert shares["within"] == pytest.approx(3 / 7)
    assert shares["loss"] == pytest.approx(2 / 7)


def test_ratio_matrix_is_proteoform_by_condition():
    rows = []
    for pf, bead_a, bead_b in [(1, 40.0, 5.0), (2, 10.0, None)]:
        rows.append((pf, "MCW", 100 + pf, 1e8, 10.0, 10.0))
        rows.append((pf, "BeadA", 200 + pf, 1e8, 10.0, bead_a))
        if bead_b is not None:
            rows.append((pf, "BeadB", 300 + pf, 1e8, 10.0, bead_b))
    matched = pd.DataFrame(rows, columns=["ChemicalProteoformId", "Condition",
                                          "ObsIndex", "ApexIntensity", "ApexSNR",
                                          "VendorSNR"])

    wide = ratio_matrix(matched, ["BeadA", "BeadB"], "Log2VendorSNR")

    assert wide.columns.tolist() == ["BeadA", "BeadB"]
    assert wide.loc[1, "BeadA"] == pytest.approx(2.0)
    assert wide.loc[1, "BeadB"] == pytest.approx(-1.0)
    assert np.isnan(wide.loc[2, "BeadB"])


def test_ratio_matrix_merges_proteoforms_that_share_one_ms1_signal():
    # proteoforms 1 and 2 are the same MCW observation (e.g. two IDs of one mass);
    # 1 was identified in BeadA only and 2 in BeadB only -> ONE row with both values
    matched = pd.DataFrame(
        [(1, "MCW", 100, 1e8, 10.0, 10.0), (2, "MCW", 100, 1e8, 10.0, 10.0),
         (1, "BeadA", 200, 1e8, 10.0, 40.0), (2, "BeadB", 300, 1e8, 10.0, 5.0)],
        columns=["ChemicalProteoformId", "Condition", "ObsIndex", "ApexIntensity",
                 "ApexSNR", "VendorSNR"])

    wide = ratio_matrix(matched, ["BeadA", "BeadB"], "Log2VendorSNR")

    assert wide.index.tolist() == [1]
    assert wide.loc[1, "BeadA"] == pytest.approx(2.0)
    assert wide.loc[1, "BeadB"] == pytest.approx(-1.0)


def test_consistent_movers_require_enough_conditions_and_rank_by_median():
    wide = pd.DataFrame({"A": [1.0, -2.0, 3.0], "B": [2.0, -1.0, np.nan],
                         "C": [3.0, -3.0, np.nan]}, index=[10, 20, 30])

    movers = consistent_movers(wide, min_conditions=2)

    assert movers.index.tolist() == [10, 20]            # 30 seen in only 1
    assert movers.loc[10, "median_log2"] == pytest.approx(2.0)
    assert movers.loc[10, "n_up"] == 3 and movers.loc[20, "n_up"] == 0
    assert bool(movers.loc[10, "all_up"]) and bool(movers.loc[20, "all_down"])


def test_short_label_keeps_first_name_and_appends_mass():
    label = short_label("ATP synthase subunit e, mitochondrial,ATP5ME alt name", 7928.3)

    assert label == "ATP synthase subunit e (7.9 kDa)"


def test_short_label_truncates_long_names_and_handles_missing():
    long = short_label("A" * 80, 10000.0, max_chars=20)

    assert long == "A" * 19 + "… (10.0 kDa)"
    assert short_label(None, 5000.0) == "unannotated (5.0 kDa)"
