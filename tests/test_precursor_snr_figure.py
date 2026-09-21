"""Unit tests for the data-shaping helpers behind fig_precursor_snr_proteoforms
(synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from precursor_snr import EXAMPLE_LABEL, SCATTER_CONDITIONS
from precursor_snr_figure import (consistent_movers, draw_driver,
                                  fold_change_shares, merged_example_ids,
                                  ratio_matrix, select_extremes, short_label)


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


def make_movers(medians: dict[int, float]) -> pd.DataFrame:
    return (pd.DataFrame({"median_log2": medians}).rename_axis("pf")
            .sort_values("median_log2", ascending=False))


def test_select_extremes_takes_top_gainers_and_bottom_losers():
    movers = make_movers({1: 3.0, 2: 2.0, 3: 1.0, 4: -1.0, 5: -2.0, 6: -3.0})

    gainers, losers = select_extremes(movers, top_n=2)

    assert gainers == [1, 2]
    assert losers == [5, 6]


def test_select_extremes_never_lists_a_gainer_as_a_loser():
    # a single qualifying proteoform that went UP must not land in the loser block
    gainers, losers = select_extremes(make_movers({7: 1.5}), top_n=15)

    assert gainers == [7]
    assert losers == []


def test_select_extremes_of_nothing_is_empty():
    assert select_extremes(make_movers({}), top_n=15) == ([], [])


def test_merged_example_ids_follow_the_example_into_its_merged_row():
    # example proteoform 2 shares its MCW signal with non-example proteoform 1, so
    # ratio_matrix keys their merged row by 1: that row must still count as example
    matched = pd.DataFrame({"ChemicalProteoformId": [1, 2, 3],
                            "Condition": ["MCW", "MCW", "MCW"],
                            "ObsIndex": [100, 100, 200]})

    assert merged_example_ids(matched, {2}) == {1, 2}
    assert merged_example_ids(matched, {3}) == {3}


def driver_legend_labels(example_ids: set[int]) -> list[str]:
    pairs = pd.DataFrame({"ChemicalProteoformId": [1, 2, 3, 4],
                          "Log2Intensity": [1.0, -1.0, 0.5, -0.5],
                          "Log2VendorSNR": [0.8, -1.2, 0.1, -0.3]})
    fig, ax = plt.subplots()
    draw_driver(ax, {c: pairs for c in SCATTER_CONDITIONS},
                {c: "0.5" for c in SCATTER_CONDITIONS}, example_ids)
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    plt.close(fig)
    return labels


def test_driver_legend_names_the_example_protein_only_when_it_is_marked():
    assert EXAMPLE_LABEL in driver_legend_labels({1})
    assert EXAMPLE_LABEL not in driver_legend_labels(set())


def test_short_label_keeps_first_name_and_appends_mass():
    label = short_label("ATP synthase subunit e, mitochondrial,ATP5ME alt name", 7928.3)

    assert label == "ATP synthase subunit e (7.9 kDa)"


def test_short_label_truncates_long_names_and_handles_missing():
    long = short_label("A" * 80, 10000.0, max_chars=20)

    assert long == "A" * 19 + "… (10.0 kDa)"
    assert short_label(None, 5000.0) == "unannotated (5.0 kDa)"
