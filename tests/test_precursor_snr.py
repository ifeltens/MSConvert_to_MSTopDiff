"""Unit tests for the hit -> FLASHDeconv MS1-observation matching and paired-ratio
logic in precursor_snr.py (synthetic data only; no .tdReport or FLASHDeconv
output needed)."""
import numpy as np
import pandas as pd
import pytest

from precursor_snr import (ISOTOPE_SPACING, adjust_valid_pvalues, build_summary,
                           match_hits_to_observations, paired_log2_ratios,
                           summarize_paired, vendor_snr_for_matches)
from thermo_noise import ScanPeaks


def make_hits(rows):
    return pd.DataFrame(rows, columns=["ChemicalProteoformId",
                                       "ObservedPrecursorMass", "RtMin", "RtMax"])


def make_observations(rows):
    return pd.DataFrame(rows, columns=["ObsIndex", "MonoisotopicMass",
                                       "RetentionTime", "SumIntensity", "MassSNR"])


def test_matches_observation_within_mass_and_rt_tolerance():
    hits = make_hits([(1, 10000.00, 20.0, 20.1)])
    obs = make_observations([(7, 10000.05, 20.4, 1e8, 50.0)])  # 5 ppm, +0.3 min

    out = match_hits_to_observations(hits, obs)

    assert out.loc[0, "ObsIndex"] == 7
    assert out.loc[0, "ApexSNR"] == 50.0
    assert out.loc[0, "ApexIntensity"] == 1e8
    assert out.loc[0, "IsotopeShift"] == 0


def test_rejects_observation_outside_mass_tolerance():
    hits = make_hits([(1, 10000.00, 20.0, 20.1)])
    obs = make_observations([(7, 10000.30, 20.0, 1e8, 50.0)])  # 30 ppm

    out = match_hits_to_observations(hits, obs)

    assert out.empty


def test_rejects_observation_outside_rt_window():
    hits = make_hits([(1, 10000.00, 20.0, 20.1)])
    obs = make_observations([(7, 10000.00, 21.5, 1e8, 50.0)])

    out = match_hits_to_observations(hits, obs, rt_tol_min=1.0)

    assert out.empty


def test_accepts_one_isotope_shift_and_records_it():
    hits = make_hits([(1, 10000.00, 20.0, 20.1)])
    obs = make_observations([(7, 10000.00 + ISOTOPE_SPACING, 20.0, 1e8, 50.0)])

    out = match_hits_to_observations(hits, obs)

    assert out.loc[0, "ObsIndex"] == 7
    assert out.loc[0, "IsotopeShift"] == 1


def test_rejects_two_isotope_shift_by_default():
    hits = make_hits([(1, 10000.00, 20.0, 20.1)])
    obs = make_observations([(7, 10000.00 + 2 * ISOTOPE_SPACING, 20.0, 1e8, 50.0)])

    out = match_hits_to_observations(hits, obs)

    assert out.empty


def test_picks_apex_observation_across_a_proteoforms_hits():
    hits = make_hits([(1, 10000.00, 20.0, 20.1),
                      (1, 10000.00, 30.0, 30.1)])
    obs = make_observations([(7, 10000.00, 20.0, 1e7, 10.0),
                             (8, 10000.01, 30.0, 1e9, 90.0),    # apex
                             (9, 10000.02, 30.2, 1e8, 40.0)])

    out = match_hits_to_observations(hits, obs)

    assert len(out) == 1
    assert out.loc[0, "ObsIndex"] == 8
    assert out.loc[0, "ApexSNR"] == 90.0


def test_does_not_mutate_inputs():
    hits = make_hits([(1, 10000.00, 20.0, 20.1)])
    obs = make_observations([(7, 10000.00, 20.0, 1e8, 50.0)])
    hits_before, obs_before = hits.copy(), obs.copy()

    match_hits_to_observations(hits, obs)

    pd.testing.assert_frame_equal(hits, hits_before)
    pd.testing.assert_frame_equal(obs, obs_before)


def make_matched(rows):
    return pd.DataFrame(rows, columns=["ChemicalProteoformId", "Condition",
                                       "ObsIndex", "ApexIntensity", "ApexSNR"])


def test_paired_ratios_use_only_proteoforms_matched_in_both_conditions():
    matched = make_matched([(1, "MCW", 10, 1e8, 10.0),
                            (1, "Bead", 20, 2e8, 40.0),
                            (2, "MCW", 11, 1e8, 10.0)])   # no Bead partner

    out = paired_log2_ratios(matched, reference="MCW", condition="Bead")

    assert out["ChemicalProteoformId"].tolist() == [1]
    assert out.loc[0, "Log2SNR"] == pytest.approx(2.0)
    assert out.loc[0, "Log2Intensity"] == pytest.approx(1.0)


def test_paired_ratios_count_a_shared_observation_pair_once():
    # proteoforms 1 and 2 (e.g. positional isomers) resolve to the SAME MS1 signal
    matched = make_matched([(1, "MCW", 10, 1e8, 10.0), (1, "Bead", 20, 2e8, 40.0),
                            (2, "MCW", 10, 1e8, 10.0), (2, "Bead", 20, 2e8, 40.0)])

    out = paired_log2_ratios(matched, reference="MCW", condition="Bead")

    assert len(out) == 1


def test_paired_ratios_include_vendor_snr_when_present():
    matched = make_matched([(1, "MCW", 10, 1e8, 10.0), (1, "Bead", 20, 1e8, 10.0),
                            (2, "MCW", 11, 1e8, 10.0), (2, "Bead", 21, 1e8, 10.0)])
    matched = matched.assign(VendorSNR=[50.0, 200.0, 40.0, -3.0])

    out = paired_log2_ratios(matched, reference="MCW", condition="Bead")

    assert out.loc[0, "Log2VendorSNR"] == pytest.approx(2.0)
    assert np.isnan(out.loc[1, "Log2VendorSNR"])   # non-positive S/N is not a ratio


def test_vendor_snr_reads_the_top_charge_state_peak_of_each_apex_scan():
    matched = pd.DataFrame({"ChemicalProteoformId": [1, 2], "ObsIndex": [7, 8]})
    observations = pd.DataFrame({
        "ObsIndex": [7, 8], "ScanNum": [100, 101],
        "PeakMZs": ["800.0 900.0 ", "700.0 "],
        "PeakIntensities": ["5 9 ", "4 "],
        "PeakCharges": ["10 9 ", "12 "]})
    scans = {100: ScanPeaks(np.array([800.0, 900.0]), np.array([2e5, 6e5]),
                            np.array([1e3, 2e3]), np.array([0.0, 0.0]))}  # 101 missing

    out = vendor_snr_for_matches(matched, observations, scans)

    assert out.tolist()[0] == pytest.approx(300.0)   # z=9 peak at m/z 900: 6e5 / 2e3
    assert np.isnan(out.tolist()[1])


def test_vendor_snr_is_nan_when_flashdeconv_reports_no_peak_list():
    matched = pd.DataFrame({"ChemicalProteoformId": [1], "ObsIndex": [7]})
    observations = pd.DataFrame({"ObsIndex": [7], "ScanNum": [100],
                                 "PeakMZs": [float("nan")],
                                 "PeakIntensities": [float("nan")],
                                 "PeakCharges": [float("nan")]})
    scans = {100: ScanPeaks(np.array([800.0]), np.array([2e5]),
                            np.array([1e3]), np.array([0.0]))}

    out = vendor_snr_for_matches(matched, observations, scans)

    assert np.isnan(out.iloc[0])


def test_summary_reports_median_and_fraction_improved():
    pairs = pd.DataFrame({"Log2SNR": [1.0, 2.0, -1.0, 3.0],
                          "Log2Intensity": [0.0, 0.5, -0.5, 0.1]})

    row = summarize_paired(pairs, "Log2SNR")

    assert row["n"] == 4
    assert row["median_log2"] == pytest.approx(1.5)
    assert row["frac_improved"] == pytest.approx(0.75)
    assert 0.0 <= row["wilcoxon_p"] <= 1.0


def test_adjust_valid_pvalues_leaves_untested_entries_nan():
    out = adjust_valid_pvalues([0.01, float("nan"), 0.02])

    assert out[0] == pytest.approx(0.02)   # BH over the 2 valid p-values only
    assert np.isnan(out[1])
    assert out[2] == pytest.approx(0.02)


def test_build_summary_underpowered_condition_does_not_poison_the_family():
    rows = []
    for pf, (snr_a, snr_b) in enumerate([(20.0, 5.0), (40.0, None), (80.0, None),
                                         (30.0, None)], start=1):
        rows.append((pf, "MCW", 100 + pf, 1e8, 10.0))
        rows.append((pf, "BeadA", 200 + pf, 1e8, snr_a))
        if snr_b is not None:
            rows.append((pf, "BeadB", 300 + pf, 1e8, snr_b))   # only 1 pair
    matched = make_matched(rows)

    summary, _ = build_summary(matched, ["BeadA", "BeadB"], example_ids=set())

    snr = summary[summary["Metric"] == "Log2SNR"].set_index("Condition")
    assert np.isnan(snr.loc["BeadB", "wilcoxon_p_BH"])
    assert np.isfinite(snr.loc["BeadA", "wilcoxon_p_BH"])


def test_build_summary_locates_the_example_protein():
    matched = make_matched([(1, "MCW", 10, 1e8, 10.0), (1, "BeadA", 20, 1e8, 80.0),
                            (2, "MCW", 11, 1e8, 10.0), (2, "BeadA", 21, 1e8, 10.0),
                            (3, "MCW", 12, 1e8, 10.0), (3, "BeadA", 22, 1e8, 5.0)])

    summary, _ = build_summary(matched, ["BeadA"], example_ids={1})

    snr = summary[summary["Metric"] == "Log2SNR"].iloc[0]
    assert snr["ACBP_log2"] == pytest.approx(3.0)
    assert snr["ACBP_percentile"] == pytest.approx(100.0)


def test_summary_of_too_few_pairs_has_nan_p_value():
    pairs = pd.DataFrame({"Log2SNR": [1.0]})

    row = summarize_paired(pairs, "Log2SNR")

    assert row["n"] == 1
    assert np.isnan(row["wilcoxon_p"])


def test_build_summary_example_percentile_survives_a_nan_vendor_snr():
    """Log2VendorSNR keeps NaN by design, and percentileofscore propagates it."""
    rows = [(1, "MCW", 10, 1e8, 10.0, 10.0), (1, "BeadA", 20, 1e8, 10.0, 80.0),
            (2, "MCW", 11, 1e8, 10.0, 10.0), (2, "BeadA", 21, 1e8, 10.0, 10.0),
            (3, "MCW", 12, 1e8, 10.0, 10.0), (3, "BeadA", 22, 1e8, 10.0, 5.0),
            (4, "MCW", 13, 1e8, 10.0, 0.0),  # at baseline -> NaN, not dropped
            (4, "BeadA", 23, 1e8, 10.0, 40.0)]
    matched = pd.DataFrame(rows, columns=["ChemicalProteoformId", "Condition",
                                          "ObsIndex", "ApexIntensity", "ApexSNR",
                                          "VendorSNR"])

    summary, _ = build_summary(matched, ["BeadA"], example_ids={1})

    row = summary[summary["Metric"] == "Log2VendorSNR"].iloc[0]
    assert row["n"] == 3                       # the NaN pair is not counted
    assert row["ACBP_log2"] == pytest.approx(3.0)
    assert row["ACBP_percentile"] == pytest.approx(100.0)
