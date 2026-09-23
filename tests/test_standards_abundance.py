"""Unit tests for the charge-trimming and per-condition summary helpers in
standards_abundance.py (synthetic data only; no ProteoQuant output needed)."""
import numpy as np
import pandas as pd
import pytest

from standards_abundance import (KEEP_CHARGES, build_long, check_complete,
                                 collapse_charges, condition_label, summarize)

MYO, TRYP = "Myo_noM", "Tryp_disulfides"


def make_charges(rows):
    """rows: (file, description, charge_state, xic_area, passed_filter)."""
    return pd.DataFrame(rows, columns=["file", "description", "charge_state",
                                       "xic_area", "passed_filter"])


def make_design(rows):
    """rows: (File, Cleanup, Analyte, Myoglobin_ng, Trypsinogen_ng, Replicate)."""
    return pd.DataFrame(rows, columns=["File", "Cleanup", "Analyte",
                                       "Myoglobin_ng", "Trypsinogen_ng", "Replicate"])


# --- collapse_charges ---------------------------------------------------------

def test_sums_only_charges_inside_the_kept_range():
    # z13 is below the myoglobin range (z14-z27) and must not contribute
    charges = make_charges([
        ("a.raw", MYO, 13, 100.0, True),
        ("a.raw", MYO, 14, 20.0, True),
        ("a.raw", MYO, 15, 5.0, True),
    ])

    out = collapse_charges(charges, MYO)

    assert out.loc[0, "abundance"] == 25.0
    assert out.loc[0, "n_charge_states"] == 2


def test_sums_only_charges_that_passed_the_fit():
    charges = make_charges([
        ("a.raw", MYO, 14, 20.0, True),
        ("a.raw", MYO, 15, 999.0, False),   # failed the envelope fit
    ])

    out = collapse_charges(charges, MYO)

    assert out.loc[0, "abundance"] == 20.0
    assert out.loc[0, "n_charge_states"] == 1


def test_run_with_no_passing_charge_is_kept_at_zero_not_dropped():
    charges = make_charges([
        ("a.raw", MYO, 14, 50.0, False),
        ("a.raw", MYO, 15, 60.0, False),
    ])

    out = collapse_charges(charges, MYO)

    assert list(out["file"]) == ["a.raw"]
    assert out.loc[0, "abundance"] == 0
    assert out.loc[0, "n_charge_states"] == 0


def test_other_proteoforms_do_not_leak_into_the_sum():
    charges = make_charges([
        ("a.raw", MYO, 14, 20.0, True),
        ("a.raw", TRYP, 14, 700.0, True),   # same charge, different proteoform
    ])

    assert collapse_charges(charges, MYO).loc[0, "abundance"] == 20.0
    assert collapse_charges(charges, TRYP).loc[0, "abundance"] == 700.0


def test_kept_ranges_are_the_documented_ones():
    assert min(KEEP_CHARGES[MYO]) == 14 and max(KEEP_CHARGES[MYO]) == 27
    assert min(KEEP_CHARGES[TRYP]) == 12 and max(KEEP_CHARGES[TRYP]) == 17


def test_does_not_mutate_its_input():
    charges = make_charges([("a.raw", MYO, 14, 20.0, True)])
    before = charges.copy()

    collapse_charges(charges, MYO)

    pd.testing.assert_frame_equal(charges, before)


# --- condition_label ----------------------------------------------------------

@pytest.mark.parametrize("analyte, myo, tryp, col, expected", [
    ("Myoglobin", 400, 0, "Myoglobin_ng", "400 ng alone"),
    ("Trypsinogen", 0, 600, "Trypsinogen_ng", "600 ng alone"),
    ("Myoglobin + Trypsinogen", 400, 600, "Myoglobin_ng", "400 ng in mix"),
    ("Myoglobin + Trypsinogen", 400, 600, "Trypsinogen_ng", "600 ng in mix"),
])
def test_condition_label_reads_the_load_of_the_protein_in_question(
        analyte, myo, tryp, col, expected):
    row = pd.Series({"Analyte": analyte, "Myoglobin_ng": myo, "Trypsinogen_ng": tryp})

    assert condition_label(row, col) == expected


# --- build_long ---------------------------------------------------------------

def test_mixture_acquisition_contributes_a_row_for_each_protein():
    charges = make_charges([
        ("mix.raw", MYO, 14, 10.0, True),
        ("mix.raw", TRYP, 12, 20.0, True),
    ])
    design = make_design([("mix.raw", "MCW", "Myoglobin + Trypsinogen", 400, 600, 1)])

    out = build_long(charges, design)

    assert sorted(out["Protein"]) == ["Myoglobin", "Trypsinogen"]
    assert set(out["Condition"]) == {"400 ng in mix", "600 ng in mix"}


def test_protein_that_was_not_loaded_is_excluded():
    charges = make_charges([
        ("myo.raw", MYO, 14, 10.0, True),
        ("myo.raw", TRYP, 12, 99.0, True),
    ])
    design = make_design([("myo.raw", "MCW", "Myoglobin", 400, 0, 1)])

    out = build_long(charges, design)

    assert list(out["Protein"]) == ["Myoglobin"]


def test_acquisition_absent_from_the_design_is_dropped():
    charges = make_charges([
        ("kept.raw", MYO, 14, 10.0, True),
        ("extra.raw", MYO, 14, 10.0, True),
    ])
    design = make_design([("kept.raw", "MCW", "Myoglobin", 400, 0, 1)])

    out = build_long(charges, design)

    assert list(out["file"]) == ["kept.raw"]


# --- check_complete -----------------------------------------------------------

def test_complete_join_passes_the_check():
    charges = make_charges([
        ("mix.raw", MYO, 14, 10.0, True),
        ("mix.raw", TRYP, 12, 20.0, True),
        ("myo.raw", MYO, 14, 10.0, True),
    ])
    design = make_design([
        ("mix.raw", "MCW", "Myoglobin + Trypsinogen", 400, 600, 1),
        ("myo.raw", "MCW", "Myoglobin", 400, 0, 1),
    ])

    check_complete(build_long(charges, design), design)


def test_design_run_missing_from_proteoquant_stops_the_run():
    charges = make_charges([("myo.raw", MYO, 14, 10.0, True)])
    design = make_design([
        ("myo.raw", "MCW", "Myoglobin", 400, 0, 1),
        ("lost.raw", "MCW", "Myoglobin", 400, 0, 2),
    ])

    with pytest.raises(SystemExit, match="expected 2"):
        check_complete(build_long(charges, design), design)


# --- summarize ----------------------------------------------------------------

def _long(abundances, n_charge_states=None):
    n = len(abundances)
    n_charge_states = n_charge_states or [len(KEEP_CHARGES[MYO])] * n
    return pd.DataFrame({
        "description": [MYO] * n,
        "Protein": ["Myoglobin"] * n,
        "Condition": ["400 ng alone"] * n,
        "Cleanup": ["MCW"] * n,
        "abundance": abundances,
        "n_charge_states": n_charge_states,
    })


def test_counts_unfitted_runs_and_keeps_them_in_the_median():
    out = summarize(_long([0.0, 10.0, 20.0, 30.0]))

    assert out.loc[0, "n"] == 4
    assert out.loc[0, "n_no_fit"] == 1
    assert out.loc[0, "median_area"] == 15.0   # median over all four, zero included


def test_fold_spread_ignores_unfitted_runs():
    out = summarize(_long([0.0, 10.0, 20.0, 40.0]))

    assert out.loc[0, "fold_spread"] == pytest.approx(4.0)


def test_fold_spread_is_nan_when_nothing_fitted():
    out = summarize(_long([0.0, 0.0]))

    assert np.isnan(out.loc[0, "fold_spread"])
    assert out.loc[0, "n_no_fit"] == 2


def test_charge_completeness_is_relative_to_the_kept_range():
    n_kept = len(KEEP_CHARGES[MYO])
    out = summarize(_long([10.0, 20.0], n_charge_states=[n_kept, n_kept // 2]))

    expected = (n_kept + n_kept // 2) / (n_kept * 2)
    assert out.loc[0, "charge_completeness"] == pytest.approx(expected)
