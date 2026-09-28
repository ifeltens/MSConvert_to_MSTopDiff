"""Unit tests for the effect-size and permutation helpers in
standards_cleanup_test.py (synthetic data only; no ProteoQuant output needed)."""
import numpy as np
import pandas as pd
import pytest

from standards_cleanup_test import (ARMS, cleanup_effects, contrast_arms,
                                    delta_and_separation,
                                    global_permutation_test, permutation_nulls,
                                    preparation_set)

MYO, TRYP = "Myo_noM", "Tryp_disulfides"


# --- delta_and_separation -----------------------------------------------------

def test_delta_is_plus_one_when_b_wholly_exceeds_a():
    a = np.array([[1.0, 2.0, 3.0, 4.0]])
    b = np.array([[5.0, 6.0, 7.0, 8.0]])

    delta, sep = delta_and_separation(a, b)

    assert delta[0] == pytest.approx(1.0)
    assert bool(sep[0]) is True


def test_delta_is_minus_one_when_a_wholly_exceeds_b():
    a = np.array([[5.0, 6.0, 7.0, 8.0]])
    b = np.array([[1.0, 2.0, 3.0, 4.0]])

    delta, sep = delta_and_separation(a, b)

    assert delta[0] == pytest.approx(-1.0)
    assert bool(sep[0]) is True   # separation is direction-agnostic


def test_interleaved_arms_give_a_modest_delta_and_no_separation():
    a = np.array([[1.0, 3.0, 5.0, 7.0]])
    b = np.array([[2.0, 4.0, 6.0, 8.0]])

    delta, sep = delta_and_separation(a, b)

    # b wins 10 of the 16 pairwise comparisons and loses 6
    assert delta[0] == pytest.approx((10 - 6) / 16)
    assert bool(sep[0]) is False


def test_one_overlapping_value_defeats_separation():
    a = np.array([[1.0, 2.0, 3.0, 9.0]])
    b = np.array([[5.0, 6.0, 7.0, 8.0]])

    delta, sep = delta_and_separation(a, b)

    assert bool(sep[0]) is False
    assert delta[0] == pytest.approx((12 - 4) / 16)


def test_evaluates_many_permutations_independently():
    a = np.array([[1.0, 2.0], [9.0, 8.0]])
    b = np.array([[3.0, 4.0], [1.0, 2.0]])

    delta, sep = delta_and_separation(a, b)

    assert list(np.round(delta, 6)) == [1.0, -1.0]
    assert list(sep) == [True, True]


# --- preparation_set ----------------------------------------------------------

def test_both_proteins_of_a_mixture_share_one_preparation_set():
    row = pd.Series({"Analyte": "Myoglobin + Trypsinogen",
                     "Myoglobin_ng": 400, "Trypsinogen_ng": 600})

    assert preparation_set(row) == "mix 400:600"


def test_single_protein_sets_are_named_by_analyte_and_load():
    myo = pd.Series({"Analyte": "Myoglobin", "Myoglobin_ng": 400, "Trypsinogen_ng": 0})
    tryp = pd.Series({"Analyte": "Trypsinogen", "Myoglobin_ng": 0, "Trypsinogen_ng": 600})

    assert preparation_set(myo) == "Myoglobin 400 ng"
    assert preparation_set(tryp) == "Trypsinogen 600 ng"


def test_the_two_mixtures_are_different_preparation_sets():
    a = pd.Series({"Analyte": "Myoglobin + Trypsinogen",
                   "Myoglobin_ng": 400, "Trypsinogen_ng": 600})
    b = pd.Series({"Analyte": "Myoglobin + Trypsinogen",
                   "Myoglobin_ng": 600, "Trypsinogen_ng": 400})

    assert preparation_set(a) != preparation_set(b)


# --- contrast_arms / cleanup_effects -----------------------------------------

def _long(rows):
    """rows: (file, description, Protein, Condition, Cleanup, abundance, prep_set)."""
    return pd.DataFrame(rows, columns=["file", "description", "Protein", "Condition",
                                       "Cleanup", "abundance", "prep_set"])


def _balanced(desc, protein, cond, prep, mcw, mag):
    rows = []
    for i, v in enumerate(mcw):
        rows.append((f"{prep}_mcw{i}.raw", desc, protein, cond, ARMS[0], v, prep))
    for i, v in enumerate(mag):
        rows.append((f"{prep}_mag{i}.raw", desc, protein, cond, ARMS[1], v, prep))
    return rows


def test_contrast_needs_both_arms_present():
    long = _long([("a.raw", MYO, "Myoglobin", "400 ng alone", ARMS[0], 1.0, "s")])

    assert contrast_arms(long) == []


def test_effects_report_direction_and_fold_relative_to_mcw():
    long = _long(_balanced(MYO, "Myoglobin", "400 ng alone", "s",
                           mcw=[1.0, 1.0, 1.0, 1.0], mag=[10.0, 10.0, 10.0, 10.0]))

    out = cleanup_effects(contrast_arms(long))

    assert out.loc[0, "fold_MagReSyn_over_MCW"] == pytest.approx(10.0)
    assert out.loc[0, "cliffs_delta"] == pytest.approx(1.0)
    assert out.loc[0, "favors"] == "MagReSyn"
    assert bool(out.loc[0, "complete_separation"]) is True


def test_a_tied_contrast_favors_neither_cleanup():
    long = _long(_balanced(MYO, "Myoglobin", "400 ng alone", "s",
                           mcw=[1.0, 2.0, 3.0, 4.0], mag=[1.0, 2.0, 3.0, 4.0]))

    out = cleanup_effects(contrast_arms(long))

    assert out.loc[0, "cliffs_delta"] == 0
    assert out.loc[0, "favors"] == "neither"


def test_effects_carry_no_p_value_column():
    long = _long(_balanced(MYO, "Myoglobin", "400 ng alone", "s",
                           mcw=[1.0, 2.0, 3.0, 4.0], mag=[5.0, 6.0, 7.0, 8.0]))

    out = cleanup_effects(contrast_arms(long))

    assert not [c for c in out.columns if "p_" in c or c == "p"]


# --- global_permutation_test --------------------------------------------------

def test_reports_the_observed_separations_and_a_calibrated_null():
    long = _long(
        _balanced(MYO, "Myoglobin", "400 ng alone", "s1",
                  mcw=[1.0, 2.0, 3.0, 4.0], mag=[10.0, 20.0, 30.0, 40.0])
        + _balanced(TRYP, "Trypsinogen", "400 ng alone", "s2",
                    mcw=[1.0, 2.0, 3.0, 4.0], mag=[1.5, 2.5, 3.5, 4.5])
    )

    out = global_permutation_test(contrast_arms(long), n_perm=2000, seed=0)

    assert out["n_contrasts"] == 2
    assert out["n_complete_separations"] == 1          # only the first separates
    # 2/70 per contrast, so ~0.057 expected across two independent contrasts
    assert out["expected_separations_under_null"] == pytest.approx(0.057, abs=0.04)
    assert 0 < out["p_n_separations"] <= 1


def test_p_value_never_falls_below_the_monte_carlo_floor():
    long = _long(_balanced(MYO, "Myoglobin", "400 ng alone", "s",
                           mcw=[1.0, 2.0, 3.0, 4.0], mag=[100.0, 200.0, 300.0, 400.0]))

    out = global_permutation_test(contrast_arms(long), n_perm=500, seed=0)

    assert out["p_n_separations"] >= 1 / (500 + 1)


def _two_protein_rows(prep_myo, prep_tryp):
    """Two contrasts, each separating completely: MCW low, MagReSyn high."""
    rows = []
    for i in range(8):
        arm = ARMS[0] if i < 4 else ARMS[1]
        myo, tryp = (1.0 + i, 10.0 + i) if i < 4 else (100.0 + i, 1000.0 + i)
        rows.append((f"{prep_myo}_{i}.raw", MYO, "Myoglobin", "400 ng in mix",
                     arm, myo, prep_myo))
        rows.append((f"{prep_tryp}_{i}.raw", TRYP, "Trypsinogen", "600 ng in mix",
                     arm, tryp, prep_tryp))
    return rows


def test_contrasts_sharing_a_preparation_set_are_permuted_together():
    """Contrasts on the same acquisitions separate together or not at all."""
    contrasts = contrast_arms(_long(_two_protein_rows("mix 400:600", "mix 400:600")))
    assert len(contrasts) == 2

    nulls = permutation_nulls(contrasts, n_perm=5000, seed=0)

    assert sum(nulls["sep"]) == 2
    assert 2 in nulls["null_sep"]          # the null does reach a joint separation
    assert 1 not in nulls["null_sep"]


def test_contrasts_in_different_preparation_sets_are_permuted_independently():
    """Control for the test above."""
    contrasts = contrast_arms(_long(_two_protein_rows("set A", "set B")))

    nulls = permutation_nulls(contrasts, n_perm=5000, seed=0)

    assert 1 in nulls["null_sep"]


def test_contrasts_of_one_set_must_list_the_same_acquisitions():
    rows = [r for r in _two_protein_rows("mix 400:600", "mix 400:600")
            if not (r[1] == TRYP and r[0].endswith("_7.raw"))]
    contrasts = contrast_arms(_long(rows))

    with pytest.raises(ValueError, match="does not share its acquisitions"):
        global_permutation_test(contrasts, n_perm=100, seed=0)


def test_is_reproducible_for_a_fixed_seed():
    long = _long(_balanced(MYO, "Myoglobin", "400 ng alone", "s",
                           mcw=[1.0, 2.0, 3.0, 4.0], mag=[2.5, 3.5, 4.5, 5.5]))
    contrasts = contrast_arms(long)

    first = global_permutation_test(contrasts, n_perm=1000, seed=7)
    second = global_permutation_test(contrasts, n_perm=1000, seed=7)

    assert first == second
