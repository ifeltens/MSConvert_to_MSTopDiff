"""Unit tests for the pure helpers in go_method_comparison.py (synthetic data only;
no .tdReport, GO files or network needed)."""
import numpy as np
import pandas as pd
import pytest

from go_method_comparison import (build_contrasts, contrast_log_ratios,
                                  fold_enrichment_correlation, jaccard_matrix,
                                  significant_term_sets, term_sharing,
                                  proteoform_counts, share_table, term_members,
                                  term_shift_test)


def test_proteoform_counts_counts_distinct_proteoforms_per_gene_and_condition():
    long = pd.DataFrame({
        "ChemicalProteoformId": [1, 2, 2, 3, 4],
        "Condition": ["MCW", "MCW", "Bead", "Bead", "Bead"],
        "Accession": ["H4", "H4", "H4", "P1,P2", "P1"]})

    counts = proteoform_counts(long, ["MCW", "Bead"])

    assert counts.loc["H4"].tolist() == [2, 1]
    assert counts.loc["P1"].tolist() == [0, 2]     # proteoforms 3 and 4
    assert counts.loc["P2"].tolist() == [0, 1]     # shared entry counts towards each
    assert list(counts.columns) == ["MCW", "Bead"]


def test_build_contrasts_pairs_each_bead_condition_with_mcw_and_pools_factors():
    meta = pd.DataFrame({
        "Condition": ["MCW", "MagReSyn 2% TFA", "MagReSyn 10% FA",
                      "Cytiva 2% TFA", "Cytiva 10% FA"],
        "BeadGroup": ["MCW", "MagReSyn", "MagReSyn", "Cytiva", "Cytiva"],
        "XLabel": ["", "2% TFA", "10% FA", "2% TFA", "10% FA"]})

    contrasts = {name: (test, ref) for name, test, ref in build_contrasts(meta)}

    assert contrasts["MagReSyn 2% TFA vs MCW"] == (["MagReSyn 2% TFA"], ["MCW"])
    assert contrasts["MagReSyn vs Cytiva"] == (
        ["MagReSyn 2% TFA", "MagReSyn 10% FA"], ["Cytiva 2% TFA", "Cytiva 10% FA"])
    assert contrasts["TFA vs FA"] == (
        ["MagReSyn 2% TFA", "Cytiva 2% TFA"], ["MagReSyn 10% FA", "Cytiva 10% FA"])
    assert len(contrasts) == 4 + 2


def test_contrast_log_ratios_normalises_by_total_and_drops_absent_genes():
    counts = pd.DataFrame({"A": [8, 0, 2, 0], "B": [2, 2, 6, 0]},
                          index=["G1", "G2", "G3", "ABSENT"])

    ratios = contrast_log_ratios(counts, ["A"], ["B"], "proteoforms", pseudocount=1)

    # totals are 10 in both, so the ratio is (a + 1) / (b + 1)
    assert ratios.index.tolist() == ["G1", "G2", "G3"]
    assert ratios["G1"] == pytest.approx(np.log2(9 / 3))
    assert ratios["G2"] == pytest.approx(np.log2(1 / 3))


def test_contrast_log_ratios_presence_ignores_proteoform_multiplicity():
    counts = pd.DataFrame({"A": [50, 1], "B": [1, 1]}, index=["H4", "G2"])

    ratios = contrast_log_ratios(counts, ["A"], ["B"], "presence", pseudocount=1)

    assert ratios["H4"] == pytest.approx(0.0)
    assert ratios["G2"] == pytest.approx(0.0)


def test_contrast_log_ratios_pools_conditions_by_summing():
    counts = pd.DataFrame({"A1": [1, 1], "A2": [3, 1], "B": [2, 2]}, index=["G1", "G2"])

    ratios = contrast_log_ratios(counts, ["A1", "A2"], ["B"], "proteoforms",
                                 pseudocount=0)

    # pooled test: G1 4/6, G2 2/6; ref: G1 2/4, G2 2/4
    assert ratios["G1"] == pytest.approx(np.log2((4 / 6) / (2 / 4)))


def test_contrast_log_ratios_rejects_an_unknown_weighting():
    counts = pd.DataFrame({"A": [1], "B": [1]}, index=["G1"])

    with pytest.raises(ValueError, match="weighting"):
        contrast_log_ratios(counts, ["A"], ["B"], "spectra", pseudocount=1)


def test_term_members_propagates_and_restricts_to_identified_genes():
    assoc = {"G1": {"GO:CHILD"}, "G2": {"GO:T"}, "G3": {"GO:OTHER"}, "NOTSEEN": {"GO:T"}}
    ancestors = {"GO:CHILD": {"GO:T"}, "GO:T": set(), "GO:OTHER": set()}

    members = term_members(assoc, ancestors, genes={"G1", "G2", "G3"})

    assert members["GO:T"] == frozenset({"G1", "G2"})
    assert members["GO:CHILD"] == frozenset({"G1"})
    assert members["GO:OTHER"] == frozenset({"G3"})


def test_term_shift_test_detects_a_shifted_term_and_skips_small_ones():
    ratios = pd.Series([3.0, 2.5, 2.8, 3.1, 2.9, 0.1, -0.2, 0.0, 0.2, -0.1, 0.05, -0.05],
                       index=[f"G{i}" for i in range(12)])
    members = {"GO:UP": frozenset(f"G{i}" for i in range(5)),
               "GO:TINY": frozenset({"G0", "G1"})}

    out = term_shift_test(ratios, members, min_size=3).set_index("GO")

    assert "GO:TINY" not in out.index
    assert out.loc["GO:UP", "NGenes"] == 5
    assert out.loc["GO:UP", "RankBiserial"] == pytest.approx(1.0)
    assert out.loc["GO:UP", "MedianLog2Ratio"] == pytest.approx(2.9)
    assert out.loc["GO:UP", "P"] < 0.01


def test_term_shift_test_skips_terms_covering_every_gene():
    ratios = pd.Series([1.0, 2.0, 3.0, 4.0], index=["A", "B", "C", "D"])

    out = term_shift_test(ratios, {"GO:ALL": frozenset("ABCD")}, min_size=2)

    assert out.empty


def test_share_table_reports_gene_and_proteoform_percentages():
    counts = pd.DataFrame({"MCW": [6, 1, 1, 0, 2]},
                          index=["H3", "H4", "R1", "R2", "M1"])
    members = {"GO:NUC": frozenset({"H3", "H4"})}

    out = share_table(counts, members, {"GO:NUC": "nucleosome"}).iloc[0]

    assert out["Condition"] == "MCW" and out["Term"] == "nucleosome"
    assert out["pct_genes"] == pytest.approx(50.0)          # 2 of 4 detected genes
    assert out["pct_proteoforms"] == pytest.approx(70.0)    # 7 of 10 proteoforms


def _enrich(rows):
    return pd.DataFrame(rows, columns=["Condition", "GO", "Direction", "FDR",
                                       "FoldEnrichment"])


def test_significant_term_sets_keep_only_enriched_terms_below_alpha():
    enrich = _enrich([("A", "T1", "e", 0.01, 5.0), ("A", "T2", "p", 0.01, 0.2),
                      ("A", "T3", "e", 0.20, 2.0), ("B", "T1", "e", 0.03, 4.0)])

    sets = significant_term_sets(enrich, ["A", "B", "C"])

    assert sets == {"A": {"T1"}, "B": {"T1"}, "C": set()}


def test_jaccard_matrix_is_symmetric_overlap_over_union():
    sets = {"A": {"T1", "T2"}, "B": {"T2", "T3", "T4"}}

    jac = jaccard_matrix(sets, ["A", "B"])

    assert jac.loc["A", "B"] == pytest.approx(0.25)
    assert jac.loc["B", "A"] == pytest.approx(0.25)
    assert jac.loc["A", "A"] == pytest.approx(1.0)


def test_fold_enrichment_correlation_fills_unreported_terms_with_zero():
    enrich = _enrich([("A", "T1", "e", 0.01, 9.0), ("A", "T2", "e", 0.01, 5.0),
                      ("A", "T3", "e", 0.50, 1.0),
                      ("B", "T1", "e", 0.01, 8.0), ("B", "T2", "e", 0.50, 4.0)])

    rho = fold_enrichment_correlation(enrich, ["A", "B"])

    # T3 is not significant anywhere -> excluded; A = (9, 5), B = (8, 4)
    assert rho.loc["A", "B"] == pytest.approx(1.0)


def test_term_sharing_counts_conditions_per_term():
    sets = {"A": {"T1", "T2"}, "B": {"T1"}}

    out = term_sharing(sets, ["A", "B"]).set_index("GO")

    assert out.loc["T1", "NConditions"] == 2
    assert out.loc["T2", "NConditions"] == 1
    assert bool(out.loc["T2", "B"]) is False
