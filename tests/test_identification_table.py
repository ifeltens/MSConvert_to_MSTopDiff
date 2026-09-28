"""Tests for the Table 1 identification counts in identification_table.py
(synthetic identifications; no .tdReport needed)."""
import pandas as pd

from identification_table import ANNOTATED, SUBSEQUENCE, count_identifications

CONDITIONS = pd.DataFrame({"Condition": ["A", "B"], "DataFileId": [1, 2]})


def make_ident(rows):
    return pd.DataFrame(rows, columns=["ChemicalProteoformId", "DataFileId", "Search"])


def make_accessions(rows):
    return pd.DataFrame(rows, columns=["ChemicalProteoformId", "Accession"])


def test_counts_proteoforms_per_search_and_unique():
    ident = make_ident([(10, 1, ANNOTATED), (10, 1, SUBSEQUENCE),
                        (11, 1, SUBSEQUENCE), (12, 1, ANNOTATED)])
    acc = make_accessions([(10, "P1"), (11, "P1"), (12, "P2")])

    row = count_identifications(ident, acc, CONDITIONS).set_index("Condition").loc["A"]

    assert row["UniqueProteoforms"] == 3
    assert row["AnnotatedProteoforms"] == 2
    assert row["SubsequenceProteoforms"] == 2
    assert row["SubsequenceOnlyProteoforms"] == 1
    assert row["Proteins"] == 2


def test_annotated_plus_subsequence_only_equals_unique():
    ident = make_ident([(10, 1, ANNOTATED), (10, 1, SUBSEQUENCE), (11, 1, SUBSEQUENCE)])
    acc = make_accessions([(10, "P1"), (11, "P2")])

    row = count_identifications(ident, acc, CONDITIONS).set_index("Condition").loc["A"]

    assert row["AnnotatedProteoforms"] + row["SubsequenceOnlyProteoforms"] == row["UniqueProteoforms"]


def test_total_row_counts_distinct_entries_across_conditions():
    ident = make_ident([(10, 1, ANNOTATED), (10, 2, ANNOTATED), (11, 2, SUBSEQUENCE)])
    acc = make_accessions([(10, "P1"), (11, "P2")])

    out = count_identifications(ident, acc, CONDITIONS).set_index("Condition")

    assert out.loc["B", "UniqueProteoforms"] == 2
    assert out.loc["Total unique", "UniqueProteoforms"] == 2
    assert out.loc["Total unique", "Proteins"] == 2
    assert out.index.tolist() == ["A", "B", "Total unique"]


def test_subsequence_only_is_judged_within_each_row():
    # proteoform 10: annotated search in file 1, subsequence search in file 2.
    # In B it was found only by the subsequence search; across the dataset it
    # was also found by the annotated search, so the total row does not count it.
    ident = make_ident([(10, 1, ANNOTATED), (10, 2, SUBSEQUENCE)])
    acc = make_accessions([(10, "P1")])

    out = count_identifications(ident, acc, CONDITIONS).set_index("Condition")

    assert out.loc["B", "SubsequenceOnlyProteoforms"] == 1
    assert out.loc["Total unique", "SubsequenceOnlyProteoforms"] == 0
    for row in ["A", "B", "Total unique"]:
        assert (out.loc[row, "AnnotatedProteoforms"] + out.loc[row, "SubsequenceOnlyProteoforms"]
                == out.loc[row, "UniqueProteoforms"])


def test_condition_without_identifications_reports_zero():
    ident = make_ident([(10, 1, ANNOTATED)])
    acc = make_accessions([(10, "P1")])

    out = count_identifications(ident, acc, CONDITIONS).set_index("Condition")

    counts = ["Proteins", "UniqueProteoforms", "AnnotatedProteoforms",
              "SubsequenceProteoforms", "SubsequenceOnlyProteoforms"]
    assert out.loc["B", counts].sum() == 0
