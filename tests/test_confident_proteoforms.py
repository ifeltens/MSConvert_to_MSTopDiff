"""Tests for the proteoform + protein-level FDR filter in
proteoform_physiochemical_props.py (synthetic in-memory .tdReport tables, plus a
check against the TDViewer export when the real data are present)."""
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from proteoform_physiochemical_props import DB, load_confident_proteoform_ids

TDVIEWER_EXPORT = Path(DB).parent / "tdreport_proteoform_table.csv"

PROTEOFORM, PROTEIN = 1, 3


def make_report(hits, confidence, proteoform_entries):
    """hits: (HitId, ChemicalProteoformId); confidence: (HitId, level, q);
    proteoform_entries: (ChemicalProteoformId, EntryId)."""
    con = sqlite3.connect(":memory:")
    con.executescript("""
        CREATE TABLE Hit (Id integer, ChemicalProteoformId integer);
        CREATE TABLE GlobalQualitativeConfidence (HitId integer, AggregationLevel integer,
                                                  GlobalQvalue float);
        CREATE TABLE BiologicalProteoform (ChemicalProteoformId integer, IsoformId integer);
        CREATE TABLE Isoform (Id integer, EntryId integer);
    """)
    con.executemany("INSERT INTO Hit VALUES (?, ?)", hits)
    con.executemany("INSERT INTO GlobalQualitativeConfidence VALUES (?, ?, ?)", confidence)
    for iso_id, (cp, entry) in enumerate(proteoform_entries, start=1):
        con.execute("INSERT INTO BiologicalProteoform VALUES (?, ?)", (cp, iso_id))
        con.execute("INSERT INTO Isoform VALUES (?, ?)", (iso_id, entry))
    return con


def test_keeps_proteoform_passing_proteoform_and_protein_fdr():
    con = make_report(hits=[(1, 10)],
                      confidence=[(1, PROTEOFORM, 0.001), (1, PROTEIN, 0.001)],
                      proteoform_entries=[(10, 100)])

    assert load_confident_proteoform_ids(con) == {10}


def test_drops_proteoform_failing_proteoform_fdr():
    con = make_report(hits=[(1, 10)],
                      confidence=[(1, PROTEOFORM, 0.02), (1, PROTEIN, 0.001)],
                      proteoform_entries=[(10, 100)])

    assert load_confident_proteoform_ids(con) == set()


def test_drops_proteoform_whose_protein_fails_protein_fdr():
    con = make_report(hits=[(1, 10)],
                      confidence=[(1, PROTEOFORM, 0.001), (1, PROTEIN, 0.05)],
                      proteoform_entries=[(10, 100)])

    assert load_confident_proteoform_ids(con) == set()


def test_protein_confidence_carried_by_another_proteoforms_hit_counts():
    # entry 100's protein-level q sits on proteoform 11's hit; proteoform 10
    # belongs to the same entry and so inherits the passing protein.
    con = make_report(hits=[(1, 10), (2, 11)],
                      confidence=[(1, PROTEOFORM, 0.001),
                                  (2, PROTEOFORM, 0.001), (2, PROTEIN, 0.001)],
                      proteoform_entries=[(10, 100), (11, 100)])

    assert load_confident_proteoform_ids(con) == {10, 11}


def test_ambiguous_proteoform_kept_when_any_entry_passes():
    con = make_report(hits=[(1, 10), (2, 20)],
                      confidence=[(1, PROTEOFORM, 0.001), (1, PROTEIN, 0.5),
                                  (2, PROTEOFORM, 0.001), (2, PROTEIN, 0.001)],
                      proteoform_entries=[(10, 100), (10, 200), (20, 200)])

    assert load_confident_proteoform_ids(con) == {10, 20}


@pytest.mark.skipif(not (Path(DB).exists() and TDVIEWER_EXPORT.exists()),
                    reason="needs the .tdReport and the TDViewer proteoform export")
def test_matches_tdviewer_proteoform_export():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        ids = load_confident_proteoform_ids(con)
        # export rows are keyed by the proteoform-level confidence ExternalId
        rows = pd.read_sql_query(
            "SELECT g.ExternalId, h.ChemicalProteoformId FROM GlobalQualitativeConfidence g "
            "JOIN Hit h ON h.Id = g.HitId WHERE g.AggregationLevel = 1", con)
    finally:
        con.close()
    export = pd.read_csv(TDVIEWER_EXPORT)
    expected = set(rows.loc[rows["ExternalId"].isin(export["ID"]), "ChemicalProteoformId"])

    assert ids == expected
