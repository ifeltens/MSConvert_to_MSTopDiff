"""
identification_table.py

Manuscript Table 1: proteins and proteoforms identified per cleanup condition,
read from the ProSightPD .tdReport.

Decisions (shared with the other identification scripts):
  - proteoform identity = ChemicalProteoformId
  - confident           = 1% global FDR at the proteoform and protein levels
                          (load_confident_proteoform_ids; the set TDViewer lists)
  - identified in a run = the confident proteoform has an FDR-passing PrSM
                          (q <= 0.01) in that run
  - search              = ResultSet the PrSM came from (annotated proteoform or
                          subsequence)

Columns:
  Proteins                    distinct protein accessions of the row's proteoforms
                              (entries passing protein-level FDR)
  UniqueProteoforms           distinct proteoforms identified by either search
  AnnotatedProteoforms        identified by the annotated-proteoform search
  SubsequenceProteoforms      identified by the subsequence search (overlaps
                              AnnotatedProteoforms)
  SubsequenceOnlyProteoforms  identified by the subsequence search only, so
                              Annotated + SubsequenceOnly = Unique in every row
The last row ("Total unique") counts distinct entries across all conditions.

Output: results/tables/table1_identifications.csv

Run:  conda run -n tdms python src/identification/identification_table.py
"""
from __future__ import annotations
import sqlite3

import pandas as pd

from proteoform_physiochemical_props import (DB, DESIGN, PRSM_QVALUE_MAX, TABLES_DIR,
                                             load_confident_proteoform_ids,
                                             load_passing_protein_entries)

ANNOTATED, SUBSEQUENCE = "annotated", "subsequence"
TOTAL = "Total unique"

# Table 1 rows, top to bottom: (Cleanup, Resuspension) as in experimental_design.csv.
TABLE_CONDITIONS = [
    ("MCW",               "5% ACN, 0.1% FA"),
    ("Cytiva Carboxyl",   "10% FA"),
    ("Cytiva Carboxyl",   "20% FA"),
    ("Cytiva Carboxyl",   "0.5% TFA"),
    ("Cytiva Carboxyl",   "2% TFA"),
    ("MagReSyn Hydroxyl", "10% FA"),
    ("MagReSyn Hydroxyl", "20% FA"),
    ("MagReSyn Hydroxyl", "0.5% TFA"),
    ("MagReSyn Hydroxyl", "2% TFA"),
]
# Cleanup names as printed in Table 1.
CLEANUP_LABELS = {"Cytiva Carboxyl": "Cytiva"}

COUNT_COLUMNS = ["Proteins", "UniqueProteoforms", "AnnotatedProteoforms",
                 "SubsequenceProteoforms", "SubsequenceOnlyProteoforms"]


def load_conditions(con: sqlite3.Connection) -> pd.DataFrame:
    """One row per (condition, included data file), in Table 1 order.
    Returns: Condition, CleanupMethod, RecoveryBuffer, DataFileId."""
    design = pd.read_csv(DESIGN)
    design = design[design["Include"].astype(str).str.strip().str.upper().eq("TRUE")]
    files = pd.read_sql_query("SELECT Id AS DataFileId, Name FROM DataFile", con)
    design = design.merge(files, on="Name", how="left")

    rows = []
    for cleanup, resus in TABLE_CONDITIONS:
        match = design[(design["Cleanup"] == cleanup) & (design["Resuspension"] == resus)]
        if match.empty or match["DataFileId"].isna().any():
            raise SystemExit(f"No included .tdReport data file for: {cleanup} / {resus}")
        label = CLEANUP_LABELS.get(cleanup, cleanup)
        for file_id in match["DataFileId"].astype(int):
            rows.append({"Condition": f"{label} {resus}", "CleanupMethod": label,
                         "RecoveryBuffer": resus, "DataFileId": file_id})
    return pd.DataFrame(rows)


def search_of(result_set_name: str) -> str:
    """Map a ProSightPD ResultSet name to ANNOTATED or SUBSEQUENCE."""
    name = result_set_name.lower()
    if "subsequence" in name:
        return SUBSEQUENCE
    if "annotated" in name:
        return ANNOTATED
    raise SystemExit(f"Unrecognised ProSightPD result set: {result_set_name!r}")


def load_identifications(con: sqlite3.Connection, file_ids: list[int]) -> pd.DataFrame:
    """One row per (confident proteoform, data file, search) with a passing PrSM.
    Returns: ChemicalProteoformId, DataFileId, Search."""
    placeholders = ",".join("?" for _ in file_ids)
    q = f"""
        SELECT DISTINCT h.ChemicalProteoformId, h.DataFileId, rs.Name AS ResultSet
        FROM Hit h
        JOIN ResultSet rs ON rs.Id = h.ResultSetId
        JOIN GlobalQualitativeConfidence g
          ON g.HitId = h.Id AND g.AggregationLevel = 0
        WHERE g.GlobalQvalue <= ?
          AND h.DataFileId IN ({placeholders})
    """
    hits = pd.read_sql_query(q, con, params=[PRSM_QVALUE_MAX, *file_ids])
    hits = hits[hits["ChemicalProteoformId"].isin(load_confident_proteoform_ids(con))]
    hits = hits.assign(Search=hits["ResultSet"].map(search_of))
    return hits[["ChemicalProteoformId", "DataFileId", "Search"]].drop_duplicates()


def load_protein_accessions(con: sqlite3.Connection) -> pd.DataFrame:
    """Protein accessions of each proteoform, restricted to entries that pass
    protein-level FDR. Returns: ChemicalProteoformId, Accession."""
    q = """
        SELECT DISTINCT bp.ChemicalProteoformId, e.Id AS EntryId,
                        e.AccessionNumber AS Accession
        FROM BiologicalProteoform bp
        JOIN Isoform iso ON iso.Id = bp.IsoformId
        JOIN Entry e     ON e.Id = iso.EntryId
    """
    acc = pd.read_sql_query(q, con)
    acc = acc[acc["EntryId"].isin(load_passing_protein_entries(con))]
    return acc[["ChemicalProteoformId", "Accession"]].drop_duplicates()


def summarize(ident: pd.DataFrame, accessions: pd.DataFrame) -> dict:
    """Table 1 counts for one set of identifications."""
    proteoforms = set(ident["ChemicalProteoformId"])
    annotated = set(ident.loc[ident["Search"] == ANNOTATED, "ChemicalProteoformId"])
    subsequence = set(ident.loc[ident["Search"] == SUBSEQUENCE, "ChemicalProteoformId"])
    proteins = accessions.loc[accessions["ChemicalProteoformId"].isin(proteoforms), "Accession"]
    return {"Proteins": proteins.nunique(),
            "UniqueProteoforms": len(proteoforms),
            "AnnotatedProteoforms": len(annotated),
            "SubsequenceProteoforms": len(subsequence),
            "SubsequenceOnlyProteoforms": len(subsequence - annotated)}


def count_identifications(ident: pd.DataFrame, accessions: pd.DataFrame,
                          conditions: pd.DataFrame) -> pd.DataFrame:
    """One row per condition (in `conditions` order) plus a total row of distinct
    entries across all conditions."""
    ident = ident.merge(conditions[["Condition", "DataFileId"]], on="DataFileId")
    labels = (conditions.drop(columns="DataFileId").drop_duplicates("Condition")
              .set_index("Condition"))

    rows = [{"Condition": cond, **summarize(ident[ident["Condition"] == cond], accessions)}
            for cond in labels.index]
    rows.append({"Condition": TOTAL, **summarize(ident, accessions)})

    out = pd.DataFrame(rows).set_index("Condition").join(labels).reset_index()
    return out[["Condition", *labels.columns, *COUNT_COLUMNS]]


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"Database not found: {DB}")
    if not DESIGN.exists():
        raise SystemExit(f"Design file not found: {DESIGN}")

    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        conditions = load_conditions(con)
        ident = load_identifications(con, conditions["DataFileId"].tolist())
        accessions = load_protein_accessions(con)
    finally:
        con.close()

    table = count_identifications(ident, accessions, conditions)
    is_total = table["Condition"].eq(TOTAL)
    table = table.assign(CleanupMethod=table["CleanupMethod"].mask(is_total, TOTAL),
                         RecoveryBuffer=table["RecoveryBuffer"].mask(is_total, ""))
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "table1_identifications.csv", index=False)

    print(table.drop(columns="Condition").to_string(index=False))
    print("\nWrote: table1_identifications.csv")


if __name__ == "__main__":
    main()
