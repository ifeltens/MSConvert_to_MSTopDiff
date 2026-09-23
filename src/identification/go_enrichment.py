"""
go_enrichment.py

Gene Ontology comparison of the PROTEINS recovered by each sample-cleanup method.

Question (reviewer): the bead workflows tolerate SDS, which solubilises
hydrophobic proteins -- does that translate into preferential recovery of
membrane (or other difficult-to-solubilise) proteins?

Approach (protein level; a protein is "recovered" by a condition when any of its
proteoforms has an FDR-confident PrSM there -- the same identification set as
proteoform_physiochemical_props.py, imported so the two agree exactly):

  1. GO enrichment per condition (goatools, Fisher's exact, BH FDR, annotation
     counts propagated up the ontology) against TWO backgrounds:
       database : every protein entry in the .tdReport search database
                  -> what top-down proteomics of this lysate recovers at all
       study    : every protein identified by ANY condition
                  -> what one method recovers preferentially over the others
  2. Focused membrane test. For each condition, the fraction of proteins
     annotated to GO "membrane" (GO:0016020, propagated) and the fraction with
     >=1 UniProt transmembrane segment, plus a few reference compartments.
     Because the per-method protein sets overlap heavily they are not
     independent samples, so each bead condition is tested against MCW on the
     DISCORDANT proteins only (found by exactly one of the two): Fisher's exact
     test of annotation x method, BH-corrected across the bead conditions.

Inputs (git-ignored, under data/go/ -- see data/README.md):
  go-basic.obo, goa_human.gaf   Gene Ontology + GOA human annotations
  uniprot_topology.tsv          UniProt transmembrane counts; fetched from the
                                UniProt REST API on first run, then cached

Outputs:
  go_enrichment_results.csv   significant terms per condition x background
  go_membrane_summary.csv     per-condition annotation fractions + discordant tests
  go_protein_annotations.csv  per-protein flags + per-condition presence
  go_resources.csv            ontology / annotation versions used
  fig_go_enrichment.{pdf,png} cellular-component dot plot + membrane fractions

Run:  conda run -n tdms python src/identification/go_enrichment.py
"""
from __future__ import annotations
import re
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from goatools.anno.gaf_reader import GafReader
from goatools.goea.go_enrichment_ns import GOEnrichmentStudyNS
from goatools.obo_parser import GODag

from physiochemical_stats import bh_adjust
from proteoform_physiochemical_props import (DATA_DIR, DB, TABLES_DIR, load_dataset,
                                             savefig, style_matplotlib)

GO_DIR = DATA_DIR / "go"
OBO = GO_DIR / "go-basic.obo"
GAF = GO_DIR / "goa_human.gaf"
TOPOLOGY_CACHE = GO_DIR / "uniprot_topology.tsv"
UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/accessions"
UNIPROT_BATCH = 200
UNIPROT_TIMEOUT_S = 60
ACCESSION_RE = re.compile(r"^[A-Z0-9]{6,10}$")
UNIPROT_COLUMNS = ["Entry", "Transmembrane"]          # expected in the response
TOPOLOGY_COLUMNS = ["Accession", "NumTransmembrane", "FetchedOn"]

ALPHA = 0.05
REFERENCE = "MCW"
MEMBRANE_TERM = "GO:0016020"
# Cellular-component terms tabulated per condition (GO id, column label).
TARGET_TERMS = [
    (MEMBRANE_TERM, "membrane"),
    ("GO:0005886", "plasma_membrane"),
    ("GO:0005739", "mitochondrion"),
    ("GO:0005634", "nucleus"),
    ("GO:0005829", "cytosol"),
]
# Annotation classes tested bead-vs-MCW on the discordant proteins.
TESTED_CLASSES = ["membrane", "transmembrane"]
DOTPLOT_NAMESPACE = "CC"
DOTPLOT_MAX_TERMS = 15


def protein_sets(long: pd.DataFrame, group_col: str) -> dict[str, set[str]]:
    """Protein accessions recovered per group. A proteoform consistent with
    several database entries (comma-joined accessions) counts towards each."""
    exploded = (long[[group_col, "Accession"]].dropna()
                .assign(Accession=lambda d: d["Accession"].str.split(","))
                .explode("Accession"))
    return {str(group): set(sub["Accession"])
            for group, sub in exploded.groupby(group_col, observed=True)}


def propagate_to_term(assoc: dict[str, set[str]], ancestors: dict[str, set[str]],
                      term: str) -> set[str]:
    """Proteins annotated to `term` directly or through any descendant term."""
    return {protein for protein, terms in assoc.items()
            if any(t == term or term in ancestors.get(t, ()) for t in terms)}


def discordant_fisher(ref: set[str], other: set[str], annotated: set[str]) -> dict:
    """Fisher's exact test of annotation x method over the proteins found by
    exactly one of the two methods (the overlapping proteins carry no
    information about a preference)."""
    ref_only, other_only = ref - other, other - ref
    a, b = len(other_only & annotated), len(other_only - annotated)
    c, d = len(ref_only & annotated), len(ref_only - annotated)
    if (a + b) == 0 or (c + d) == 0:
        odds, p = float("nan"), float("nan")
    else:
        odds, p = stats.fisher_exact([[a, b], [c, d]], alternative="two-sided")
    return dict(other_only=a + b, other_only_annot=a, ref_only=c + d,
                ref_only_annot=c, odds_ratio=float(odds), fisher_p=float(p))


def load_go() -> tuple[GODag, dict, dict[str, set[str]], dict[str, str]]:
    """Ontology, per-namespace associations, merged protein->GO map, versions."""
    for path in (OBO, GAF):
        if not path.exists():
            raise SystemExit(f"GO resource not found: {path} (see data/README.md)")
    godag = GODag(str(OBO), prt=None)
    ns2assoc = GafReader(str(GAF), prt=None).get_ns2assc()
    merged: dict[str, set[str]] = {}
    for assoc in ns2assoc.values():
        for protein, terms in assoc.items():
            merged[protein] = merged.get(protein, set()) | set(terms)
    versions = {"go-basic.obo": header_value(OBO, "data-version:"),
                "goa_human.gaf": header_value(GAF, "!date-generated:")}
    return godag, ns2assoc, merged, versions


def header_value(path: Path, key: str) -> str:
    """First header line of a GO resource starting with `key` (its version stamp)."""
    with open(path, encoding="utf-8") as handle:
        return next((line[len(key):].strip() for line in handle
                     if line.startswith(key)), "unknown")


def load_database_accessions(con: sqlite3.Connection) -> set[str]:
    """Every protein entry carried by the .tdReport search database."""
    rows = con.execute("SELECT DISTINCT AccessionNumber FROM Entry").fetchall()
    return {r[0] for r in rows if r[0]}


def parse_topology(tsv_text: str, fetched_on: str) -> pd.DataFrame:
    """UniProt `accession,ft_transmem` TSV -> Accession, NumTransmembrane,
    FetchedOn. Fails loudly if UniProt changes the response columns."""
    tsv = pd.read_csv(StringIO(tsv_text), sep="\t")
    absent = [c for c in UNIPROT_COLUMNS if c not in tsv.columns]
    if absent:
        raise SystemExit(f"UniProt response is missing column(s) {absent}; "
                         f"got {tsv.columns.tolist()}")
    return pd.DataFrame({
        "Accession": tsv["Entry"],
        "NumTransmembrane": tsv["Transmembrane"].fillna("").str.count("TRANSMEM"),
        "FetchedOn": fetched_on})


def fetch_topology(accessions: set[str]) -> pd.DataFrame:
    """UniProt transmembrane-segment count per accession. Cached on disk with the
    date each row was fetched, since the live API carries no release to pin."""
    cached = (pd.read_csv(TOPOLOGY_CACHE, sep="\t") if TOPOLOGY_CACHE.exists()
              else pd.DataFrame(columns=TOPOLOGY_COLUMNS))
    if "FetchedOn" not in cached.columns:
        cached = cached.assign(FetchedOn="unknown")
    today = date.today().isoformat()
    missing = sorted(accessions - set(cached["Accession"]))
    invalid = [a for a in missing if not ACCESSION_RE.match(a)]
    if invalid:
        raise SystemExit(f"Unexpected accession format, not sent to UniProt: {invalid}")

    frames = [cached]
    for i in range(0, len(missing), UNIPROT_BATCH):
        query = urllib.parse.urlencode({
            "accessions": ",".join(missing[i:i + UNIPROT_BATCH]),
            "fields": "accession,ft_transmem", "format": "tsv"})
        try:
            with urllib.request.urlopen(f"{UNIPROT_URL}?{query}",
                                        timeout=UNIPROT_TIMEOUT_S) as resp:
                tsv_text = resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError) as err:
            raise SystemExit(f"UniProt request failed ({err}); re-run when "
                             f"online or provide {TOPOLOGY_CACHE}") from err
        frames.append(parse_topology(tsv_text, fetched_on=today))

    topology = pd.concat(frames, ignore_index=True).drop_duplicates("Accession")
    # Accessions UniProt returns no entry for (obsolete, merged or demerged) are
    # cached as "no transmembrane segment" -- what the analysis counts them as
    # either way -- so that a later run is not driven back to the network by them.
    unresolved = sorted(set(missing) - set(topology["Accession"]))
    if unresolved:
        shown = ", ".join(unresolved[:5]) + (" ..." if len(unresolved) > 5 else "")
        print(f"UniProt has no entry for {len(unresolved)} of the "
              f"{len(missing)} requested accession(s); cached as 0 "
              f"transmembrane segments: {shown}")
        topology = pd.concat([topology, pd.DataFrame(
            {"Accession": unresolved, "NumTransmembrane": 0, "FetchedOn": today})],
            ignore_index=True)
    if missing:
        GO_DIR.mkdir(parents=True, exist_ok=True)
        topology.to_csv(TOPOLOGY_CACHE, sep="\t", index=False)
    return topology[topology["Accession"].isin(accessions)]


def run_enrichment(study_sets: dict[str, set[str]], population: set[str],
                   background: str, ns2assoc: dict, godag: GODag) -> pd.DataFrame:
    """goatools enrichment of every study set against one population; all tested
    terms are returned (filtering to significant ones happens at write time)."""
    goea = GOEnrichmentStudyNS(sorted(population), ns2assoc, godag,
                               propagate_counts=True, alpha=ALPHA,
                               methods=["fdr_bh"], log=None)
    rows = []
    for condition, study in study_sets.items():
        for r in goea.run_study(sorted(study & population), prt=None):
            if r.study_count == 0:
                continue
            rows.append(dict(
                Condition=condition, Background=background, Namespace=r.NS,
                GO=r.GO, Name=r.name, Direction=r.enrichment, Depth=r.depth,
                StudyCount=r.study_count, StudyN=r.study_n,
                PopCount=r.pop_count, PopN=r.pop_n,
                FoldEnrichment=(r.study_count / r.study_n) / (r.pop_count / r.pop_n),
                P=r.p_uncorrected, FDR=r.p_fdr_bh))
    return pd.DataFrame(rows)


def annotate_proteins(sets: dict[str, set[str]], cond_order: list[str],
                      class_members: dict[str, set[str]]) -> pd.DataFrame:
    """One row per identified protein: annotation flags + per-condition presence."""
    proteins = sorted(set().union(*sets.values()))
    table = pd.DataFrame({"Accession": proteins})
    for label, members in class_members.items():
        table[label] = table["Accession"].isin(members)
    for cond in cond_order:
        table[cond] = table["Accession"].isin(sets[cond]).astype(int)
    return table.assign(NumConditions=table[cond_order].sum(axis=1))


def membrane_summary(sets: dict[str, set[str]], cond_order: list[str],
                     class_members: dict[str, set[str]]) -> pd.DataFrame:
    """Per-condition annotation fractions and the discordant-protein Fisher test
    of each bead condition against the reference (BH within each class)."""
    rows = []
    for cond in cond_order:
        row = dict(Condition=cond, n_proteins=len(sets[cond]))
        for label, members in class_members.items():
            n = len(sets[cond] & members)
            row[f"n_{label}"] = n
            row[f"pct_{label}"] = round(100.0 * n / len(sets[cond]), 2)
        for label in TESTED_CLASSES:
            if cond != REFERENCE:
                test = discordant_fisher(sets[REFERENCE], sets[cond],
                                         class_members[label])
                row.update({f"{label}_{k}": v for k, v in test.items()})
        rows.append(row)
    summary = pd.DataFrame(rows)
    for label in TESTED_CLASSES:
        tested = summary[f"{label}_fisher_p"].notna()
        summary.loc[tested, f"{label}_fisher_p_BH"] = bh_adjust(
            summary.loc[tested, f"{label}_fisher_p"].tolist())
    return summary


def draw_dotplot(ax, enrich: pd.DataFrame, cond_order: list[str]) -> None:
    """Most significant enriched cellular-component terms (database background):
    dot size = fraction of the condition's proteins, colour = log2 fold enrichment
    (every plotted term is far below the FDR threshold, so FDR is uninformative)."""
    sub = enrich[(enrich["Background"] == "database") & (enrich["Direction"] == "e")
                 & (enrich["Namespace"] == DOTPLOT_NAMESPACE) & (enrich["FDR"] < ALPHA)]
    top = sub.groupby("Name")["FDR"].min().nsmallest(DOTPLOT_MAX_TERMS).index.tolist()
    sub = sub[sub["Name"].isin(top)]
    x = sub["Condition"].map({c: i for i, c in enumerate(cond_order)})
    y = sub["Name"].map({t: i for i, t in enumerate(reversed(top))})
    colour = np.log2(sub["FoldEnrichment"])
    sc = ax.scatter(x, y, s=600 * sub["StudyCount"] / sub["StudyN"] + 8, c=colour,
                    cmap="viridis",
                    edgecolors="0.3", linewidths=0.4)
    ax.set_xticks(range(len(cond_order)))
    ax.set_xticklabels(cond_order, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(list(reversed(top)), fontsize=8)
    ax.set_xlim(-0.6, len(cond_order) - 0.4)
    ax.set_ylim(-0.7, len(top) - 0.3)
    ax.grid(color="0.92", lw=0.7)
    ax.set_axisbelow(True)
    ax.set_title("Enriched cellular components vs search database", fontsize=10)
    plt.colorbar(sc, ax=ax, shrink=0.6,
                 label="log$_2$ fold enrichment")


def draw_membrane_bars(ax, summary: pd.DataFrame, meta: pd.DataFrame,
                       database_pct: dict[str, float]) -> None:
    """% of each condition's proteins that are membrane-annotated / transmembrane."""
    positions = meta["Position"].to_numpy()
    styles = {"membrane": dict(offset=-0.2, hatch=None, label="GO membrane"),
              "transmembrane": dict(offset=0.2, hatch="///",
                                    label="UniProt transmembrane")}
    for label, style in styles.items():
        ax.bar(positions + style["offset"], summary[f"pct_{label}"], width=0.4,
               color=meta["Colour"].tolist(), edgecolor="0.2", linewidth=0.6,
               hatch=style["hatch"], label=style["label"])
        ax.axhline(database_pct[label], color="0.35", lw=1,
                   ls="--" if label == "membrane" else ":")
    ax.set_xticks(positions)
    ax.set_xticklabels(meta["Condition"].tolist(), rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("% of identified proteins")
    ax.set_title("Membrane proteins by condition "
                 "(dashed / dotted = search-database %)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color="0.92", lw=0.7)
    ax.set_axisbelow(True)


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"Database not found: {DB}")

    style_matplotlib()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        meta, _, _, long = load_dataset(con)
        database = load_database_accessions(con)
    finally:
        con.close()

    cond_order = meta["Condition"].tolist()
    sets = protein_sets(long, "Condition")
    empty = [c for c in cond_order if not sets.get(c)]
    if empty or not database:
        raise SystemExit(f"Nothing to compare: conditions without proteins {empty}; "
                         f"search-database entries {len(database)}")
    identified = set().union(*sets.values())

    godag, ns2assoc, assoc, versions = load_go()
    ancestors = {go: godag[go].get_all_parents()
                 for terms in assoc.values() for go in terms if go in godag}
    topology = fetch_topology(identified | database)
    class_members = {label: propagate_to_term(assoc, ancestors, go)
                     for go, label in TARGET_TERMS}
    class_members["transmembrane"] = set(
        topology.loc[topology["NumTransmembrane"] > 0, "Accession"])
    fetched = sorted(topology["FetchedOn"].astype(str).unique())
    versions = {**versions, "uniprot_topology.tsv": f"fetched {', '.join(fetched)}"}

    enrich = pd.concat([
        run_enrichment(sets, database | identified, "database", ns2assoc, godag),
        run_enrichment(sets, identified, "study", ns2assoc, godag)], ignore_index=True)
    summary = membrane_summary(sets, cond_order, class_members)
    database_pct = {label: 100.0 * len(database & class_members[label]) / len(database)
                    for label in TESTED_CLASSES}

    significant = enrich[enrich["FDR"] < ALPHA].sort_values(
        ["Background", "Condition", "Namespace", "FDR"])
    significant.to_csv(TABLES_DIR / "go_enrichment_results.csv", index=False)
    summary.to_csv(TABLES_DIR / "go_membrane_summary.csv", index=False)
    annotate_proteins(sets, cond_order, class_members).to_csv(
        TABLES_DIR / "go_protein_annotations.csv", index=False)
    pd.DataFrame(sorted(versions.items()), columns=["Resource", "Version"]).to_csv(
        TABLES_DIR / "go_resources.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), width_ratios=[1.25, 1])
    draw_dotplot(axes[0], enrich, cond_order)
    draw_membrane_bars(axes[1], summary, meta, database_pct)
    fig.tight_layout()
    savefig(fig, "fig_go_enrichment")
    plt.close(fig)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(f"GO resources: {versions}")
    print(f"Proteins identified in >=1 condition: {len(identified)}; "
          f"search-database entries: {len(database)}")
    print("Search-database background: "
          + ", ".join(f"{k} {v:.1f}%" for k, v in database_pct.items()))
    print("\nSignificant terms (FDR < 0.05) per condition x background:\n")
    print(significant.groupby(["Background", "Condition"], sort=False).size()
          .unstack("Background").reindex(cond_order).fillna(0).astype(int).to_string())
    print("\nMembrane / compartment summary (discordant-protein Fisher vs MCW):\n")
    print(summary.round(4).to_string(index=False))
    print("\nWrote: go_enrichment_results.csv, go_membrane_summary.csv, "
          "go_protein_annotations.csv,\n       go_resources.csv, "
          "fig_go_enrichment.{pdf,png}")


if __name__ == "__main__":
    main()
