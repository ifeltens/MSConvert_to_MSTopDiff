"""
go_method_comparison.py

Method-vs-method Gene Ontology comparison, asked two ways:

  A. Do the cleanup methods ENRICH THE SAME TERMS? Each method's protein set is
     tested against the search database (as in go_enrichment.py, keeping every
     tested term), and the methods are compared by the overlap of their
     significant terms (Jaccard) and by the rank correlation of their fold
     enrichments. Significance depends on list size (157-238 proteins), so the
     fold-enrichment correlation is the power-independent view.

  B. Do the methods recover DIFFERENT AMOUNTS of a term, weighting each gene by
     the number of PROTEOFORMS observed for it? Set-based enrichment counts a
     histone gene with 70 proteoforms the same as a protein seen once, although
     histones make up about half of all identified proteoforms; and the
     union-of-methods background in go_enrichment.py cannot separate methods,
     because terms whose genes nearly every method finds (histones, ribosomal
     proteins) come out "enriched" in every method alike.

Approach for B (gene = the statistical unit):
  1. Distinct FDR-confident proteoforms per gene per condition (the
     identification set of proteoform_physiochemical_props.py).
  2. Contrasts: each bead condition vs MCW; pooled MagReSyn vs Cytiva; pooled
     TFA vs FA resuspension (bead conditions only). Pooled counts are summed.
  3. Per contrast, every gene seen in either arm gets a log2 ratio of its share
     of each arm's proteoforms, (n_test + 1)/N_test over (n_ref + 1)/N_ref.
     weighting="presence" replaces counts by the number of the arm's conditions
     that detected the gene: the unweighted comparison through the same test,
     to show what the proteoform weighting changes.
  4. Per GO term (propagated annotations, >= MIN_TERM_GENES genes in the
     contrast), a two-sided Mann-Whitney test of the term's gene ratios against
     the other genes in the contrast (a competitive, ranked gene-set test), BH
     FDR within contrast x weighting x namespace. Effect sizes: rank-biserial
     correlation (+1: every term gene shifted towards the test arm) and the
     term's share of each arm's proteoforms.

Caveats: one LC-MS/MS run per condition, so no replicate variance enters; the
test is between genes. Genes within a term are correlated (e.g. histone
variants rise and fall together), which makes competitive tests anti-
conservative -- read the FDRs as a ranking and the share columns as the effect.

Outputs:
  go_term_concordance.csv      pairwise Jaccard + Spearman between conditions
  go_term_sharing.csv          per enriched term: in how many / which conditions
  go_method_contrasts.csv      every tested term x contrast x weighting (B)
  go_proteoform_share.csv      % of genes vs % of proteoforms per condition for
                               selected GO terms
  fig5_go_method_comparison.{pdf,png}  main text Figure 5: (A) enriched cellular-
                                       component terms, (B) term concordance,
                                       (C) % of genes vs % of proteoforms
  figS_go_method_contrasts.{pdf,png}   SI: contrast heatmap (proteoform-weighted)

Run:  conda run -n tdms python src/identification/go_method_comparison.py
"""
from __future__ import annotations
import sqlite3
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text
from scipy import stats

from go_enrichment import (REFERENCE, load_database_accessions, load_go,
                           protein_sets, run_enrichment)
from physiochemical_stats import bh_adjust
from proteoform_physiochemical_props import (DB, TABLES_DIR, load_dataset, savefig,
                                             style_matplotlib)

WEIGHTINGS = ("proteoforms", "presence")
PSEUDOCOUNT = 1
MIN_TERM_GENES = 5
ALPHA = 0.05
POOLED_ACIDS = ("TFA", "FA")
# Terms whose share of genes vs proteoforms is tabulated per condition.
SHARE_TERMS = {
    "GO:0000786": "nucleosome",
    "GO:0022626": "cytosolic ribosome",
    "GO:0005739": "mitochondrion",
    "GO:0016020": "membrane",
    "GO:0005576": "extracellular region",
    "GO:0005829": "cytosol",
}
SHARE_PANELS = ["nucleosome", "cytosolic ribosome", "membrane", "mitochondrion"]
# Figure 5A: the most significant enriched (database background) cellular-
# component terms, skipping a term whose identified genes overlap an already
# chosen term's by more than DOTPLOT_MAX_JACCARD (ribosome / ribosomal subunit,
# the extracellular vesicle / organelle family, ...).
DOTPLOT_NAMESPACE = "CC"
DOTPLOT_MAX_TERMS = 12
DOTPLOT_MAX_JACCARD = 0.7
DOTPLOT_SIZE_KEYS = (0.1, 0.3, 0.5)     # fractions of proteins in the size legend
HEATMAP_NAMESPACE = "cellular_component"
HEATMAP_MAX_TERMS = 18
HEATMAP_LIMIT = 1.5   # log2 colour limit; larger ratios (small terms) saturate
# Font sizes (pt)
FS_PANEL, FS_LABEL, FS_TICK, FS_TICK_SMALL, FS_CELL, FS_MARK = 16, 11, 9.5, 8.5, 8.5, 11
SI_TEXT_SCALE = 1.35  # every font size in the SI contrast heatmap, relative to the above
FIG5_TEXT_SCALE = 1.2  # every font size in Figure 5, relative to the above
# One-hue sequential (blue) and blue <-> red diverging with a gray midpoint.
SURFACE, INK = "#fcfcfb", "#0b0b0b"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#104281", "#6da7ec", "#f0efec", "#e98a7d", "#a3221a"])


# --- A. term concordance between methods ------------------------------------

def significant_term_sets(enrich: pd.DataFrame, order: list[str],
                          alpha: float = ALPHA) -> dict[str, set[str]]:
    """Condition -> GO terms significantly ENRICHED (FDR < alpha) in it."""
    sig = enrich[(enrich["Direction"] == "e") & (enrich["FDR"] < alpha)]
    return {c: set(sig.loc[sig["Condition"] == c, "GO"]) for c in order}


def jaccard_matrix(sets: dict[str, set[str]], order: list[str]) -> pd.DataFrame:
    """Pairwise |A & B| / |A | B| of the conditions' term sets."""
    def jac(a, b):
        union = sets[a] | sets[b]
        return len(sets[a] & sets[b]) / len(union) if union else float("nan")
    return pd.DataFrame([[jac(a, b) for b in order] for a in order],
                        index=order, columns=order)


def fold_enrichment_correlation(enrich: pd.DataFrame, order: list[str],
                                alpha: float = ALPHA) -> pd.DataFrame:
    """Spearman correlation between conditions of fold enrichment over every term
    enriched (FDR < alpha) in at least one condition. A term with no proteins in
    a condition is not reported by goatools and enters as fold enrichment 0."""
    enriched = enrich[(enrich["Direction"] == "e") & (enrich["FDR"] < alpha)]
    terms = enriched["GO"].unique()
    fe = (enrich[enrich["GO"].isin(terms)]
          .pivot_table(index="GO", columns="Condition", values="FoldEnrichment",
                       aggfunc="first")
          .reindex(index=terms, columns=order).fillna(0.0))
    return fe.corr(method="spearman")


def term_sharing(sets: dict[str, set[str]], order: list[str]) -> pd.DataFrame:
    """One row per term enriched anywhere: how many and which conditions."""
    terms = sorted(set().union(*sets.values()))
    table = pd.DataFrame({"GO": terms})
    for cond in order:
        table[cond] = table["GO"].isin(sets[cond])
    return table.assign(NConditions=table[order].sum(axis=1))


# --- B. proteoform-weighted contrasts ---------------------------------------

def proteoform_counts(long: pd.DataFrame, cond_order: list[str]) -> pd.DataFrame:
    """Distinct proteoforms per gene (rows) and condition (columns). A proteoform
    consistent with several database entries counts towards each."""
    exploded = (long[["ChemicalProteoformId", "Condition", "Accession"]].dropna()
                .assign(Condition=lambda d: d["Condition"].astype(str),
                        Accession=lambda d: d["Accession"].str.split(","))
                .explode("Accession")
                .drop_duplicates())
    counts = (exploded.groupby(["Accession", "Condition"])["ChemicalProteoformId"]
              .nunique().unstack("Condition"))
    return counts.reindex(columns=cond_order).fillna(0).astype(int)


def build_contrasts(meta: pd.DataFrame) -> list[tuple[str, list[str], list[str]]]:
    """(name, test conditions, reference conditions): every bead condition vs the
    reference, then the pooled bead-chemistry and resuspension-acid contrasts."""
    beads = meta[meta["Condition"] != REFERENCE]
    contrasts = [(f"{c} vs {REFERENCE}", [c], [REFERENCE]) for c in beads["Condition"]]
    groups = list(dict.fromkeys(beads["BeadGroup"]))
    by_group = {g: beads.loc[beads["BeadGroup"] == g, "Condition"].tolist()
                for g in groups}
    for first, second in combinations(groups, 2):
        contrasts.append((f"{first} vs {second}", by_group[first], by_group[second]))
    acid = beads["XLabel"].str.split().str[-1]
    by_acid = {a: beads.loc[acid == a, "Condition"].tolist() for a in POOLED_ACIDS}
    if all(by_acid.values()):
        contrasts.append((" vs ".join(POOLED_ACIDS), *by_acid.values()))
    return contrasts


def contrast_log_ratios(counts: pd.DataFrame, test: list[str], ref: list[str],
                        weighting: str, pseudocount: float = PSEUDOCOUNT) -> pd.Series:
    """log2 of each gene's share of the test arm over its share of the reference
    arm, for genes seen in either arm."""
    if weighting == "proteoforms":
        values = counts
    elif weighting == "presence":
        values = (counts > 0).astype(int)
    else:
        raise ValueError(f"Unknown weighting {weighting!r}; expected {WEIGHTINGS}")
    t, r = values[test].sum(axis=1), values[ref].sum(axis=1)
    seen = (t + r) > 0
    t, r = t[seen] + pseudocount, r[seen] + pseudocount
    return np.log2((t / t.sum()) / (r / r.sum()))


def term_members(assoc: dict[str, set[str]], ancestors: dict[str, set[str]],
                 genes: set[str]) -> dict[str, frozenset[str]]:
    """GO term -> identified genes annotated to it directly or via a descendant."""
    members: dict[str, set[str]] = {}
    for gene in genes & assoc.keys():
        for term in set(assoc[gene]).union(*(ancestors.get(t, ()) for t in assoc[gene])):
            members.setdefault(term, set()).add(gene)
    return {term: frozenset(g) for term, g in members.items()}


def term_shift_test(ratios: pd.Series, members: dict[str, frozenset[str]],
                    min_size: int = MIN_TERM_GENES) -> pd.DataFrame:
    """Mann-Whitney test of each term's gene ratios against the remaining genes."""
    rows = []
    universe = set(ratios.index)
    for term, genes in members.items():
        inside = genes & universe
        if len(inside) < min_size or len(inside) == len(universe):
            continue
        mask = ratios.index.isin(list(inside))
        x, y = ratios[mask], ratios[~mask]
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        rows.append(dict(GO=term, NGenes=len(inside),
                         MedianLog2Ratio=float(np.median(x)),
                         RestMedianLog2Ratio=float(np.median(y)),
                         RankBiserial=2.0 * u / (len(x) * len(y)) - 1.0,
                         P=float(p)))
    return pd.DataFrame(rows, columns=["GO", "NGenes", "MedianLog2Ratio",
                                       "RestMedianLog2Ratio", "RankBiserial", "P"])


def arm_share(counts: pd.DataFrame, conditions: list[str], genes: frozenset[str]) -> float:
    """% of the pooled arm's proteoforms that belong to `genes`."""
    pooled = counts[conditions].sum(axis=1)
    return 100.0 * pooled[pooled.index.isin(list(genes))].sum() / pooled.sum()


def share_table(counts: pd.DataFrame, members: dict[str, frozenset[str]],
                labels: dict[str, str]) -> pd.DataFrame:
    """Per condition and term: % of detected genes vs % of proteoforms in the term."""
    rows = []
    for cond in counts.columns:
        col = counts[cond]
        detected = col[col > 0]
        for term, label in labels.items():
            inside = detected.index.isin(list(members.get(term, ())))
            rows.append(dict(Condition=cond, GO=term, Term=label,
                             n_genes=int(inside.sum()),
                             pct_genes=100.0 * inside.sum() / len(detected),
                             n_proteoforms=int(detected[inside].sum()),
                             pct_proteoforms=100.0 * detected[inside].sum()
                             / detected.sum()))
    return pd.DataFrame(rows)


def run_contrasts(counts: pd.DataFrame, contrasts, members, godag) -> pd.DataFrame:
    """Every contrast x weighting x term, with BH FDR per contrast x weighting x
    namespace and each arm's proteoform share of the term."""
    frames = []
    for name, test, ref in contrasts:
        for weighting in WEIGHTINGS:
            ratios = contrast_log_ratios(counts, test, ref, weighting)
            res = term_shift_test(ratios, members)
            if res.empty:
                continue
            res = res.assign(
                Contrast=name, Weighting=weighting,
                Namespace=res["GO"].map(lambda t: godag[t].namespace),
                Name=res["GO"].map(lambda t: godag[t].name),
                TestSharePct=res["GO"].map(lambda t: arm_share(counts, test, members[t])),
                RefSharePct=res["GO"].map(lambda t: arm_share(counts, ref, members[t])))
            res["FDR"] = res.groupby("Namespace")["P"].transform(
                lambda p: bh_adjust(p.tolist()))
            frames.append(res)
    out = pd.concat(frames, ignore_index=True)
    # undefined (NaN) when the term has no proteoforms in one of the arms
    both = (out["TestSharePct"] > 0) & (out["RefSharePct"] > 0)
    out["Log2ShareRatio"] = np.log2(out["TestSharePct"].where(both)
                                    / out["RefSharePct"].where(both))
    cols = ["Contrast", "Weighting", "Namespace", "GO", "Name", "NGenes",
            "TestSharePct", "RefSharePct", "Log2ShareRatio", "MedianLog2Ratio",
            "RestMedianLog2Ratio", "RankBiserial", "P", "FDR"]
    # GO id breaks P ties so the table is identical from run to run
    return out[cols].sort_values(["Contrast", "Weighting", "Namespace", "P", "GO"])


# --- figure -----------------------------------------------------------------

def heatmap_terms(results: pd.DataFrame, members: dict[str, frozenset[str]],
                  namespace: str = HEATMAP_NAMESPACE,
                  max_terms: int = HEATMAP_MAX_TERMS) -> list[str]:
    """GO ids for the contrast heatmap: the SHARE_TERMS of this namespace, then
    terms significant in any contrast (either weighting) by smallest P, skipping
    terms whose gene set duplicates one already chosen."""
    sub = results[results["Namespace"] == namespace]
    forced = [t for t in SHARE_TERMS if t in set(sub["GO"])]
    ranked = (sub[sub["FDR"] < ALPHA].groupby("GO")["P"].min().sort_values().index)
    chosen, seen = [], set()
    for term in forced + [t for t in ranked if t not in forced]:
        if members[term] in seen:
            continue
        chosen.append(term)
        seen.add(members[term])
        if len(chosen) == max_terms:
            break
    return chosen


def sentence_case(name: str) -> str:
    """GO term name with its first letter capitalised, for figure labels."""
    return name[:1].upper() + name[1:]


def dotplot_terms(enrich: pd.DataFrame, members: dict[str, frozenset[str]],
                  max_terms: int = DOTPLOT_MAX_TERMS,
                  max_jaccard: float = DOTPLOT_MAX_JACCARD) -> list[str]:
    """GO ids for Figure 5A: cellular-component terms enriched (FDR < ALPHA) in
    any condition, by smallest FDR, without near-duplicate gene sets."""
    sub = enrich[(enrich["Direction"] == "e") & (enrich["Namespace"] == DOTPLOT_NAMESPACE)
                 & (enrich["FDR"] < ALPHA)]
    ranked = sub.groupby("GO")["FDR"].min().sort_values(kind="stable").index
    chosen: list[str] = []
    for term in ranked:
        genes = members.get(term, frozenset())
        if any(len(genes & members[t]) / len(genes | members[t]) > max_jaccard
               for t in chosen):
            continue
        chosen.append(term)
        if len(chosen) == max_terms:
            break
    return chosen


def dot_area(fraction):
    """Marker area (pt^2) for a fraction of a condition's proteins."""
    return 700 * np.asarray(fraction) + 10


def draw_enriched_terms(ax, enrich: pd.DataFrame, terms: list[str],
                        order: list[str]) -> None:
    """Dot plot: colour = log2 fold enrichment against the search database, size =
    fraction of the condition's proteins annotated to the term (FDR is far below
    the threshold for every plotted term, so it is not shown)."""
    sub = enrich[(enrich["Direction"] == "e") & enrich["GO"].isin(terms)]
    names = sub.drop_duplicates("GO").set_index("GO")["Name"]
    row = {t: i for i, t in enumerate(terms)}
    sc = ax.scatter(sub["Condition"].map({c: i for i, c in enumerate(order)}),
                    sub["GO"].map(row), s=dot_area(sub["StudyCount"] / sub["StudyN"]),
                    c=np.log2(sub["FoldEnrichment"]), cmap=SEQUENTIAL,
                    edgecolors="0.3", linewidths=0.5, zorder=3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=FS_TICK)
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels([sentence_case(names[t]) for t in terms], fontsize=FS_TICK)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(len(terms) - 0.4, -0.6)
    ax.tick_params(length=0)
    ax.grid(color="0.92", lw=0.7)
    ax.set_axisbelow(True)
    cax = ax.inset_axes([1.04, 0.0, 0.035, 0.45])
    cbar = plt.colorbar(sc, cax=cax)
    cbar.set_label("log$_2$ fold enrichment", fontsize=FS_LABEL)
    cbar.ax.tick_params(labelsize=FS_TICK)
    keys = [plt.Line2D([], [], ls="", marker="o", mfc="0.75", mec="0.3", mew=0.5,
                       ms=float(np.sqrt(dot_area(f))), label=f"{f:.0%}")
            for f in DOTPLOT_SIZE_KEYS]
    ax.legend(handles=keys, title="% of proteins", fontsize=FS_TICK,
              title_fontsize=FS_TICK, frameon=False, loc="upper left",
              bbox_to_anchor=(1.02, 1.0), labelspacing=1.3, borderpad=0.2)


def fig_extent(fig, axes) -> tuple[float, float]:
    """Left edge and top of the axes' content (tick and axis labels, legends
    included) in figure coordinates; draws the figure first."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    pts = [to_fig.transform(ax.get_tightbbox(renderer).get_points()) for ax in axes]
    return min(p[0, 0] for p in pts), max(p[1, 1] for p in pts)


def stretch_row_left(fig, row_axes: list, anchor_ax) -> None:
    """Widen a row of axes leftwards, keeping its right edge, until its content
    starts where `anchor_ax`'s does (the row above has long tick labels, so the
    default margin leaves this row indented)."""
    shift = fig_extent(fig, row_axes)[0] - fig_extent(fig, [anchor_ax])[0]
    if shift <= 0:
        return
    x0 = row_axes[0].get_position().x0
    x1 = row_axes[-1].get_position().x1
    scale = (x1 - x0 + shift) / (x1 - x0)
    for ax in row_axes:
        pos = ax.get_position()
        ax.set_position([x1 - (x1 - pos.x0) * scale, pos.y0,
                         pos.width * scale, pos.height])


def place_letters(fig, rows: list[list[tuple[list, str]]],
                  fontsize: float = FS_PANEL) -> None:
    """Bold panel letters at the top-left corner of each (axes group, letter):
    letters of one row sit level with the row's highest content, and the first
    letter of every row shares one left edge (the leftmost content of those
    groups, tick and axis labels included). Call once the layout is final."""
    boxes = [[(*fig_extent(fig, axes), letter) for axes, letter in row] for row in rows]
    first_left = min(row[0][0] for row in boxes)
    for row in boxes:
        level = max(top for _, top, _ in row)
        for i, (left, _, letter) in enumerate(row):
            fig.text(first_left if i == 0 else left, level, letter, fontsize=fontsize,
                     fontweight="bold", ha="left", va="bottom")


def draw_concordance(ax, jac: pd.DataFrame, rho: pd.DataFrame) -> None:
    """Upper triangle: Spearman of fold enrichment; lower: Jaccard of term sets."""
    order = list(jac.index)
    n = len(order)
    grid = np.full((n, n), np.nan)
    iu, il = np.triu_indices(n, 1), np.tril_indices(n, -1)
    grid[iu] = rho.to_numpy()[iu]
    grid[il] = jac.to_numpy()[il]
    im = ax.imshow(grid, cmap=SEQUENTIAL, vmin=0.4, vmax=1.0)
    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                        fontsize=FS_CELL, color="white" if grid[i, j] > 0.8 else INK)
    ax.set_xticks(range(n))
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=FS_TICK)
    ax.set_yticks(range(n))
    ax.set_yticklabels(order, fontsize=FS_TICK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = plt.colorbar(im, ax=ax, shrink=0.7)
    cbar.set_label("similarity", fontsize=FS_LABEL)
    cbar.ax.tick_params(labelsize=FS_TICK)


def draw_share_panels(axes, shares: pd.DataFrame, meta: pd.DataFrame,
                      ncols: int = 2) -> None:
    """% of detected genes (open) vs % of proteoforms (filled) per condition."""
    x = np.arange(len(meta))
    colours = meta["Colour"].tolist()
    for k, (ax, label) in enumerate(zip(axes, SHARE_PANELS)):
        sub = shares[shares["Term"] == label].set_index("Condition").reindex(meta["Condition"])
        ax.vlines(x, sub["pct_genes"], sub["pct_proteoforms"], color="0.75", lw=1.5)
        ax.scatter(x, sub["pct_genes"], s=44, facecolors=SURFACE, edgecolors=colours,
                   linewidths=1.5, zorder=3)
        ax.scatter(x, sub["pct_proteoforms"], s=44, c=colours, edgecolors=SURFACE,
                   linewidths=1, zorder=3)
        ax.set_title(sentence_case(label), fontsize=FS_LABEL, loc="left")
        ax.set_ylim(0, max(sub["pct_genes"].max(), sub["pct_proteoforms"].max()) * 1.15)
        ax.set_xticks(x)
        bottom_row = k >= len(axes) - ncols
        ax.set_xticklabels(meta["Condition"].tolist() if bottom_row else [],
                           rotation=60, ha="right", fontsize=FS_TICK_SMALL)
        ax.tick_params(axis="y", labelsize=FS_TICK)
        ax.grid(axis="y", color="0.92", lw=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if k % ncols == 0:
            ax.set_ylabel("% of condition", fontsize=FS_LABEL)
    # neutral legend keys: identity of the condition is carried by the x axis
    keys = [plt.Line2D([], [], ls="", marker="o", ms=7, mfc=SURFACE, mec="0.35",
                       mew=1.5, label="% of detected genes"),
            plt.Line2D([], [], ls="", marker="o", ms=7, mfc="0.35", mec=SURFACE,
                       label="% of proteoforms")]
    axes[-1].legend(handles=keys, frameon=False, fontsize=FS_TICK, ncol=2,
                    loc="lower right", bbox_to_anchor=(1.0, 1.1), borderaxespad=0)


def draw_contrast_heatmap(ax, results: pd.DataFrame, terms: list[str],
                          contrasts: list[str]) -> None:
    """log2 (test / reference) share of proteoforms, proteoform-weighted test."""
    if not terms:
        ax.set_axis_off()
        return
    idx = pd.MultiIndex.from_product([terms, contrasts])
    by = {w: results[(results["Weighting"] == w) & results["GO"].isin(terms)]
          .set_index(["GO", "Contrast"]).reindex(idx) for w in WEIGHTINGS}
    names = results.drop_duplicates("GO").set_index("GO")["Name"]
    values = by["proteoforms"]["Log2ShareRatio"].to_numpy().reshape(len(terms), -1)
    cmap = DIVERGING.with_extremes(bad=SURFACE)
    im = ax.imshow(values, cmap=cmap, vmin=-HEATMAP_LIMIT, vmax=HEATMAP_LIMIT,
                   aspect="auto")
    for i, term in enumerate(terms):
        for j, contrast in enumerate(contrasts):
            mark = ("*" if by["proteoforms"].loc[(term, contrast), "FDR"] < ALPHA else "") + \
                   ("+" if by["presence"].loc[(term, contrast), "FDR"] < ALPHA else "")
            if mark:
                ax.text(j, i, mark, ha="center", va="center", fontsize=FS_MARK, color=INK)
    ax.set_xticks(range(len(contrasts)))
    ax.set_xticklabels(contrasts, rotation=40, ha="right", fontsize=FS_TICK)
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels([sentence_case(names[t]) for t in terms], fontsize=FS_TICK)
    ax.tick_params(length=0)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8, extend="both")
    cbar.set_label("log$_2$ proteoform share (test / reference)", fontsize=FS_LABEL)
    cbar.ax.tick_params(labelsize=FS_TICK)


def draw_figures(meta, enrich, jac, rho, shares, results, members,
                 contrasts) -> None:
    """Main-text Figure 5 (enriched terms, concordance, gene vs proteoform
    shares) and the SI contrast heatmap."""
    order = meta["Condition"].tolist()
    fig = plt.figure(figsize=(16, 12.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.45, 1], hspace=0.5)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.05, 1], wspace=0.72)
    ax_a = fig.add_subplot(top[0, 0])
    draw_enriched_terms(ax_a, enrich, dotplot_terms(enrich, members), order)
    ax_b = fig.add_subplot(top[0, 1])
    draw_concordance(ax_b, jac, rho)
    bottom = outer[1].subgridspec(1, len(SHARE_PANELS), wspace=0.3)
    share_axes = [fig.add_subplot(bottom[0, i]) for i in range(len(SHARE_PANELS))]
    draw_share_panels(share_axes, shares, meta, ncols=len(SHARE_PANELS))
    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize() * FIG5_TEXT_SCALE)
    stretch_row_left(fig, share_axes, ax_a)
    place_letters(fig, [[([ax_a], "A"), ([ax_b], "B")], [(share_axes, "C")]],
                  fontsize=FS_PANEL * FIG5_TEXT_SCALE)
    savefig(fig, "fig5_go_method_comparison")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(16, 6.6))
    draw_contrast_heatmap(ax, results, heatmap_terms(results, members),
                          [c[0] for c in contrasts])
    for text in fig.findobj(Text):      # larger text for the stand-alone SI figure
        text.set_fontsize(text.get_fontsize() * SI_TEXT_SCALE)
    savefig(fig, "figS_go_method_contrasts")
    plt.close(fig)


# --- driver -----------------------------------------------------------------

def load_inputs():
    """Condition metadata, per-condition database-background enrichment (all
    tested terms), per-gene proteoform counts, GO dag, term membership."""
    if not DB.exists():
        raise SystemExit(f"Database not found: {DB}")
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        meta, _, _, long = load_dataset(con)
        database = load_database_accessions(con)
    finally:
        con.close()
    order = meta["Condition"].tolist()
    counts = proteoform_counts(long, order)
    godag, ns2assoc, assoc, _ = load_go()
    sets = protein_sets(long, "Condition")
    enrich = run_enrichment(sets, database | set(counts.index), "database",
                            ns2assoc, godag)
    ancestors = {go: godag[go].get_all_parents()
                 for terms in assoc.values() for go in terms if go in godag}
    members = {t: g for t, g in term_members(assoc, ancestors, set(counts.index)).items()
               if t in godag}
    return meta, enrich, counts, godag, members


def concordance_table(enrich: pd.DataFrame, order: list[str]):
    """Long table of pairwise Jaccard and Spearman, plus the term-sharing table."""
    sets = significant_term_sets(enrich, order)
    jac = jaccard_matrix(sets, order)
    rho = fold_enrichment_correlation(enrich, order)
    pairs = pd.DataFrame([dict(ConditionA=a, ConditionB=b, Jaccard=jac.loc[a, b],
                               SpearmanFoldEnrichment=rho.loc[a, b])
                          for i, a in enumerate(order) for b in order[i + 1:]])
    names = enrich.drop_duplicates("GO").set_index("GO")[["Namespace", "Name"]]
    sharing = term_sharing(sets, order).join(names, on="GO")
    return sets, jac, rho, pairs, sharing


def report(sets, pairs, sharing, counts, shares, results, contrasts) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    order = list(counts.columns)
    print("A. Terms enriched vs search database (FDR < 0.05) per condition: "
          + ", ".join(f"{c} {len(sets[c])}" for c in order))
    print(f"   enriched in all {len(order)}: {(sharing['NConditions'] == len(order)).sum()}"
          f"; in exactly one: {(sharing['NConditions'] == 1).sum()}"
          f" of {len(sharing)} terms")
    print(f"   pairwise Jaccard {pairs['Jaccard'].min():.2f}-{pairs['Jaccard'].max():.2f}; "
          f"Spearman(fold enrichment) {pairs['SpearmanFoldEnrichment'].min():.2f}-"
          f"{pairs['SpearmanFoldEnrichment'].max():.2f}")
    print("\nB. % of genes vs % of proteoforms per condition:\n")
    print(shares.pivot(index="Condition", columns="Term",
                       values=["pct_genes", "pct_proteoforms"])
          .reindex(order).round(1).to_string())
    sig = results[results["FDR"] < ALPHA]
    print(f"\n   Terms at FDR < {ALPHA} per contrast x weighting:\n")
    print(sig.groupby(["Contrast", "Weighting"]).size().unstack("Weighting")
          .reindex([c[0] for c in contrasts]).fillna(0).astype(int).to_string())


def main() -> None:
    meta, enrich, counts, godag, members = load_inputs()
    style_matplotlib()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    order = meta["Condition"].tolist()
    sets, jac, rho, pairs, sharing = concordance_table(enrich, order)
    contrasts = build_contrasts(meta)
    results = run_contrasts(counts, contrasts, members, godag)
    shares = share_table(counts, members, SHARE_TERMS)

    pairs.to_csv(TABLES_DIR / "go_term_concordance.csv", index=False)
    sharing.to_csv(TABLES_DIR / "go_term_sharing.csv", index=False)
    results.to_csv(TABLES_DIR / "go_method_contrasts.csv", index=False)
    shares.to_csv(TABLES_DIR / "go_proteoform_share.csv", index=False)
    draw_figures(meta, enrich, jac, rho, shares, results, members, contrasts)
    report(sets, pairs, sharing, counts, shares, results, contrasts)
    print("\nWrote: go_term_concordance.csv, go_term_sharing.csv, "
          "go_method_contrasts.csv, go_proteoform_share.csv,\n       "
          "fig5_go_method_comparison.{pdf,png}, figS_go_method_contrasts.{pdf,png}")


if __name__ == "__main__":
    main()
