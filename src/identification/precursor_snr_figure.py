"""
precursor_snr_figure.py

Per-proteoform view of the precursor S/N comparison (companion to the overview
figure written by precursor_snr.py). Where the overview shows the distributions of
three metrics, this figure asks how the instrument (FreeStyle-style) S/N differs
ACROSS proteoforms, and whether the manuscript's example protein is typical:

  A, B  every commonly identified proteoform ranked by its log2 S/N ratio
        (bead / MCW) for the two 0.5% TFA bead datasets; the +-2-fold band is
        shaded and the example protein is marked
  C     S/N change vs intensity change per proteoform -- is a S/N difference a
        matter of recovered signal, or of noise?
  D     Spearman correlation of the per-proteoform S/N changes between the eight
        independent bead preparations -- are the changes reproducible?
  E     the proteoforms that move most consistently across preparations, by name

Colour: bead type keeps the manuscript colours (MagReSyn red / Cytiva blue)
wherever a mark stands for a bead type. Log-ratios are therefore drawn on a
purple-orange diverging scale with a neutral midpoint, NOT red-blue, so that a
ratio's sign is never confused with a bead type.

Input : results/tables/precursor_snr_matched.csv   (run precursor_snr.py first)
Output: fig_precursor_snr_proteoforms.{pdf,png}
        precursor_snr_consistent_movers.csv   proteoforms paired in >= MIN_CONDITIONS
                                              preparations, ranked by median change

Run:  conda run -n tdms python src/identification/precursor_snr_figure.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy import stats

from precursor_snr import (EXAMPLE_ACCESSION, EXAMPLE_LABEL, REFERENCE,
                           SCATTER_CONDITIONS, paired_log2_ratios)
from proteoform_physiochemical_props import (CONDITIONS, TABLES_DIR, savefig,
                                             style_matplotlib)

MATCHED = TABLES_DIR / "precursor_snr_matched.csv"
METRIC = "Log2VendorSNR"
METRIC_LABEL = "log$_2$ S/N ratio (bead / MCW)"
FOLD_THRESHOLD_LOG2 = 1.0       # 2-fold
MIN_CONDITIONS = 6              # of 8 bead preparations, to call a mover consistent
MIN_PAIRS_FOR_CORRELATION = 30
HEATMAP_TOP_N = 15              # gainers and losers listed by name
HEATMAP_CLIP_LOG2 = 3.0
LABEL_MAX_CHARS = 42
DIVERGING_CMAP = "PuOr"         # orange = lower S/N than MCW, purple = higher
INK = "0.15"
MUTED = "0.45"


def bead_conditions() -> dict[str, str]:
    """Bead condition name -> manuscript colour, in figure order (no reference)."""
    return {f"{group} {xlabel}": colour
            for _, _, group, xlabel, colour in CONDITIONS if group != REFERENCE}


def fold_change_shares(log2: pd.Series,
                       threshold: float = FOLD_THRESHOLD_LOG2) -> dict[str, float]:
    """Fraction of proteoforms gaining / staying within / losing `threshold`."""
    vals = log2.dropna()
    return dict(gain=float((vals > threshold).mean()),
                within=float((vals.abs() <= threshold).mean()),
                loss=float((vals < -threshold).mean()))


def ratio_matrix(matched: pd.DataFrame, conditions: list[str],
                 metric: str) -> pd.DataFrame:
    """Proteoform x bead-condition matrix of paired log2(bead / reference).

    Proteoforms that resolve to the same reference MS1 observation (e.g. two IDs
    of one mass) are ONE signal: they are merged into a single row, keyed by the
    lowest proteoform id. De-duplicating per condition instead would keep a
    different id in different conditions and split that signal across rows."""
    wide = pd.DataFrame({
        cond: paired_log2_ratios(matched, REFERENCE, cond, deduplicate=False)
        .set_index("ChemicalProteoformId")[metric]
        for cond in conditions})[conditions]
    canonical = canonical_ids(matched)
    merged = wide.groupby(canonical.reindex(wide.index).to_numpy()).first()
    return merged.rename_axis("ChemicalProteoformId")


def canonical_ids(matched: pd.DataFrame) -> pd.Series:
    """Proteoform id -> id of its merged row: the lowest proteoform id sharing its
    reference (MCW) MS1 observation."""
    reference = matched[matched["Condition"] == REFERENCE]
    return (reference.groupby("ObsIndex")["ChemicalProteoformId"].transform("min")
            .set_axis(reference["ChemicalProteoformId"]))


def merged_example_ids(matched: pd.DataFrame, example_ids: set[int]) -> set[int]:
    """The example protein's ids PLUS the ids keying the merged rows they fall in,
    so the example stays marked when a lower, non-example id keys its row."""
    canonical = canonical_ids(matched)
    return set(example_ids) | {int(canonical[pf]) for pf in example_ids
                               if pf in canonical.index}


def select_extremes(movers: pd.DataFrame, top_n: int) -> tuple[list, list]:
    """(gainers, losers): up to top_n movers with the largest positive, and the
    largest negative, median change. Selected by SIGN, never by position alone, so
    a proteoform that went up can not be listed among the losers."""
    gainers = movers[movers["median_log2"] > 0].head(top_n).index.tolist()
    losers = movers[movers["median_log2"] < 0].tail(top_n).index.tolist()
    return gainers, losers


def consistent_movers(wide: pd.DataFrame, min_conditions: int) -> pd.DataFrame:
    """Proteoforms measured in >= min_conditions preparations, ranked by median
    log2 ratio, with how many preparations moved up."""
    n = wide.notna().sum(axis=1)
    kept = wide[n >= min_conditions]
    n_kept = kept.notna().sum(axis=1)
    n_up = (kept > 0).sum(axis=1)
    movers = pd.DataFrame({"n": n_kept, "median_log2": kept.median(axis=1),
                           "n_up": n_up, "all_up": n_up == n_kept,
                           "all_down": n_up == 0})
    return movers.sort_values("median_log2", ascending=False)


def short_label(description: str | None, mass_da: float,
                max_chars: int = LABEL_MAX_CHARS) -> str:
    """Readable row label: first protein name (truncated) + proteoform mass."""
    name = description.split(",")[0].strip() if isinstance(description, str) else ""
    name = name or "unannotated"
    if len(name) > max_chars:
        name = name[:max_chars - 1] + "…"
    return f"{name} ({mass_da / 1000:.1f} kDa)"


def panel_letter(ax, letter: str, x: float = -0.14) -> None:
    ax.text(x, 1.06, letter, transform=ax.transAxes, fontsize=14,
            fontweight="bold", color=INK, va="bottom")


def draw_ranked(ax, pairs: pd.DataFrame, colour: str, title: str,
                example_ids: set[int]) -> None:
    """Every proteoform as a thin stem, ranked by its log2 S/N ratio."""
    ranked = pairs.dropna(subset=[METRIC]).sort_values(METRIC, ascending=False)
    rank = np.arange(1, len(ranked) + 1)
    ax.axhspan(-FOLD_THRESHOLD_LOG2, FOLD_THRESHOLD_LOG2, color="0.93", zorder=0)
    ax.vlines(rank, 0, ranked[METRIC], color=colour, lw=1.1, zorder=2)
    ax.axhline(0, color=INK, lw=0.8, zorder=3)

    is_example = ranked["ChemicalProteoformId"].isin(example_ids).to_numpy()
    for x, y in zip(rank[is_example], ranked.loc[is_example, METRIC]):
        ax.scatter([x], [y], marker="*", s=110, color=INK, zorder=4)
        ax.annotate(EXAMPLE_LABEL, (x, y), xytext=(8, 2), textcoords="offset points",
                    fontsize=9, color=INK)

    shares = fold_change_shares(ranked[METRIC])
    ax.text(0.97, 0.96,
            f"> 2× gain   {shares['gain']:.0%}\nwithin 2×   {shares['within']:.0%}\n"
            f"> 2× loss   {shares['loss']:.0%}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK)
    ax.text(0.03, 0.04, f"median {2 ** ranked[METRIC].median():.2f}× MCW",
            transform=ax.transAxes, fontsize=9, color=MUTED)
    ax.set_xlim(0, len(ranked) + 1)
    ax.set_xlabel(f"Proteoforms ranked by S/N change (n = {len(ranked)})")
    ax.set_title(title, fontsize=10, color=INK)


def draw_driver(ax, pairs_by_cond: dict, colours: dict[str, str],
                example_ids: set[int]) -> None:
    """S/N change against intensity change, the two 0.5% TFA datasets overlaid."""
    lim = 0.0
    star_labelled = False
    for cond in SCATTER_CONDITIONS:
        pairs = pairs_by_cond[cond].dropna(subset=[METRIC])
        rho = stats.spearmanr(pairs["Log2Intensity"], pairs[METRIC])[0]
        ax.scatter(pairs["Log2Intensity"], pairs[METRIC], s=12, color=colours[cond],
                   alpha=0.55, edgecolors="white", linewidths=0.3,
                   label=f"{cond}  (ρ = {rho:.2f})")
        example = pairs[pairs["ChemicalProteoformId"].isin(example_ids)]
        if not example.empty:       # one legend entry, and none when nothing is marked
            ax.scatter(example["Log2Intensity"], example[METRIC], marker="*", s=110,
                       color=INK, zorder=4,
                       label=None if star_labelled else EXAMPLE_LABEL)
            star_labelled = True
        lim = max(lim, pairs[["Log2Intensity", METRIC]].abs().quantile(0.995).max())
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1, ls="--", zorder=1,
            label="S/N change = intensity change")
    ax.axhline(0, color="0.8", lw=0.8, zorder=0)
    ax.axvline(0, color="0.8", lw=0.8, zorder=0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    for axis in (ax.xaxis, ax.yaxis):       # same ticks on both: the axes are equal
        axis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel("log$_2$ intensity ratio (bead / MCW)")
    ax.set_ylabel(METRIC_LABEL)
    ax.set_title("S/N change tracks recovered signal", fontsize=10, color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=8, handletextpad=0.2)


def draw_reproducibility(ax, wide: pd.DataFrame) -> None:
    """Spearman correlation of per-proteoform S/N changes between preparations."""
    corr = wide.corr(method="spearman", min_periods=MIN_PAIRS_FOR_CORRELATION)
    image = ax.imshow(corr, cmap="Greys", vmin=0, vmax=1)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iat[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if value > 0.6 else INK)
    groups = [name.split()[0] for name in corr.columns]
    for k in range(1, len(groups)):
        if groups[k] != groups[k - 1]:       # separate the bead types
            ax.axhline(k - 0.5, color="white", lw=3)
            ax.axvline(k - 0.5, color="white", lw=3)
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    ax.tick_params(length=0)
    ax.set_title("Reproducibility across preparations", fontsize=10, color=INK)
    plt.colorbar(image, ax=ax, shrink=0.75, label="Spearman ρ of log$_2$ S/N ratios")


def draw_movers(ax, wide: pd.DataFrame, movers: pd.DataFrame,
                labels: pd.Series, example_ids: set[int]) -> None:
    """Named heatmap of the most consistent gainers (top) and losers (bottom)."""
    gainers, losers = select_extremes(movers, HEATMAP_TOP_N)
    if not gainers and not losers:
        ax.set_title("No consistent movers", fontsize=10, color=INK)
        ax.axis("off")
        return
    shown = gainers + [None] + losers
    matrix = np.array([wide.loc[pf].to_numpy(float) if pf is not None
                       else np.full(wide.shape[1], np.nan) for pf in shown])
    cmap = plt.get_cmap(DIVERGING_CMAP).with_extremes(bad="0.78")
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, aspect="auto",
                      vmin=-HEATMAP_CLIP_LOG2, vmax=HEATMAP_CLIP_LOG2)
    gap = shown.index(None)
    ax.axhspan(gap - 0.5, gap + 0.5, color="white", zorder=3)

    ticks = [i for i, pf in enumerate(shown) if pf is not None]
    ax.set_yticks(ticks)
    ax.set_yticklabels([labels[shown[i]] for i in ticks], fontsize=8)
    # the example protein: bold label + the same star marker as panels A-C (drawn,
    # because Arial has no star glyph)
    for i, tick in zip(ticks, ax.get_yticklabels()):
        if shown[i] in example_ids:
            tick.set_fontweight("bold")
            ax.scatter([wide.shape[1] - 0.25], [i], marker="*", s=110, color=INK,
                       clip_on=False, zorder=5)
    ax.set_yticklabels(ax.get_yticklabels())
    ax.set_xlim(-0.5, wide.shape[1] - 0.5)      # the star sits just outside
    ax.set_ylim(len(shown) - 0.5, -0.5)
    ax.set_xticks(range(wide.shape[1]))
    ax.set_xticklabels(wide.columns, rotation=45, ha="right", fontsize=8)
    ax.tick_params(length=0)
    ax.set_title(
        f"Most consistent movers among {len(movers)} proteoforms paired in "
        f"≥ {MIN_CONDITIONS} of {wide.shape[1]} preps\n"
        f"({int(movers['all_up'].sum())} higher in every prep, "
        f"{int(movers['all_down'].sum())} lower in every prep; grey = not paired)",
        fontsize=10, color=INK, loc="right")   # extends back over the row labels
    plt.colorbar(image, ax=ax, shrink=0.5, extend="both", label=METRIC_LABEL)


def load_matched() -> tuple[pd.DataFrame, pd.DataFrame, set[int], pd.Series]:
    """The matched table written by precursor_snr.py, plus per-proteoform
    annotation, the example protein's proteoform ids and the row labels."""
    if not MATCHED.exists():
        raise SystemExit(f"{MATCHED} not found: run precursor_snr.py first")
    matched = pd.read_csv(MATCHED)
    if "VendorSNR" not in matched.columns:
        raise SystemExit(f"{MATCHED} has no VendorSNR column: re-run precursor_snr.py")
    per_pf = matched.groupby("ChemicalProteoformId").agg(
        Accession=("Accession", "first"), Description=("Description", "first"),
        Mass=("ObsMass", "median"))
    example_ids = set(per_pf.index[per_pf["Accession"].fillna("").str.split(",")
                                   .map(lambda acc: EXAMPLE_ACCESSION in acc)])
    labels = per_pf.apply(lambda r: short_label(r["Description"], r["Mass"]), axis=1)
    return matched, per_pf, example_ids, labels


def main() -> None:
    matched, per_pf, example_ids, labels = load_matched()
    style_matplotlib()
    colours = bead_conditions()
    conditions = list(colours)

    pairs_by_cond = {c: paired_log2_ratios(matched, REFERENCE, c)
                     for c in SCATTER_CONDITIONS}
    wide = ratio_matrix(matched, conditions, METRIC)
    movers = consistent_movers(wide, MIN_CONDITIONS)
    movers.join(per_pf).join(wide.round(3)).to_csv(
        TABLES_DIR / "precursor_snr_consistent_movers.csv")

    fig = plt.figure(figsize=(15, 9.5), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15])
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1], sharey=ax_a)
    for ax, cond, letter in zip((ax_a, ax_b), SCATTER_CONDITIONS, "AB"):
        draw_ranked(ax, pairs_by_cond[cond], colours[cond], f"{cond} vs {REFERENCE}",
                    example_ids)
        panel_letter(ax, letter)
    ax_a.set_ylabel(METRIC_LABEL)
    ax_b.tick_params(labelleft=False)
    ax_c = fig.add_subplot(grid[1, 0])
    draw_driver(ax_c, pairs_by_cond, colours, example_ids)
    panel_letter(ax_c, "C")
    ax_d = fig.add_subplot(grid[1, 1])
    draw_reproducibility(ax_d, wide)
    panel_letter(ax_d, "D", x=-0.32)
    ax_e = fig.add_subplot(grid[:, 2])
    draw_movers(ax_e, wide, movers, labels, merged_example_ids(matched, example_ids))
    panel_letter(ax_e, "E", x=-0.75)
    savefig(fig, "fig_precursor_snr_proteoforms")
    plt.close(fig)

    print(f"Consistent movers: {len(movers)} proteoforms paired in >= "
          f"{MIN_CONDITIONS} of {len(conditions)} preps; "
          f"{int(movers['all_up'].sum())} up in all, "
          f"{int(movers['all_down'].sum())} down in all")
    print("Wrote: fig_precursor_snr_proteoforms.{pdf,png}, "
          "precursor_snr_consistent_movers.csv")


if __name__ == "__main__":
    main()
