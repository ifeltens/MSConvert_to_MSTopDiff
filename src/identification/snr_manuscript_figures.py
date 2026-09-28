"""
snr_manuscript_figures.py

The two manuscript figures of the precursor S/N analysis, assembled from the
panels of precursor_snr.py / precursor_snr_figure.py.

fig3_lysate (main text, Figure 3)
  A  MS1 total-ion chromatograms of the three publication datasets (MCW,
     MagReSyn 0.5% TFA, Cytiva 0.5% TFA), read from the raw files' scan
     annotations. Drawn as three stacked axes sharing ONE x- and y-scale rather
     than as offset traces on one axis, so every trace is read against true ticks.
  B  RAW instrument S/N of every identified, MS1-matched proteoform in each of
     the nine runs, INCLUDING the MCW reference. Unpaired: each run contributes
     its own proteoforms (n above each violin).
  C  S/N change vs intensity change per commonly identified proteoform
  D  the most consistent gainers / losers across preparations, by name

figS_precursor_snr (supporting information)
  A-B  RAW distributions of FLASHDeconv S/N and apex intensity, drawn as
       Figure 3B (whose instrument S/N panel they complement).
  C-E  instrument S/N, FLASHDeconv S/N and apex intensity as PAIRED
       log2(bead / MCW) ratios over the proteoforms identified in both runs.
  The working figures star the manuscript's example protein; these manuscript
  figures do not (MARK_EXAMPLE_PROTEIN).

Inputs : results/tables/precursor_snr_matched.csv   (run precursor_snr.py first)
         data/mzML_noise/<run>.mzML                  (TIC; see data/README.md)
Outputs: fig3_lysate.{pdf,png}, figS_precursor_snr.{pdf,png}
         fig3_tic_traces.csv              the TIC traces (whole run; panel A shows
                                          the TIC_XLIM_MIN window)
         precursor_snr_raw_summary.csv    per run x metric: n, median, quartiles

Run:  conda run -n tdms python src/identification/snr_manuscript_figures.py
"""
from __future__ import annotations
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.text import Text

from precursor_snr import (METRICS, REFERENCE, SCATTER_CONDITIONS,
                           draw_ratio_violins, noise_mzml_path, paired_log2_ratios)
from precursor_snr_figure import (INK, METRIC, MIN_CONDITIONS, MUTED,
                                  bead_conditions, consistent_movers, draw_driver,
                                  draw_movers, load_matched,
                                  merged_example_ids, panel_letter, ratio_matrix)
from proteoform_physiochemical_props import (DB, TABLES_DIR, build_condition_meta,
                                             savefig, style_matplotlib)
from thermo_noise import read_tic

TIC_CONDITIONS = [REFERENCE, *SCATTER_CONDITIONS]
TIC_SCALE = 1e10
TIC_XLIM_MIN = (0, 40)          # proteins elute within 40 min of the 60 min run
# The working figures star the manuscript's example protein (ACBP); the manuscript
# figures do not single it out. It still appears as an ordinary row of Figure 3D.
MARK_EXAMPLE_PROTEIN = False
# Figure 3 is sized in inches so the heatmap rows fit their 10 pt labels: font
# sizes are absolute, so a smaller figure means smaller panels with unchanged text.
FIG3_SIZE_IN = (11.2, 12.2)
FIG3_HEIGHT_RATIOS = [5.2, 3.3, 3.3]     # TIC row, then the two lower rows
FIG3_WIDTH_RATIOS = [6.0, 5.4]           # B/C column, heatmap column
# Figure 3 font sizes (pt): condition / protein names and the legend ("name") and
# B's per-run counts stay smaller than tick and axis labels.
FIG3_FS = dict(letter=16, label=12.5, tick=11.5, name=10, count=9)
# Raw (un-paired) metrics, in the same order as precursor_snr.METRICS. The first
# is Figure 3B; the other two open the SI figure.
RAW_METRICS = [("VendorSNR", "Instrument S/N"),
               ("ApexSNR", "FLASHDeconv S/N"),
               ("ApexIntensity", "Apex MS1 intensity")]
RAW_TITLE = "All identified proteoforms in each run (n above)"
SI_TEXT_SCALE = 1.3             # every font size in the SI figure, relative to Fig. 3


def log10_by_condition(matched: pd.DataFrame, column: str, conditions: list[str],
                       require_all: bool = True) -> dict[str, np.ndarray]:
    """log10 of `column` for every run (positive, finite values only).

    A whole run without usable values is an input error (require_all, the default).
    For a SUBSET of proteoforms -- the example protein -- a run can legitimately
    have none (e.g. no instrument S/N for its peak there): require_all=False omits
    that run instead of aborting the figure."""
    out = {}
    for cond in conditions:
        vals = matched.loc[matched["Condition"] == cond, column].to_numpy(float)
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if vals.size == 0:
            if require_all:
                raise SystemExit(f"No usable {column} values for condition {cond}")
            continue
        out[cond] = np.log10(vals)
    return out


def load_tic_traces(meta: pd.DataFrame) -> pd.DataFrame:
    """MS1 TIC of each TIC_CONDITIONS run: Condition, RetentionTimeMin, TIC."""
    files = meta.set_index("Condition")["FileNames"]
    parts = []
    for cond in TIC_CONDITIONS:
        minutes, tic = read_tic(noise_mzml_path(Path(files[cond][0]).stem))
        parts.append(pd.DataFrame({"Condition": cond, "RetentionTimeMin": minutes,
                                   "TIC": tic}))
    return pd.concat(parts, ignore_index=True)


def draw_tic(fig, spec, traces: pd.DataFrame, meta: pd.DataFrame):
    """Stacked TIC traces sharing one x- and y-scale. Returns the top axis."""
    info = meta.set_index("Condition")
    axes = spec.subgridspec(len(TIC_CONDITIONS), 1, hspace=0).subplots(
        sharex=True, sharey=True)
    for ax, cond in zip(axes, TIC_CONDITIONS):
        trace = traces[traces["Condition"] == cond]
        ax.plot(trace["RetentionTimeMin"], trace["TIC"] / TIC_SCALE,
                color=info.loc[cond, "Colour"], lw=0.9)
        ax.text(0.995, 0.86, info.loc[cond, "BeadGroup"], transform=ax.transAxes,
                ha="right", va="top", fontsize=11, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    # one explicit limit for the shared y-axis, from the tallest trace in the window
    shown = traces[traces["RetentionTimeMin"].between(*TIC_XLIM_MIN)]
    axes[0].set_ylim(0, shown["TIC"].max() / TIC_SCALE * 1.05)
    axes[0].yaxis.set_major_locator(MultipleLocator(1))
    exponent = int(np.log10(TIC_SCALE))
    axes[len(axes) // 2].set_ylabel(f"Total ion current (×10$^{{{exponent}}}$)")
    axes[-1].set_xlim(*TIC_XLIM_MIN)
    axes[-1].set_xlabel("Retention time (min)")
    return axes[0]


def draw_raw_violins(ax, values: dict[str, np.ndarray], meta: pd.DataFrame,
                     label: str, example: dict[str, np.ndarray],
                     count_colour: str = MUTED) -> None:
    """One violin of raw log10 values per run (reference included), n above."""
    positions = meta["Position"].to_numpy()
    data = [values[c] for c in meta["Condition"]]
    parts = ax.violinplot(data, positions=positions, widths=0.85,
                          showmedians=True, showextrema=False)
    for body, col in zip(parts["bodies"], meta["Colour"]):
        body.set_facecolor(col); body.set_alpha(0.6)
        body.set_edgecolor("0.3"); body.set_linewidth(0.8)
    parts["cmedians"].set_color("0.15"); parts["cmedians"].set_linewidth(1.4)
    for xi, cond, vals in zip(positions, meta["Condition"], data):
        stars = example.get(cond, np.empty(0))
        ax.scatter(np.full(stars.size, xi), stars, s=45, marker="*", color=INK,
                   zorder=3)
        ax.text(xi, 1.01, f"{vals.size}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, color=count_colour)
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{int(v)}}}$"))
    ax.set_xticks(positions)
    ax.set_xticklabels(meta["Condition"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(label)
    ax.grid(axis="y", color="0.92", lw=0.7)
    ax.set_axisbelow(True)


def raw_summary(matched: pd.DataFrame, conditions: list[str]) -> pd.DataFrame:
    """Per run x raw metric: n, median and quartiles (linear units)."""
    rows = []
    for column, _ in RAW_METRICS:
        for cond, logs in log10_by_condition(matched, column, conditions).items():
            q25, med, q75 = np.percentile(10.0 ** logs, [25, 50, 75])
            rows.append(dict(Condition=cond, Metric=column, n=int(logs.size),
                             median=med, q25=q25, q75=q75))
    return pd.DataFrame(rows)


def arrange_figure3_letters(fig, ax_a, ax_b, ax_c, ax_d) -> None:
    """Align Figure 3's panel letters: A, B and C in one column at the leftmost of
    their positions; D at the left edge of its longest protein name; B and D level
    (at the higher of the two); C level with the top of its legend.

    Runs the constrained layout once and then freezes it, so moving the letters
    cannot shift the panels they label."""
    fig.canvas.draw()
    fig.set_layout_engine("none")
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    letters = {k: next(t for t in ax.texts if t.get_text() == k)
               for k, ax in zip("ABCD", (ax_a, ax_b, ax_c, ax_d))}
    xy = {k: to_fig.transform(t.get_transform().transform(t.get_position()))
          for k, t in letters.items()}
    left = min(xy[k][0] for k in "ABC")
    row_names = [t for t in ax_d.get_yticklabels() if t.get_text()]
    d_left = to_fig.transform(
        (min(t.get_window_extent(renderer).x0 for t in row_names), 0))[0]
    bd_top = max(xy["B"][1], xy["D"][1])
    legend_top = to_fig.transform(
        ax_c.get_legend().get_window_extent(renderer).get_points())[1, 1]
    place = {"A": (left, xy["A"][1]), "B": (left, bd_top),
             "C": (left, legend_top), "D": (d_left, bd_top)}
    for k, text in letters.items():
        text.set_transform(fig.transFigure)
        text.set_position(place[k])
    letters["C"].set_va("top")


def enlarge_figure3_text(fig, ax_b, ax_c, ax_d) -> None:
    """Readable text sizes for Figure 3, overriding the working figures' smaller
    ones. The rotated condition names and the protein names of D stay a step
    smaller than the rest: they are long, and D's must fit its heatmap rows."""
    letters = set("ABCD")
    for ax in fig.axes:                 # includes the TIC stack and the colour bar
        ax.tick_params(labelsize=FIG3_FS["tick"])
        ax.xaxis.label.set_size(FIG3_FS["label"])
        ax.yaxis.label.set_size(FIG3_FS["label"])
        for text in ax.texts:           # panel letters, TIC bead names, B's counts
            if text.get_text() in letters:
                text.set_fontsize(FIG3_FS["letter"])
            elif ax is ax_b:
                text.set_fontsize(FIG3_FS["count"])
            else:
                text.set_fontsize(FIG3_FS["label"])
    for ax in (ax_b, ax_d):
        ax.tick_params(axis="x", labelsize=FIG3_FS["name"])
    ax_d.tick_params(axis="y", labelsize=FIG3_FS["name"])
    # at this size no corner of C is free of points: the legend goes above it
    handles, names = ax_c.get_legend_handles_labels()
    ax_c.legend(handles, names, loc="lower left", bbox_to_anchor=(0, 1.01),
                frameon=False, fontsize=FIG3_FS["name"], handletextpad=0.2,
                borderaxespad=0)


def make_figure3(matched: pd.DataFrame, meta: pd.DataFrame, traces: pd.DataFrame,
                 example_ids: set[int], labels: pd.Series) -> pd.DataFrame:
    """Main-text Figure 3. Returns the consistent-movers table it draws from."""
    colours = bead_conditions()
    pairs = {c: paired_log2_ratios(matched, REFERENCE, c) for c in SCATTER_CONDITIONS}
    wide = ratio_matrix(matched, list(colours), METRIC)
    movers = consistent_movers(wide, MIN_CONDITIONS)

    fig = plt.figure(figsize=FIG3_SIZE_IN, layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=FIG3_HEIGHT_RATIOS,
                            width_ratios=FIG3_WIDTH_RATIOS)
    ax_a = draw_tic(fig, grid[0, :], traces, meta)
    panel_letter(ax_a, "A", x=-0.075)
    ax_b = fig.add_subplot(grid[1, 0])
    column, label = RAW_METRICS[0]
    draw_raw_violins(ax_b, log10_by_condition(matched, column, meta["Condition"].tolist()),
                     meta, label, {}, count_colour=INK)
    panel_letter(ax_b, "B", x=-0.2)
    ax_c = fig.add_subplot(grid[2, 0])
    draw_driver(ax_c, pairs, colours, example_ids)
    panel_letter(ax_c, "C")
    ax_d = fig.add_subplot(grid[1:, 1])
    draw_movers(ax_d, wide, movers, labels, merged_example_ids(matched, example_ids))
    panel_letter(ax_d, "D", x=-0.95)
    for ax in (ax_c, ax_d):             # the manuscript figure carries no subtitles
        for loc in ("left", "center", "right"):
            ax.set_title("", loc=loc)
    enlarge_figure3_text(fig, ax_b, ax_c, ax_d)
    arrange_figure3_letters(fig, ax_a, ax_b, ax_c, ax_d)
    savefig(fig, "fig3_lysate")
    plt.close(fig)
    return movers


def make_si_figure(matched: pd.DataFrame, meta: pd.DataFrame,
                   example_ids: set[int]) -> None:
    """SI figure: raw per-run distributions (top; instrument S/N is Figure 3B)
    over paired ratios (bottom)."""
    conditions = meta["Condition"].tolist()
    beads = [c for c in conditions if c != REFERENCE]
    pairs = {c: paired_log2_ratios(matched, REFERENCE, c) for c in beads}
    # the example protein's raw values; its proteoform ids can share one signal
    example_rows = (matched[matched["ChemicalProteoformId"].isin(example_ids)]
                    .drop_duplicates(["Condition", "ObsIndex"]))

    fig = plt.figure(figsize=(14.5, 9), layout="constrained")
    grid = fig.add_gridspec(2, 6)       # two wide raw panels over three ratio panels
    top = [fig.add_subplot(grid[0, 3 * i:3 * i + 3]) for i in range(2)]
    bottom = [fig.add_subplot(grid[1, 2 * i:2 * i + 2]) for i in range(3)]
    letters = iter("ABCDE")
    for ax, (column, label) in zip(top, RAW_METRICS[1:]):
        stars = log10_by_condition(example_rows, column, conditions, require_all=False)
        draw_raw_violins(ax, log10_by_condition(matched, column, conditions), meta,
                         label, stars)
        ax.set_title(RAW_TITLE, fontsize=9, color=INK, pad=14 * SI_TEXT_SCALE)
        panel_letter(ax, next(letters), x=-0.11)
    for ax, (metric, label) in zip(bottom, METRICS):
        draw_ratio_violins(ax, pairs, meta, metric, label, example_ids)
        ax.set_title("Proteoforms identified in both runs, paired to MCW",
                     fontsize=9, color=INK)
        panel_letter(ax, next(letters), x=-0.24)
    # the panels reuse the working figures' font sizes; enlarge all text for the SI
    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize() * SI_TEXT_SCALE)
    savefig(fig, "figS_precursor_snr")
    plt.close(fig)


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"Database not found: {DB}")
    matched, _, example_ids, labels = load_matched()
    if not MARK_EXAMPLE_PROTEIN:
        example_ids = set()
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        meta = build_condition_meta(con)
    finally:
        con.close()

    style_matplotlib()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    traces = load_tic_traces(meta)
    traces.to_csv(TABLES_DIR / "fig3_tic_traces.csv", index=False)
    summary = raw_summary(matched, meta["Condition"].tolist())
    summary.round(2).to_csv(TABLES_DIR / "precursor_snr_raw_summary.csv", index=False)

    movers = make_figure3(matched, meta, traces, example_ids, labels)
    make_si_figure(matched, meta, example_ids)

    pd.set_option("display.width", 200)
    print("Raw per-run medians (all identified, MS1-matched proteoforms):\n")
    print(summary.pivot(index="Condition", columns="Metric", values="median")
          .reindex(meta["Condition"])[[c for c, _ in RAW_METRICS]]
          .round(1).to_string())
    print(f"\nFigure 3D: {len(movers)} proteoforms paired in >= {MIN_CONDITIONS} preps")
    print("Wrote: fig3_lysate.{pdf,png}, figS_precursor_snr.{pdf,png}, "
          "fig3_tic_traces.csv, precursor_snr_raw_summary.csv")


if __name__ == "__main__":
    main()
