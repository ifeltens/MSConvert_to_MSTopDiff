"""
standards_abundance.py

Recovered abundance of myoglobin and trypsinogen across every cleanup condition
of the MCW vs MagReSyn standards study, from ProteoQuant output in
data/proteoquant/.

  - abundance  = sum of `xic_area` over charge states that passed the envelope
                 fit and fall in KEEP_CHARGES (choice explained in README.md)
  - conditions = config/standards_design.csv, inner-joined on the RAW basename
  - a replicate with no fitted kept charge state has abundance 0; it is drawn
    as an open marker at the panel floor and counted in `n_no_fit`

Outputs:
  fig_standards_abundance.{pdf,png}   per-replicate abundance by condition
  standards_abundance.csv            per-condition medians, spread, completeness

Run:  conda run -n tdms python src/proteoquant/standards_abundance.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CHARGE_STATES = DATA_DIR / "proteoquant" / "standards_charge_states.csv"
DESIGN = ROOT / "config" / "standards_design.csv"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"

FIG_EXTS = ("pdf", "png")

# .NET writes a BOM; pandas' default reader keeps it on the first column name.
ENCODING = "utf-8-sig"

# Repo palette (src/identification/proteoform_physiochemical_props.py):
# MCW green, MagReSyn red.
COLOR = {"MCW": "#5AAF46", "MagReSyn Hydroxyl": "#ED645A"}
CLEANUP_ORDER = ["MCW", "MagReSyn Hydroxyl"]
CLEANUP_LABEL = {"MCW": "MCW", "MagReSyn Hydroxyl": "MagReSyn"}

# (ProteoQuant description, protein, design load column)
PROTEOFORMS = [
    ("Myo_noM", "Myoglobin", "Myoglobin_ng"),
    ("Tryp_disulfides", "Trypsinogen", "Trypsinogen_ng"),
]

# Charge states summed per proteoform.
KEEP_CHARGES = {
    "Myo_noM": range(14, 28),          # z14-z27
    "Tryp_disulfides": range(12, 18),  # z12-z17
}

# Conditions in load order, single-protein preparations before the mixtures.
COND_ORDER = ["400 ng alone", "600 ng alone", "400 ng in mix", "600 ng in mix"]

FS_PANEL, FS_LABEL, FS_TICK, FS_LEGEND = 18, 13, 11.5, 11.5
DODGE = 0.18          # horizontal offset of the two cleanups within a condition
JITTER = 0.055        # horizontal replicate scatter


def style_matplotlib() -> None:
    """Match the house style: Arial, Type 42 so text stays editable in a PDF."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def savefig(fig, stem: str) -> None:
    """Save to every FIG_EXTS under results/figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in FIG_EXTS:
        fig.savefig(FIGURES_DIR / f"{stem}.{ext}", dpi=150, bbox_inches="tight")


def condition_label(row: pd.Series, load_col: str) -> str:
    """'<load> ng alone' / '<load> ng in mix' for one acquisition."""
    where = "in mix" if row["Analyte"].startswith("Myoglobin + ") else "alone"
    return f"{int(row[load_col])} ng {where}"


def collapse_charges(charges: pd.DataFrame, desc: str) -> pd.DataFrame:
    """Sum one proteoform's passing charge states in KEEP_CHARGES, per file.

    Returns `file`, `abundance` and `n_charge_states`. Files with no passing
    charge state get abundance 0.
    """
    sub = charges[charges["description"] == desc]
    keep = sub[sub["passed_filter"] & sub["charge_state"].isin(KEEP_CHARGES[desc])]
    agg = keep.groupby("file").agg(abundance=("xic_area", "sum"),
                                   n_charge_states=("charge_state", "size"))
    return (agg.reindex(sub["file"].unique(), fill_value=0)
               .rename_axis("file").reset_index())


def build_long(charges: pd.DataFrame, design: pd.DataFrame) -> pd.DataFrame:
    """One row per (acquisition, loaded protein), inner-joined to the design."""
    frames = []
    for desc, protein, load_col in PROTEOFORMS:
        df = collapse_charges(charges, desc).merge(
            design, left_on="file", right_on="File", validate="1:1"
        )
        df = df[df[load_col] > 0].copy()
        df["description"] = desc
        df["Protein"] = protein
        # apply() on an empty frame returns a DataFrame, so handle it separately
        df["Condition"] = (df.apply(condition_label, axis=1, load_col=load_col)
                           if len(df) else pd.Series(dtype=object))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def check_complete(long: pd.DataFrame, design: pd.DataFrame) -> None:
    """Exit unless `long` has a row for every (acquisition, loaded protein)."""
    expected = int((design["Myoglobin_ng"] > 0).sum() + (design["Trypsinogen_ng"] > 0).sum())
    if len(long) != expected:
        raise SystemExit(
            f"expected {expected} (acquisition, protein) rows, got {len(long)} -- "
            f"is data/proteoquant/ in step with config/standards_design.csv?"
        )


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    """Per (proteoform, condition, cleanup): median, spread and completeness."""
    rows = []
    for (desc, protein, cond, cleanup), grp in long.groupby(
        ["description", "Protein", "Condition", "Cleanup"], sort=False
    ):
        area = grp["abundance"]
        fitted = area[area > 0]
        n_kept = len(KEEP_CHARGES[desc])
        rows.append(
            {
                "Protein": protein,
                "Condition": cond,
                "Cleanup": cleanup,
                "n": len(area),
                "n_no_fit": int((area == 0).sum()),
                "median_area": area.median(),
                "min_area": area.min(),
                "max_area": area.max(),
                # spread over the fitted replicates; undefined if none fitted
                "fold_spread": (fitted.max() / fitted.min()) if len(fitted) else np.nan,
                "median_charge_states": grp["n_charge_states"].median(),
                # fitted charge-state cells over the cells the kept range offers
                "charge_completeness": grp["n_charge_states"].sum() / (n_kept * len(grp)),
            }
        )
    out = pd.DataFrame(rows)
    out["Condition"] = pd.Categorical(out["Condition"], COND_ORDER, ordered=True)
    return out.sort_values(["Protein", "Condition", "Cleanup"]).reset_index(drop=True)


def draw_panel(ax, sub: pd.DataFrame, y_floor: float) -> None:
    """Per-replicate abundance for one proteoform, cleanups dodged side by side."""
    rng = np.random.default_rng(0)  # fixed jitter, so the figure is reproducible

    for x, cond in enumerate(COND_ORDER):
        for sign, cleanup in zip((-1, 1), CLEANUP_ORDER):
            grp = sub[(sub["Condition"] == cond) & (sub["Cleanup"] == cleanup)]
            if grp.empty:
                continue
            center = x + sign * DODGE
            area = grp["abundance"].to_numpy(dtype=float)
            color = COLOR[cleanup]

            # unfitted runs: hollow markers at the panel floor
            zero = area <= 0
            drawn = np.where(zero, y_floor, area)
            xs = center + rng.uniform(-JITTER, JITTER, size=len(area))

            if (~zero).any():
                ax.scatter(xs[~zero], drawn[~zero], s=26, color=color,
                           alpha=0.85, edgecolor="white", linewidth=0.5, zorder=3)
            if zero.any():
                ax.scatter(xs[zero], drawn[zero], s=26, facecolor="none",
                           edgecolor=color, linewidth=0.9, zorder=3)

            # median of all replicates, unfitted ones at the floor
            med = np.median(np.where(zero, y_floor, area))
            ax.plot([center - 0.13, center + 0.13], [med, med],
                    color=color, lw=2.2, solid_capstyle="butt", zorder=4)

    ax.set_xticks(range(len(COND_ORDER)))
    # load above preparation ("400 ng" / "alone") so the labels fit at FS_TICK
    ax.set_xticklabels([c.replace("ng ", "ng\n", 1) for c in COND_ORDER], fontsize=FS_TICK)
    ax.set_yscale("log")
    ax.set_ylim(y_floor / 2.2, None)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.grid(axis="y", color="0.92", lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def make_figure(long: pd.DataFrame):
    """Two panels: myoglobin and trypsinogen, shared conventions."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    for ax, (desc, protein, _), letter in zip(axes, PROTEOFORMS, "AB"):
        sub = long[long["description"] == desc]
        # floor for unfitted runs, below the smallest fitted value
        positive = sub.loc[sub["abundance"] > 0, "abundance"]
        y_floor = positive.min() / 6 if len(positive) else 1.0
        draw_panel(ax, sub, y_floor)
        ax.set_title(protein, fontsize=FS_LABEL, fontweight="bold", pad=8)
        ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontsize=FS_PANEL,
                fontweight="bold", ha="left", va="bottom")

    axes[0].set_ylabel("Recovered abundance (XIC area)", fontsize=FS_LABEL)

    handles = [Line2D([], [], marker="o", ls="", color=COLOR[c], markersize=6,
                      label=CLEANUP_LABEL[c]) for c in CLEANUP_ORDER]
    handles.append(Line2D([], [], marker="o", ls="", markerfacecolor="none",
                          markeredgecolor="0.35", markersize=6,
                          label="no envelope fit"))
    # inside panel B, in the empty space below the in-mix trypsinogen points
    axes[1].legend(handles=handles, fontsize=FS_LEGEND, frameon=False,
                   loc="lower right")

    fig.tight_layout()
    return fig


def main() -> None:
    if not CHARGE_STATES.exists():
        raise SystemExit(
            f"missing {CHARGE_STATES}\nRun ProteoQuant first -- see the "
            f"protein-standards section of README.md."
        )

    style_matplotlib()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    charges = pd.read_csv(CHARGE_STATES, encoding=ENCODING)
    design = pd.read_csv(DESIGN)

    long = build_long(charges, design)
    check_complete(long, design)

    table = summarize(long)
    table_path = TABLES_DIR / "standards_abundance.csv"
    table.to_csv(table_path, index=False)

    pd.set_option("display.width", 200)
    for desc, protein, _ in PROTEOFORMS:
        kept = KEEP_CHARGES[desc]
        print(f"{protein}: keeping z{min(kept)}-z{max(kept)} of the quantified envelope")
    print()
    shown = table.copy()
    for col in ("median_area", "min_area", "max_area"):
        shown[col] = shown[col].map(lambda v: f"{v:.2e}")
    shown["fold_spread"] = shown["fold_spread"].round(1)
    shown["charge_completeness"] = (shown["charge_completeness"] * 100).round(0)
    print(shown.to_string(index=False))

    fig = make_figure(long)
    savefig(fig, "fig_standards_abundance")
    plt.close(fig)

    print(f"\nWrote: {FIGURES_DIR / 'fig_standards_abundance.pdf'}")
    print(f"       {FIGURES_DIR / 'fig_standards_abundance.png'}")
    print(f"       {table_path}")


if __name__ == "__main__":
    main()
