"""
sds_detection_limit.py

Lowest SDS concentration the ContamSpot assay distinguishes from zero in the
presence of 0.5% TFA, from a dilution series (0 and 0.000156-0.01% SDS, three
spots per level). Signal is the ImageJ mean intensity of a fixed-area ROI.

Two answers:
  1. Triplicate means vs the blank: one-sided Dunnett test of each level against
     0% SDS. The minimum discriminable level is the lowest level at and above
     which every level differs from the blank.
  2. Single-spot detection limit (CLSI EP17 form): LoB = blank mean + t*SD and
     LoD = LoB + t*SD, with SD pooled over all levels (one-way ANOVA residual)
     and t the one-sided 95% quantile on its df. Converted to concentration by
     inverting a four-parameter logistic fit of signal vs concentration.

Outputs:
  contamspot_sds_levels.csv           per level: mean, SD, difference vs blank, Dunnett p
  contamspot_sds_detection_limit.csv  pooled SD, LoB/LoD (signal and % SDS), 4PL fit
  fig_contamspot_sds_lod.{pdf,png}

Run:  conda run -n tdms python src/contamspot/sds_detection_limit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "contamspot" / "contamspot_sds_0p5TFA.csv"
TABLES_DIR = ROOT / "results" / "tables"

sys.path.insert(0, str(ROOT / "src" / "proteoquant"))
from standards_abundance import savefig, style_matplotlib  # noqa: E402

ALPHA = 0.05
SEED = 0                        # Dunnett p-values are Monte Carlo integrals
PCT_TO_UG_PER_ML = 1e4          # % w/v -> ug/mL
SDS_MW = 288.38                 # g/mol
# ImageJ reports Mean to 3 decimals; IntDen / Area must agree with it.
MEAN_TOLERANCE = 1e-3
BLANK_X_FACTOR = 0.35           # blank drawn at this fraction of the lowest level


def load(path: Path = INPUT) -> pd.DataFrame:
    """Columns `sds_pct`, `rep`, `signal`; checks Mean against IntDen / Area."""
    raw = pd.read_csv(path)
    required = {"SDS %", "Rep", "Area", "Mean", "IntDen"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns {sorted(missing)}")
    mismatch = (raw["IntDen"] / raw["Area"] - raw["Mean"]).abs().max()
    if mismatch > MEAN_TOLERANCE:
        raise ValueError(f"Mean disagrees with IntDen / Area by up to {mismatch:.4f}")
    if not (raw["SDS %"] == 0).any():
        raise ValueError("no 0% SDS blank in the dilution series")
    return raw.rename(columns={"SDS %": "sds_pct", "Rep": "rep", "Mean": "signal"})[
        ["sds_pct", "rep", "signal"]]


def pooled_sd(df: pd.DataFrame) -> tuple[float, int]:
    """Within-level SD pooled over all levels, and its degrees of freedom."""
    groups = df.groupby("sds_pct")["signal"]
    dof = len(df) - groups.ngroups
    ss = ((df["signal"] - groups.transform("mean")) ** 2).sum()
    return float(np.sqrt(ss / dof)), int(dof)


def logistic4(c, bottom, top, ec50, hill):
    """Four-parameter logistic in concentration; equals `bottom` at c = 0."""
    c = np.asarray(c, dtype=float)
    ratio = np.divide(ec50, c, out=np.full_like(c, np.inf), where=c > 0)
    return bottom + (top - bottom) / (1 + ratio ** hill)


def inverse_logistic4(signal: float, bottom, top, ec50, hill) -> float:
    """Concentration giving `signal`; NaN outside (bottom, top)."""
    lo, hi = sorted((bottom, top))
    if not lo < signal < hi:
        return np.nan
    return float(ec50 / ((top - bottom) / (signal - bottom) - 1) ** (1 / hill))


def fit_logistic4(df: pd.DataFrame) -> np.ndarray:
    """(bottom, top, ec50, hill) fitted to every spot."""
    nonzero = df.loc[df["sds_pct"] > 0, "sds_pct"]
    p0 = [df.loc[df["sds_pct"] == 0, "signal"].mean(),
          df.loc[df["sds_pct"] == nonzero.max(), "signal"].mean(),
          float(np.exp(np.log(nonzero.unique()).mean())), 1.0]
    params, _ = optimize.curve_fit(logistic4, df["sds_pct"], df["signal"], p0=p0,
                                   maxfev=20_000)
    return params


def level_table(df: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    """Per-level summary with a one-sided Dunnett test of each level against 0%."""
    blank = df.loc[df["sds_pct"] == 0, "signal"].to_numpy()
    levels = sorted(df.loc[df["sds_pct"] > 0, "sds_pct"].unique())
    samples = [df.loc[df["sds_pct"] == c, "signal"].to_numpy() for c in levels]
    dunnett = stats.dunnett(*samples, control=blank, alternative="greater",
                           rng=np.random.default_rng(SEED))

    out = (df.groupby("sds_pct")["signal"].agg(n="size", mean="mean", sd="std")
             .reset_index())
    out["ug_per_mL"] = out["sds_pct"] * PCT_TO_UG_PER_ML
    out["uM"] = out["ug_per_mL"] / SDS_MW * 1e3
    out["diff_vs_blank"] = out["mean"] - blank.mean()
    out["dunnett_p"] = out["sds_pct"].map(dict(zip(levels, dunnett.pvalue)))
    out["dunnett_lower95"] = out["sds_pct"].map(
        dict(zip(levels, dunnett.confidence_interval(1 - alpha).low)))
    out["differs_from_blank"] = out["dunnett_p"] < alpha
    return out


def minimum_discriminable(levels: pd.DataFrame) -> float:
    """Lowest level at and above which every level differs from the blank; NaN if none."""
    nonzero = levels[levels["sds_pct"] > 0].sort_values("sds_pct", ascending=False)
    lowest = np.nan
    for _, row in nonzero.iterrows():
        if not row["differs_from_blank"]:
            break
        lowest = row["sds_pct"]
    return lowest


def detection_limit(df: pd.DataFrame, params: np.ndarray,
                    alpha: float = ALPHA) -> dict:
    """LoB and LoD in signal and % SDS from the pooled SD."""
    sd, dof = pooled_sd(df)
    t = stats.t.ppf(1 - alpha, dof)
    blank = df.loc[df["sds_pct"] == 0, "signal"]
    lob = blank.mean() + t * sd
    lod = lob + t * sd
    groups = [g.to_numpy() for _, g in df.groupby("sds_pct")["signal"]]
    return {
        "blank_mean": blank.mean(), "blank_sd": blank.std(ddof=1),
        "pooled_sd": sd, "pooled_df": dof, "t_quantile": t,
        "levene_p": stats.levene(*groups).pvalue,
        "LoB_signal": lob, "LoD_signal": lod,
        "LoB_sds_pct": inverse_logistic4(lob, *params),
        "LoD_sds_pct": inverse_logistic4(lod, *params),
        "fit_bottom": params[0], "fit_top": params[1],
        "fit_ec50_pct": params[2], "fit_hill": params[3],
    }


def plot(df: pd.DataFrame, levels: pd.DataFrame, params: np.ndarray, lim: dict):
    """Replicate spots, level means +/- SD, the 4PL fit, and LoB / LoD."""
    lowest = levels.loc[levels["sds_pct"] > 0, "sds_pct"].min()
    blank_x = lowest * BLANK_X_FACTOR
    xpos = lambda c: np.where(np.asarray(c) == 0, blank_x, c)  # noqa: E731
    ink, muted, accent = "0.15", "0.55", "#2A6FB0"

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.scatter(xpos(df["sds_pct"]), df["signal"], s=22, color=muted, alpha=0.8,
               edgecolor="white", linewidth=0.5, zorder=3)
    ax.errorbar(xpos(levels["sds_pct"]), levels["mean"], yerr=levels["sd"], fmt="_",
                color=ink, markersize=12, elinewidth=1, capsize=0, zorder=4)
    grid = np.geomspace(lowest * 0.7, levels["sds_pct"].max() * 1.3, 200)
    ax.plot(grid, logistic4(grid, *params), color=accent, lw=2, zorder=2)

    right = grid[-1] * 1.9
    for key, style in (("LoB", ":"), ("LoD", "--")):
        ax.axhline(lim[f"{key}_signal"], color=muted, lw=1, ls=style, zorder=1)
        ax.text(right, lim[f"{key}_signal"], key, va="bottom", ha="right",
                color="0.35", fontsize=9)
    if np.isfinite(lim["LoD_sds_pct"]):
        ax.axvline(lim["LoD_sds_pct"], color=accent, lw=1, ls="--", zorder=1)
        ax.text(lim["LoD_sds_pct"] * 0.92, df["signal"].min(),
                f"{lim['LoD_sds_pct']:.2g}%", ha="right", va="bottom",
                color="0.35", fontsize=9)

    sig = levels[levels["differs_from_blank"]]
    top = (levels["mean"] + levels["sd"]).max()
    ax.scatter(sig["sds_pct"], sig["mean"] + sig["sd"] + 0.04 * top, marker=(6, 2, 0),
               s=30, color=ink, linewidth=1, zorder=5)

    ax.set_xscale("log")
    ticks = [blank_x, *levels.loc[levels["sds_pct"] > 0, "sds_pct"]]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0"] + [f"{c:.3g}" for c in ticks[1:]], rotation=45, ha="right")
    ax.minorticks_off()
    ax.axvline(np.sqrt(blank_x * lowest), color="white", lw=6, zorder=0)
    ax.set_xlabel("SDS (% w/v), in 0.5% TFA")
    ax.set_ylabel("ContamSpot mean intensity")
    ax.grid(axis="y", color="0.92", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(blank_x * 0.7, right)
    fig.tight_layout()
    return fig


def main() -> None:
    if not INPUT.exists():
        raise SystemExit(f"missing {INPUT}\nSee the ContamSpot section of README.md.")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = load()
    levels = level_table(df)
    params = fit_logistic4(df)
    lim = detection_limit(df, params)
    lim["min_discriminable_sds_pct"] = minimum_discriminable(levels)

    levels_path = TABLES_DIR / "contamspot_sds_levels.csv"
    limit_path = TABLES_DIR / "contamspot_sds_detection_limit.csv"
    levels.to_csv(levels_path, index=False)
    pd.DataFrame([lim]).to_csv(limit_path, index=False)

    style_matplotlib()
    fig = plot(df, levels, params, lim)
    savefig(fig, "fig_contamspot_sds_lod")

    pd.set_option("display.width", 200)
    show = levels.copy()
    show["dunnett_p"] = show["dunnett_p"].map(lambda p: "" if pd.isna(p) else f"{p:.3g}")
    show["sds_pct"] = show["sds_pct"].map("{:.3g}".format)
    show = show.round({"ug_per_mL": 2, "mean": 2, "sd": 2, "diff_vs_blank": 2})
    print("=== per level (one-sided Dunnett vs 0% SDS) ===")
    print(show[["sds_pct", "ug_per_mL", "n", "mean", "sd", "diff_vs_blank", "dunnett_p",
                "differs_from_blank"]].to_string(index=False))

    ug = lambda pct: pct * PCT_TO_UG_PER_ML  # noqa: E731
    mind = lim["min_discriminable_sds_pct"]
    print(f"\nMinimum level distinguishable from 0% (triplicate means): "
          f"{mind:.3g}% SDS ({ug(mind):.3g} ug/mL)")
    print(f"Pooled SD {lim['pooled_sd']:.2f} on {lim['pooled_df']} df "
          f"(blank SD {lim['blank_sd']:.2f}, n = 3); Levene p = {lim['levene_p']:.2f}")
    print(f"LoB  signal {lim['LoB_signal']:.1f} -> {lim['LoB_sds_pct']:.2g}% SDS "
          f"({ug(lim['LoB_sds_pct']):.2g} ug/mL)")
    print(f"LoD  signal {lim['LoD_signal']:.1f} -> {lim['LoD_sds_pct']:.2g}% SDS "
          f"({ug(lim['LoD_sds_pct']):.2g} ug/mL), single spot")

    print(f"\nWrote: {levels_path}\n       {limit_path}")
    print("       results/figures/fig_contamspot_sds_lod.{pdf,png}")


if __name__ == "__main__":
    main()
