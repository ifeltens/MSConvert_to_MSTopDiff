"""
standards_cleanup_test.py

Cleanup comparison (MCW vs MagReSyn) for the protein standards: four conditions
x two proteins, from the abundances built by `standards_abundance.py`.

  1. Global permutation test over all eight contrasts, shuffling cleanup labels
     within each preparation set so both proteins of a mixture run move
     together. Primary statistic: number of completely separated contrasts;
     secondary: summed |Cliff's delta|.
  2. The eight contrasts as effect sizes (fold change, Cliff's delta, complete
     separation), without per-contrast p-values.
  3. Pre-specified co-loading tests: mixture vs single-protein preparations,
     pooled per protein (16 vs 16, Mann-Whitney).

README.md (protein-standards section) explains the choice of tests.

Outputs:
  standards_cleanup_effects.csv   the eight cleanup contrasts, effect sizes only
  standards_global_tests.csv      global permutation test + confirmatory tests

Run:  conda run -n tdms python src/proteoquant/standards_cleanup_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = ROOT / "results" / "tables"

# physiochemical_stats lives in src/identification, which is not a package.
sys.path.insert(0, str(ROOT / "src" / "identification"))
from physiochemical_stats import cliffs_delta, delta_magnitude  # noqa: E402

from standards_abundance import (  # noqa: E402
    CHARGE_STATES, DESIGN, ENCODING, PROTEOFORMS, build_long, check_complete,
)

# Smallest reportable p-value is 1/(N_PERM + 1).
N_PERM = 1_000_000
SEED = 0
ARMS = ("MCW", "MagReSyn Hydroxyl")  # (a, b); effects are reported b over a

# Count columns of standards_global_tests.csv, written as integers.
INT_COLUMNS = ("n_contrasts", "n_perm", "n_complete_separations", "hits_n_separations",
               "hits_sum_abs_delta", "n_alone", "n_mixture")


def preparation_set(row: pd.Series) -> str:
    """Name of the row's preparation set: acquisitions differing only in cleanup.

    Both proteins measured on a mixture share one set.
    """
    if row["Analyte"].startswith("Myoglobin + "):
        return f"mix {int(row['Myoglobin_ng'])}:{int(row['Trypsinogen_ng'])}"
    load = row["Myoglobin_ng"] if row["Analyte"] == "Myoglobin" else row["Trypsinogen_ng"]
    return f"{row['Analyte']} {int(load)} ng"


def delta_and_separation(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cliff's delta of b against a, and complete separation, for stacked arms.

    `a` and `b` are (P, n) with one permutation per row, so the observed data is
    just the P = 1 case. Returns two (P,) arrays.
    """
    gt = (b[:, :, None] > a[:, None, :]).sum(axis=(1, 2))
    lt = (b[:, :, None] < a[:, None, :]).sum(axis=(1, 2))
    delta = (gt - lt) / (a.shape[1] * b.shape[1])
    sep = (a.max(1) < b.min(1)) | (b.max(1) < a.min(1))
    return delta, sep


def contrast_arms(long: pd.DataFrame) -> list[dict]:
    """The eight cleanup contrasts, each carrying the acquisitions behind it."""
    out = []
    for desc, protein, _ in PROTEOFORMS:
        sub = long[long["description"] == desc]
        for cond, grp in sub.groupby("Condition", observed=True):
            if grp["Cleanup"].nunique() != len(ARMS):
                continue
            grp = grp.sort_values("file")
            out.append({
                "Protein": protein,
                "Condition": str(cond),
                "prep_set": grp["prep_set"].iloc[0],
                "files": tuple(grp["file"]),
                "values": grp["abundance"].to_numpy(float),
                "is_b": (grp["Cleanup"] == ARMS[1]).to_numpy(),
            })
    return out


def check_shared_acquisitions(contrasts: list[dict]) -> None:
    """Raise unless all contrasts in a preparation set list the same files.

    Each set's permutation is applied to its contrasts by position.
    """
    by_set: dict[str, tuple] = {}
    for c in contrasts:
        files = by_set.setdefault(c["prep_set"], c["files"])
        if files != c["files"]:
            raise ValueError(
                f"preparation set {c['prep_set']!r}: {c['Protein']} {c['Condition']} "
                f"does not share its acquisitions with the set's other contrasts"
            )


def permutation_nulls(contrasts: list[dict], n_perm: int = N_PERM,
                      seed: int = SEED) -> dict:
    """Observed and null statistics, one shared permutation per preparation set.

    Returns per-contrast observed `delta` and `sep`, and the (n_perm,) null
    arrays `null_abs_delta` (summed |delta|) and `null_sep` (count of complete
    separations).
    """
    check_shared_acquisitions(contrasts)
    rng = np.random.default_rng(seed)
    n_runs = {c["prep_set"]: len(c["values"]) for c in contrasts}
    # int8 indices to save memory (8 runs per set)
    perms = {
        name: np.argsort(rng.random((n_perm, n)), axis=1).astype(np.int8)
        for name, n in sorted(n_runs.items())
    }

    obs_delta, obs_sep = [], []
    null_delta = np.zeros(n_perm)
    null_sep = np.zeros(n_perm, dtype=int)

    for c in contrasts:
        v, is_b = c["values"], c["is_b"]
        d_obs, s_obs = delta_and_separation(v[None, ~is_b], v[None, is_b])
        obs_delta.append(float(d_obs[0]))
        obs_sep.append(bool(s_obs[0]))

        idx = perms[c["prep_set"]]
        n_b = int(is_b.sum())
        d_null, s_null = delta_and_separation(v[idx[:, n_b:]], v[idx[:, :n_b]])
        null_delta += np.abs(d_null)
        null_sep += s_null

    return {"delta": obs_delta, "sep": obs_sep,
            "null_abs_delta": null_delta, "null_sep": null_sep}


def global_permutation_test(contrasts: list[dict], n_perm: int = N_PERM,
                            seed: int = SEED) -> dict:
    """Test of no cleanup effect in any contrast, by permutation within sets."""
    nulls = permutation_nulls(contrasts, n_perm, seed)
    null_delta, null_sep = nulls["null_abs_delta"], nulls["null_sep"]
    stat_delta = float(np.sum(np.abs(nulls["delta"])))
    stat_sep = int(np.sum(nulls["sep"]))
    return {
        "test": "cleanup, global permutation",
        "n_contrasts": len(contrasts),
        "n_perm": n_perm,
        # headline statistic
        "n_complete_separations": stat_sep,
        "p_n_separations": float((1 + np.sum(null_sep >= stat_sep)) / (n_perm + 1)),
        "expected_separations_under_null": float(null_sep.mean()),
        "hits_n_separations": int(np.sum(null_sep >= stat_sep)),
        # secondary statistic
        "sum_abs_delta": stat_delta,
        "p_sum_abs_delta": float((1 + np.sum(null_delta >= stat_delta)) / (n_perm + 1)),
        "hits_sum_abs_delta": int(np.sum(null_delta >= stat_delta)),
    }


def cleanup_effects(contrasts: list[dict]) -> pd.DataFrame:
    """The eight contrasts as effect sizes (no p-values)."""
    rows = []
    for c in contrasts:
        v, is_b = c["values"], c["is_b"]
        a, b = v[~is_b], v[is_b]
        delta, sep = delta_and_separation(v[None, ~is_b], v[None, is_b])
        med_a, med_b = float(np.median(a)), float(np.median(b))
        rows.append({
            "Protein": c["Protein"],
            "Condition": c["Condition"],
            "n_MCW": int((~is_b).sum()),
            "n_MagReSyn": int(is_b.sum()),
            "median_MCW": med_a,
            "median_MagReSyn": med_b,
            "fold_MagReSyn_over_MCW": (med_b / med_a) if med_a else np.nan,
            "cliffs_delta": float(delta[0]),
            "magnitude": delta_magnitude(float(delta[0])),
            "complete_separation": bool(sep[0]),
            "favors": ("MagReSyn" if delta[0] > 0
                       else "MCW" if delta[0] < 0 else "neither"),
        })
    return pd.DataFrame(rows)


def confirmatory_coloading(long: pd.DataFrame) -> pd.DataFrame:
    """Mixture vs single-protein preparations, pooled per protein (Mann-Whitney)."""
    rows = []
    for desc, protein, _ in PROTEOFORMS:
        sub = long[long["description"] == desc]
        in_mix = sub["Condition"].astype(str).str.contains("in mix")
        alone, mixed = sub.loc[~in_mix, "abundance"], sub.loc[in_mix, "abundance"]
        res = stats.mannwhitneyu(mixed, alone, alternative="two-sided")
        delta = cliffs_delta(res.statistic, len(mixed), len(alone))
        rows.append({
            "test": "co-loading (mixture vs alone), pooled",
            "Protein": protein,
            "n_alone": len(alone), "n_mixture": len(mixed),
            "median_alone": float(alone.median()),
            "median_mixture": float(mixed.median()),
            "fold_mixture_over_alone": float(mixed.median() / alone.median()),
            "cliffs_delta": delta,
            "magnitude": delta_magnitude(delta),
            "p": float(res.pvalue),
        })
    return pd.DataFrame(rows)


def main() -> None:
    if not CHARGE_STATES.exists():
        raise SystemExit(
            f"missing {CHARGE_STATES}\nRun ProteoQuant first -- see the "
            f"protein-standards section of README.md."
        )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    charges = pd.read_csv(CHARGE_STATES, encoding=ENCODING)
    design = pd.read_csv(DESIGN)
    long = build_long(charges, design)
    check_complete(long, design)
    long["prep_set"] = long.apply(preparation_set, axis=1)

    contrasts = contrast_arms(long)
    effects = cleanup_effects(contrasts)
    glob = global_permutation_test(contrasts)
    confirm = confirmatory_coloading(long)

    effects_path = TABLES_DIR / "standards_cleanup_effects.csv"
    global_path = TABLES_DIR / "standards_global_tests.csv"
    effects.to_csv(effects_path, index=False)
    combined = pd.concat([pd.DataFrame([glob]), confirm], ignore_index=True)
    # Int64 so NaN-padded count columns are written as integers
    combined = combined.astype({col: "Int64" for col in INT_COLUMNS})
    combined.to_csv(global_path, index=False)

    pd.set_option("display.width", 220)
    print("=== global permutation test: does cleanup affect recovery anywhere? ===")
    print(f"  {glob['n_contrasts']} contrasts, {glob['n_perm']:,} permutations of the cleanup "
          f"label within each preparation set")
    print(f"  PRIMARY  complete separations  {glob['n_complete_separations']} of "
          f"{glob['n_contrasts']}   p = {glob['p_n_separations']:.2e}")
    print(f"           expected under the null {glob['expected_separations_under_null']:.2f}; "
          f"{glob['hits_n_separations']:,} of {glob['n_perm']:,} permutations reached it")
    print(f"  second   summed |Cliff's delta| {glob['sum_abs_delta']:.2f} of "
          f"{glob['n_contrasts']}   p = {glob['p_sum_abs_delta']:.2e} "
          f"({glob['hits_sum_abs_delta']:,} hits)")

    print("\n=== the eight cleanup contrasts, as effect sizes (no p-values) ===")
    show = effects.copy()
    for col in ("median_MCW", "median_MagReSyn"):
        show[col] = show[col].map("{:.2e}".format)
    show["fold"] = show["fold_MagReSyn_over_MCW"].round(2)
    show["delta"] = show["cliffs_delta"].round(2)
    print(show[["Protein", "Condition", "median_MCW", "median_MagReSyn", "fold", "delta",
                "magnitude", "complete_separation", "favors"]].to_string(index=False))

    print("\n=== pre-specified confirmatory test: co-loading ===")
    cshow = confirm.copy()
    cshow["fold"] = cshow["fold_mixture_over_alone"].round(1)
    cshow["delta"] = cshow["cliffs_delta"].round(2)
    cshow["p"] = cshow["p"].map("{:.2e}".format)
    print(cshow[["Protein", "n_alone", "n_mixture", "fold", "delta", "magnitude",
                 "p"]].to_string(index=False))

    print(f"\nWrote: {effects_path}")
    print(f"       {global_path}")


if __name__ == "__main__":
    main()
