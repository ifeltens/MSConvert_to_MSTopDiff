"""
precursor_snr.py

Dataset-wide comparison of precursor (MS1) signal-to-noise and intensity between
cleanup methods, for the proteoforms identified in common.

Question (reviewer): is the improved S/N shown for one example protein
(Acyl-CoA-binding protein) a general feature of the bead-based workflows, or a
protein-specific effect?

Approach:
  - identifications  = PrSMs of FDR-confident proteoforms (1% proteoform- and
                       protein-level global FDR) from the ProSightPD .tdReport,
                       same rule as the other identification scripts (see
                       load_confident_proteoform_ids). The .tdReport carries no
                       quantitative tables, so the MS1 signal comes from
                       FLASHDeconv.
  - MS1 signal       = each identified proteoform is mapped onto the FLASHDeconv
                       spectrum-level MS1 observations (<stem>_ms1.tsv, targets
                       only) OF THE SAME RUN by its observed precursor mass
                       (+-MASS_TOL_PPM, allowing +-MAX_ISOTOPE_SHIFT isotope
                       (off-by-one) errors between the two deconvolution engines)
                       and the retention time of its fragmentation scan(s)
                       (+-RT_TOL_MIN). The APEX observation (highest
                       SumIntensity) is used.
                       Spectrum-level observations are used rather than the traced
                       feature table because FLASHDeconv does not assemble every
                       detected mass into a feature -- e.g. the manuscript's
                       example protein is observed in four MCW MS1 scans but has
                       no MCW feature, so feature-level matching would drop it.
  - S/N, intensity   = three readings of that apex observation:
                       * instrument S/N (VendorSNR) -- in the apex MS1 scan, the
                         Orbitrap S/N, (intensity - baseline) / noise, of the
                         tallest isotopic peak of the most abundant charge state.
                         This is the value FreeStyle displays and is how the
                         manuscript's example (Figure 3) was measured by hand; see
                         thermo_noise.py. PRIMARY metric.
                       * FLASHDeconv MassSNR -- an independent, whole-envelope S/N
                         (signal vs unexplained peaks across all charge states).
                       * FLASHDeconv SumIntensity.
  - comparison       = PAIRED, per proteoform: log2(bead / MCW) for every bead
                       condition, over proteoforms identified AND MS1-matched
                       in both runs. Proteoforms that resolve to the same pair of
                       MS1 observations (e.g. positional isomers of one mass) are
                       counted once. Wilcoxon signed-rank vs 0, BH-corrected
                       across the bead conditions.

Caveat: one LC-MS run per condition, so the replication is across proteoforms,
not across injections; the four resuspension buffers per bead type show whether
a shift is reproducible across independent preparations.

Outputs:
  precursor_snr_matched.csv          one row per matched (proteoform x condition)
  precursor_snr_match_rates.csv      identified vs MS1-matched counts per condition
  precursor_snr_paired_summary.csv   per bead condition x metric paired statistics
  fig_precursor_snr.{pdf,png}        scatter vs MCW + log2-ratio distributions

Run:  conda run -n tdms python src/identification/precursor_snr.py
"""
from __future__ import annotations
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from physiochemical_stats import bh_adjust
from proteoform_physiochemical_props import (DATA_DIR, DB, PRSM_QVALUE_MAX,
                                             TABLES_DIR, build_condition_meta,
                                             load_annotation,
                                             load_confident_proteoform_ids,
                                             savefig, style_matplotlib)
from thermo_noise import ScanPeaks, peak_snr, read_scans, top_charge_state_peak

FLASHDECONV_DIR = DATA_DIR / "flashdeconv"
MZML_NOISE_DIR = DATA_DIR / "mzML_noise"   # ThermoRawFileParser --noiseData output

# Hit -> MS1 observation matching tolerances.
MASS_TOL_PPM = 10.0
RT_TOL_MIN = 1.0
ISOTOPE_SPACING = 1.00235      # Da, average isotope spacing of a protein envelope
MAX_ISOTOPE_SHIFT = 1          # allow +-1 off-by-one monoisotopic assignment

REFERENCE = "MCW"
MIN_PAIRS_FOR_TEST = 3
# Conditions drawn as MCW-vs-bead scatter panels (the manuscript's three datasets).
SCATTER_CONDITIONS = ["MagReSyn 0.5% TFA", "Cytiva 0.5% TFA"]
# The manuscript's example protein (Figure 3): Acyl-CoA-binding protein.
EXAMPLE_ACCESSION = "P07108"
EXAMPLE_LABEL = "ACBP"

METRICS = [("Log2VendorSNR", "log$_2$ instrument S/N ratio (bead / MCW)"),
           ("Log2SNR", "log$_2$ FLASHDeconv S/N ratio (bead / MCW)"),
           ("Log2Intensity", "log$_2$ intensity ratio (bead / MCW)")]
# S/N drawn in the MCW-vs-bead scatter panels: the instrument value, i.e. the
# quantity read off in FreeStyle for the manuscript's example (Figure 3).
SCATTER_SNR = "VendorSNR"
MATCH_COLUMNS = ["ChemicalProteoformId", "ObsIndex", "ObsMass", "ObsRT",
                 "ApexIntensity", "ApexSNR", "IsotopeShift", "PpmError"]


def load_hits(con: sqlite3.Connection, file_ids: list[int]) -> pd.DataFrame:
    """One row per FDR-confident hit of a confident proteoform: observed precursor
    mass + the retention-time span of the scan(s) it was identified from."""
    placeholders = ",".join("?" for _ in file_ids)
    q = f"""
        SELECT h.Id AS HitId, h.DataFileId, h.ChemicalProteoformId,
               h.ObservedPrecursorMass,
               MIN(sh.RetentionTime) AS RtMin, MAX(sh.RetentionTime) AS RtMax
        FROM Hit h
        JOIN GlobalQualitativeConfidence g
          ON g.HitId = h.Id AND g.AggregationLevel = 0
        JOIN HitToSpectrum hts        ON hts.HitId = h.Id
        JOIN ScanHeaderToSpectrum s2s ON s2s.SpectrumId = hts.SpectrumId
        JOIN ScanHeader sh            ON sh.Id = s2s.ScanHeaderId
                                     AND sh.DataFileId = h.DataFileId
        WHERE g.GlobalQvalue <= ?
          AND h.DataFileId IN ({placeholders})
        GROUP BY h.Id
    """
    hits = pd.read_sql_query(q, con, params=[PRSM_QVALUE_MAX, *file_ids])
    confident = load_confident_proteoform_ids(con)
    return hits[hits["ChemicalProteoformId"].isin(confident)].reset_index(drop=True)


def load_observations(stem: str) -> pd.DataFrame:
    """Target, spectrum-level MS1 mass observations of one FLASHDeconv run."""
    ms1_path = FLASHDECONV_DIR / f"{stem}_ms1.tsv"
    if not ms1_path.exists():
        raise SystemExit(f"FLASHDeconv output not found: {ms1_path}")
    obs = pd.read_csv(ms1_path, sep="\t", low_memory=False,
                      usecols=["Index", "ScanNum", "TargetDecoyType",
                               "RetentionTime", "MonoisotopicMass", "SumIntensity",
                               "MassSNR", "PeakMZs", "PeakIntensities",
                               "PeakCharges"])
    obs = obs[obs["TargetDecoyType"] == 0].rename(columns={"Index": "ObsIndex"})
    obs = obs.assign(MassSNR=pd.to_numeric(obs["MassSNR"], errors="coerce"))
    return (obs.drop(columns="TargetDecoyType")
            .dropna(subset=["MassSNR"]).reset_index(drop=True))


def match_hits_to_observations(hits: pd.DataFrame, observations: pd.DataFrame,
                               ppm_tol: float = MASS_TOL_PPM,
                               rt_tol_min: float = RT_TOL_MIN,
                               max_isotope_shift: int = MAX_ISOTOPE_SHIFT
                               ) -> pd.DataFrame:
    """Map each identified proteoform onto its apex MS1 observation in one run.

    An observation qualifies for a hit when its retention time lies within
    rt_tol_min of the hit's scan RT span and its monoisotopic mass is within
    ppm_tol of the observed precursor mass after allowing up to
    +-max_isotope_shift isotope spacings. The most intense qualifying observation
    over all of a proteoform's hits is returned (one row per
    ChemicalProteoformId; unmatched proteoforms are omitted).
    """
    obs = observations.sort_values("MonoisotopicMass")
    o_idx = obs["ObsIndex"].to_numpy()
    o_mass = obs["MonoisotopicMass"].to_numpy(float)
    o_rt = obs["RetentionTime"].to_numpy(float)
    o_int = obs["SumIntensity"].to_numpy(float)
    o_snr = obs["MassSNR"].to_numpy(float)
    shifts = np.arange(-max_isotope_shift, max_isotope_shift + 1)

    rows = []
    for hit in hits.itertuples(index=False):
        mass = hit.ObservedPrecursorMass
        halfwidth = max_isotope_shift * ISOTOPE_SPACING + mass * ppm_tol * 1e-6
        lo, hi = np.searchsorted(o_mass, [mass - halfwidth, mass + halfwidth])
        resid = np.abs((o_mass[lo:hi] - mass)[:, None]
                       - shifts[None, :] * ISOTOPE_SPACING)
        ppm = resid.min(axis=1) / mass * 1e6
        in_rt = ((o_rt[lo:hi] >= hit.RtMin - rt_tol_min)
                 & (o_rt[lo:hi] <= hit.RtMax + rt_tol_min))
        cand = np.flatnonzero(in_rt & (ppm <= ppm_tol))
        if cand.size == 0:
            continue
        best = cand[np.argmax(o_int[lo:hi][cand])]
        k = lo + best
        rows.append((hit.ChemicalProteoformId, o_idx[k], o_mass[k], o_rt[k],
                     o_int[k], o_snr[k], int(shifts[resid[best].argmin()]),
                     float(ppm[best])))

    matched = pd.DataFrame(rows, columns=MATCH_COLUMNS)
    return (matched.sort_values("ApexIntensity", ascending=False)
            .drop_duplicates("ChemicalProteoformId")
            .sort_values("ChemicalProteoformId").reset_index(drop=True))


def paired_log2_ratios(matched: pd.DataFrame, reference: str, condition: str,
                       deduplicate: bool = True) -> pd.DataFrame:
    """log2(condition / reference) of S/N and intensity for proteoforms matched in
    BOTH conditions. Proteoforms resolving to the same (reference observation,
    condition observation) pair are one MS1 measurement and are counted once
    (deduplicate=False keeps every proteoform, for callers that group them))."""
    cols = ["ChemicalProteoformId", "ObsIndex", "ApexIntensity", "ApexSNR"]
    cols += [c for c in ("VendorSNR",) if c in matched.columns]
    ref = matched.loc[matched["Condition"] == reference, cols]
    cond = matched.loc[matched["Condition"] == condition, cols]
    pairs = ref.merge(cond, on="ChemicalProteoformId", suffixes=("Ref", "Cond"))
    pairs = pairs[(pairs["ApexSNRRef"] > 0) & (pairs["ApexSNRCond"] > 0)]
    pairs = pairs.assign(
        Log2SNR=np.log2(pairs["ApexSNRCond"] / pairs["ApexSNRRef"]),
        Log2Intensity=np.log2(pairs["ApexIntensityCond"] / pairs["ApexIntensityRef"]))
    if "VendorSNR" in cols:
        # a peak at/below its baseline has no meaningful S/N ratio -> NaN, not dropped
        vendor = pairs[["VendorSNRRef", "VendorSNRCond"]].where(lambda d: d > 0)
        pairs = pairs.assign(
            Log2VendorSNR=np.log2(vendor["VendorSNRCond"] / vendor["VendorSNRRef"]))
    pairs = pairs.sort_values("ChemicalProteoformId")
    if deduplicate:
        pairs = pairs.drop_duplicates(["ObsIndexRef", "ObsIndexCond"])
    return pairs.reset_index(drop=True)


def summarize_paired(pairs: pd.DataFrame, column: str) -> dict:
    """Paired summary of one log2-ratio column: n, median + IQR, fraction of
    proteoforms improved (>0) and a two-sided Wilcoxon signed-rank p vs 0."""
    vals = pairs[column].dropna().to_numpy(float)
    p = float("nan")
    if vals.size >= MIN_PAIRS_FOR_TEST and np.any(vals != 0):
        p = float(stats.wilcoxon(vals).pvalue)
    q25, med, q75 = (np.percentile(vals, [25, 50, 75]) if vals.size
                     else (float("nan"),) * 3)
    return dict(n=int(vals.size), median_log2=float(med), q25_log2=float(q25),
                q75_log2=float(q75), median_fold=float(2.0 ** med),
                frac_improved=float(np.mean(vals > 0)) if vals.size else float("nan"),
                wilcoxon_p=p)


def noise_mzml_path(stem: str) -> Path:
    """The run's ThermoRawFileParser --noiseData mzML (see thermo_noise.py)."""
    path = MZML_NOISE_DIR / f"{stem}.mzML"
    if not path.exists():
        raise SystemExit(f"Noise-bearing mzML not found: {path} (see data/README.md)")
    return path


def vendor_snr_for_matches(matched: pd.DataFrame, observations: pd.DataFrame,
                           scans: dict[int, ScanPeaks]) -> pd.Series:
    """Instrument (FreeStyle-style) S/N per matched proteoform: in its apex MS1
    scan, the S/N of the tallest isotopic peak of the most abundant charge state.
    NaN when the scan or the peak is unavailable."""
    peaks = matched[["ObsIndex"]].merge(observations, on="ObsIndex", how="left")
    values = []
    for row in peaks.itertuples(index=False):
        scan = scans.get(row.ScanNum)
        top = top_charge_state_peak(row.PeakMZs, row.PeakIntensities,
                                    row.PeakCharges)
        if scan is None or top is None:
            values.append(float("nan"))
            continue
        values.append(peak_snr(scan, top[1]))
    return pd.Series(values, index=matched.index, name="VendorSNR")


def adjust_valid_pvalues(pvals: list[float]) -> np.ndarray:
    """BH-adjust the finite p-values only; untested (NaN) entries stay NaN instead
    of turning the whole family NaN."""
    p = np.asarray(pvals, float)
    out = np.full(p.shape, np.nan)
    valid = np.isfinite(p)
    out[valid] = bh_adjust(p[valid].tolist())
    return out


def match_all_conditions(hits: pd.DataFrame,
                         meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the hit -> MS1 matching for every condition's run(s). Returns
    (matched long table, per-condition match-rate table)."""
    multi = meta.loc[meta["FileNames"].map(len) > 1, "Condition"].tolist()
    if multi:
        raise SystemExit("precursor_snr pairs one run per condition; these have "
                         f"several files: {multi}")
    matched_parts, rate_rows = [], []
    for cond in meta.itertuples(index=False):
        for file_id, name in zip(cond.DataFileIds, cond.FileNames):
            file_hits = hits[hits["DataFileId"] == file_id]
            stem = Path(name).stem
            obs = load_observations(stem)
            m = match_hits_to_observations(file_hits, obs)
            apex_scans = set(obs.loc[obs["ObsIndex"].isin(m["ObsIndex"]), "ScanNum"])
            scans = read_scans(noise_mzml_path(stem), apex_scans)
            m = m.assign(VendorSNR=vendor_snr_for_matches(m, obs, scans).to_numpy())
            matched_parts.append(m.assign(Condition=cond.Condition, FileName=name))
            n_ident = file_hits["ChemicalProteoformId"].nunique()
            rate_rows.append(dict(
                Condition=cond.Condition, FileName=name, identified=n_ident,
                matched=len(m), match_rate=round(len(m) / n_ident, 3),
                isotope_shifted=int((m["IsotopeShift"] != 0).sum())))
    return pd.concat(matched_parts, ignore_index=True), pd.DataFrame(rate_rows)


def build_summary(matched: pd.DataFrame, bead_conditions: list[str],
                  example_ids: set[int]) -> tuple[pd.DataFrame, dict]:
    """Paired statistics for every bead condition x metric (BH across conditions
    within a metric), plus where the manuscript's example protein falls."""
    pairs_by_cond = {c: paired_log2_ratios(matched, REFERENCE, c)
                     for c in bead_conditions}
    rows = []
    available = [m for m, _ in METRICS
                 if all(m in pairs.columns for pairs in pairs_by_cond.values())]
    for metric in available:
        recs = []
        for cond, pairs in pairs_by_cond.items():
            rec = dict(Condition=cond, Metric=metric, **summarize_paired(pairs, metric))
            example = pairs[pairs["ChemicalProteoformId"].isin(example_ids)]
            if not example.empty:
                # the example protein's most intense proteoform in the reference run
                top = example.loc[example["ApexIntensityRef"].idxmax(), metric]
                rec[f"{EXAMPLE_LABEL}_log2"] = round(float(top), 3)
                # against the MEASURED ratios: percentileofscore propagates a
                # NaN over the whole array, and this metric keeps NaN by design
                rec[f"{EXAMPLE_LABEL}_percentile"] = round(
                    float(stats.percentileofscore(pairs[metric].dropna(), top)), 1)
            recs.append(rec)
        p_adj_all = adjust_valid_pvalues([r["wilcoxon_p"] for r in recs])
        for rec, p_adj in zip(recs, p_adj_all):
            rows.append({**rec, "wilcoxon_p_BH": float(p_adj)})
    return pd.DataFrame(rows), pairs_by_cond


def draw_scatter(ax, pairs: pd.DataFrame, example_ids: set[int], colour: str,
                 title: str) -> None:
    """Instrument S/N in the reference run (x) vs the bead run (y), log-log."""
    ref_col, cond_col = f"{SCATTER_SNR}Ref", f"{SCATTER_SNR}Cond"
    pairs = pairs[(pairs[ref_col] > 0) & (pairs[cond_col] > 0)]
    if pairs.empty:
        ax.set_title(f"{title}  (no paired proteoforms)", fontsize=10)
        return
    ex = pairs["ChemicalProteoformId"].isin(example_ids).to_numpy()
    ax.scatter(pairs.loc[~ex, ref_col], pairs.loc[~ex, cond_col], s=9,
               color=colour, alpha=0.45, edgecolors="none")
    ax.scatter(pairs.loc[ex, ref_col], pairs.loc[ex, cond_col], s=70,
               marker="*", color="0.1", zorder=3, label=EXAMPLE_LABEL)
    lo = min(pairs[ref_col].min(), pairs[cond_col].min()) * 0.7
    hi = max(pairs[ref_col].max(), pairs[cond_col].max()) * 1.4
    ax.plot([lo, hi], [lo, hi], color="0.3", lw=1, ls="--", zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Precursor S/N, {REFERENCE}")
    ax.set_ylabel(f"Precursor S/N, {title}")
    above = float(np.mean(pairs[cond_col] > pairs[ref_col]))
    ax.set_title(f"{title}  (n={len(pairs)}; {above:.0%} above identity)", fontsize=10)
    if ex.any():
        ax.legend(loc="lower right", frameon=False)


def draw_ratio_violins(ax, pairs_by_cond: dict, meta: pd.DataFrame, metric: str,
                       label: str, example_ids: set[int]) -> None:
    """One violin of paired log2 ratios per bead condition; example protein starred."""
    sub = meta[meta["Condition"].isin(pairs_by_cond)]
    positions = sub["Position"].to_numpy()
    data = [pairs_by_cond[c][metric].to_numpy() for c in sub["Condition"]]
    parts = ax.violinplot(data, positions=positions, widths=0.85,
                          showmedians=True, showextrema=False)
    for body, col in zip(parts["bodies"], sub["Colour"]):
        body.set_facecolor(col); body.set_alpha(0.6)
        body.set_edgecolor("0.3"); body.set_linewidth(0.8)
    parts["cmedians"].set_color("0.15"); parts["cmedians"].set_linewidth(1.4)
    for xi, cond in zip(positions, sub["Condition"]):
        pairs = pairs_by_cond[cond]
        ex = pairs[pairs["ChemicalProteoformId"].isin(example_ids)]
        ax.scatter(np.full(len(ex), xi), ex[metric], s=45, marker="*",
                   color="0.1", zorder=3)
    ax.axhline(0, color="0.3", lw=1, ls="--", zorder=1)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{g} {x}" for g, x in zip(sub["BeadGroup"], sub["XLabel"])],
                       rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(label)
    ax.grid(axis="y", color="0.92", lw=0.7)
    ax.set_axisbelow(True)


def make_figure(pairs_by_cond: dict, meta: pd.DataFrame,
                example_ids: set[int]) -> None:
    fig = plt.figure(figsize=(13, 8.5))
    grid = fig.add_gridspec(2, 6)
    colour = dict(zip(meta["Condition"], meta["Colour"]))
    for i, cond in enumerate(SCATTER_CONDITIONS):
        ax = fig.add_subplot(grid[0, 3 * i:3 * i + 3])
        draw_scatter(ax, pairs_by_cond[cond], example_ids, colour[cond], cond)
    for i, (metric, label) in enumerate(METRICS):
        ax = fig.add_subplot(grid[1, 2 * i:2 * i + 2])
        draw_ratio_violins(ax, pairs_by_cond, meta, metric, label, example_ids)
    fig.suptitle("Precursor S/N and intensity of commonly identified proteoforms, "
                 f"bead cleanup vs {REFERENCE}", y=0.995, fontsize=11)
    fig.tight_layout()
    savefig(fig, "fig_precursor_snr")
    plt.close(fig)


def main() -> None:
    if not DB.exists():
        raise SystemExit(f"Database not found: {DB}")

    style_matplotlib()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        meta = build_condition_meta(con)
        file_ids = sorted({fid for ids in meta["DataFileIds"] for fid in ids})
        hits = load_hits(con, file_ids)
        annot = load_annotation(con)
    finally:
        con.close()

    matched, rates = match_all_conditions(hits, meta)
    matched = matched.merge(annot[["ChemicalProteoformId", "Accession", "Description"]],
                            on="ChemicalProteoformId", how="left")
    has_example = (annot["Accession"].fillna("").str.split(",")
                   .map(lambda accessions: EXAMPLE_ACCESSION in accessions))
    example_ids = set(annot.loc[has_example, "ChemicalProteoformId"])

    bead_conditions = [c for c in meta["Condition"] if c != REFERENCE]
    summary, pairs_by_cond = build_summary(matched, bead_conditions, example_ids)

    matched.to_csv(TABLES_DIR / "precursor_snr_matched.csv", index=False)
    rates.to_csv(TABLES_DIR / "precursor_snr_match_rates.csv", index=False)
    # round the descriptive columns only: p-values span many orders of magnitude
    descriptive = [c for c in summary.select_dtypes("number").columns
                   if not c.startswith("wilcoxon_p")]
    rounded = summary.round({c: 4 for c in descriptive})
    rounded.to_csv(TABLES_DIR / "precursor_snr_paired_summary.csv", index=False)
    make_figure(pairs_by_cond, meta, example_ids)

    pd.set_option("display.width", 220)
    print(f"Hit -> MS1 observation matching (+-{MASS_TOL_PPM:g} ppm, "
          f"+-{MAX_ISOTOPE_SHIFT} isotope, RT +-{RT_TOL_MIN:g} min):\n")
    print(rates.to_string(index=False))
    print(f"\nPaired log2(bead / {REFERENCE}) over commonly identified proteoforms:\n")
    show = summary.copy()
    for col in ("wilcoxon_p", "wilcoxon_p_BH"):
        show[col] = show[col].map(lambda v: f"{v:.2e}")
    print(show.round(3).to_string(index=False))
    print("\nWrote: precursor_snr_matched.csv, precursor_snr_match_rates.csv, "
          "precursor_snr_paired_summary.csv,\n       fig_precursor_snr.{pdf,png}")


if __name__ == "__main__":
    main()
