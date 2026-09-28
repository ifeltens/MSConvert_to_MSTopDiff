# PAC for TDP

## Overview

This repository contains the custom Python used to support a study from the
Drown lab on bead-assisted **p**rotein **a**ggregation **c**apture (PAC) as a
sample-cleanup approach for **t**op-**d**own **p**roteomics (TDP). The code
accompanies the associated publication and is provided as-is to make the
analysis reproducible.

## Repository layout

```
.
├── config/
│   ├── experimental_design.csv     # sample → cleanup/resuspension/include map
│   ├── standards_design.csv        # protein standards: sample → cleanup/analyte/load
│   └── myo_tryp_targets.csv        # ProteoQuant target list for those standards
├── data/                           # inputs — mostly git-ignored; see data/README.md
│   ├── raw/  mzML/  mzML_noise/  flashdeconv/  go/
│   ├── proteoquant/                # ProteoQuant quantification of the standards (CSVs tracked)
│   ├── contamspot/                 # ContamSpot SDS dilution series (ImageJ)
│   └── *.tdReport
├── src/
│   ├── deconvolution/              # FLASHDeconv mass deconvolution
│   ├── modifications/              # MSTopDiff Δmass modification analysis
│   ├── identification/             # ProSightPD .tdReport identifications
│   ├── proteoquant/                # protein-standard quantification
│   └── contamspot/                 # ContamSpot SDS detection limit
├── tests/                          # pytest unit tests (synthetic data)
└── results/
    ├── figures/                    # publication figures (.pdf + .png), tracked
    └── tables/                     # summary/stat tables (bulky dumps git-ignored)
```

The code is grouped into five independent analysis pipelines under `src/`:

**`src/deconvolution/`** — FLASHDeconv mass deconvolution

| Script | Purpose |
| ------ | ------- |
| `run_FLASHDeconv.ps1`, `run_FLASHDeconv_parallel.ps1` | Run FLASHDeconv over a folder of mzML (serial / one-thread-per-file parallel). |
| `flashdeconv_summary.py` | Summarize FLASHDeconv deconvolution-FDR output (confident-mass yield, Qscore distributions) across spectrum-level `*_ms1.tsv` files. |
| `filter_features.py` | Filter FLASHDeconv feature TSVs to confident masses (drop decoys, q-value ≤ 5%, ≥3 charge states) for re-running MSTopDiff. |

**`src/modifications/`** — MSTopDiff Δmass modification analysis

| Script | Purpose |
| ------ | ------- |
| `mstopdiff_compare.py` | Build the MSTopDiff Δmass modification figures (per-condition intensity×count histograms, relative-abundance bars and heatmap). |
| `mstopdiff_unannotated.py` | Classify detected Δmass peaks as known / off-by-one satellite / isotope / unannotated and quantify the unexplained fraction. |
| `mstopdiff_config.py` | Shared dataset registry (auto-discovers MSTopDiff exports, labels/colours them from `config/experimental_design.csv`); imported by the two scripts above. |

**`src/identification/`** — ProSightPD `.tdReport` identifications

| Script | Purpose |
| ------ | ------- |
| `proteoform_physiochemical_props.py` | Calculate biochemical properties (GRAVY, pI, aromaticity, instability) for FDR-confident proteoforms pulled directly from a ProSightPD `.tdReport`, labeled by cleanup condition. |
| `physiochemical_stats.py` | Test whether the physiochemical property distributions (mass, pI, GRAVY) vary by cleanup method — by bead type and by condition — with effect sizes (shares the data pipeline of `proteoform_physiochemical_props.py`). |
| `shared_proteoforms.py` | Compare identification scores of proteoforms shared across sample-cleanup conditions from a ProSightPD `.tdReport`. |
| `identification_table.py` | Manuscript Table 1: proteins and proteoforms (unique, annotated-proteoform search, subsequence search) identified per cleanup condition. |
| `go_enrichment.py` | Gene Ontology comparison of the proteins recovered by each cleanup method (goatools), with a focused test of membrane / transmembrane protein recovery. |
| `go_method_comparison.py` | Method-vs-method GO comparison: do the methods enrich the same terms (overlap / correlation of their database-background enrichments), and do they recover different proportions of a term once genes are weighted by their number of proteoforms. |
| `precursor_snr.py` | Dataset-wide paired comparison of precursor (MS1) S/N and intensity for commonly identified proteoforms, bead cleanups vs MCW (identifications from the `.tdReport`, MS1 signal from FLASHDeconv, instrument S/N from the raw files). |
| `precursor_snr_figure.py` | Per-proteoform companion figure to `precursor_snr.py`: ranked S/N changes, S/N vs intensity change, reproducibility across preparations, and the most consistent gainers / losers by name. |
| `snr_manuscript_figures.py` | Assembles the two manuscript figures of the S/N analysis: main-text Figure 3 (MS1 TIC traces + S/N vs intensity, reproducibility, consistent movers) and the SI figure (raw per-run distributions incl. MCW over the paired ratios). |
| `bead_comparison.py` | Bead-vs-bead comparison of precursor S/N and intensity: Friedman test across the eight bead preparations with Kendall's W, and every pairwise paired comparison with the rank-biserial effect size. |
| `thermo_noise.py` | Reads the Orbitrap per-peak noise / baseline from a ThermoRawFileParser `--noiseData` mzML and returns the instrument (FreeStyle-style) S/N of a peak; imported by `precursor_snr.py`. |

**`src/proteoquant/`** — protein-standard quantification (ProteoQuant)

| Script | Purpose |
| ------ | ------- |
| `standards_abundance.py` | Recovered abundance of the myoglobin and trypsinogen standards across every cleanup condition, one point per preparation, summing a trimmed charge range so the measurement stays comparable between strong and weak runs. |
| `standards_cleanup_test.py` | The cleanup comparison: eight contrasts reported as effect sizes, plus a single global permutation test of whether cleanup matters at all, since at four preparations per arm per-contrast correction cannot resolve anything. Also the pre-specified co-loading tests. |

**`src/contamspot/`** — ContamSpot SDS assay

| Script | Purpose |
| ------ | ------- |
| `sds_detection_limit.py` | Lowest SDS concentration the ContamSpot assay distinguishes from zero in 0.5% TFA: Dunnett test of each dilution against the blank, plus a single-spot LoB/LoD from a four-parameter logistic calibration. |

Each script reads inputs from `data/` and `config/` and writes figures/tables to
`results/`, resolved relative to the repository root, so they can be run from
anywhere. Inputs (raw data and the `.tdReport`) are not included — see
[`data/README.md`](data/README.md).

---

## Requirements

* Python 3.12 or later

Install the dependencies with conda:

```bash
conda env create -f environment.yml      # loose pins, latest compatible
conda activate tdms
```

For an exact reproduction of the published analysis, recreate the pinned
environment instead:

```bash
conda env create -f environment.lock.yml
```

---

## Reproducing the analysis

### Data flow

```
 data/raw/  (Thermo .raw)                 data/<...>.tdReport  (ProSightPD search)
     │  MSConvert (ProteoWizard)                    │
     ▼                                             ▼
 data/mzML/                              ┌──────────────────────────────────────┐
     │  FLASHDeconv                      │ src/identification/                    │
     │  (src/deconvolution/run_*.ps1)    │   shared_proteoforms.py                │
     ▼                                   │   proteoform_physiochemical_props.py   │
 data/flashdeconv/                       │   physiochemical_stats.py              │
   ├─ <stem>.tsv      (features)         └──────────────────┬─────────────────────┘
   └─ <stem>_ms1.tsv  (spectra, q-vals)                     ▼
     │  filter_features.py                              results/
     ▼
 data/flashdeconv/filtered/<stem>_conf.tsv
     │  MSTopDiff (GUI)
     ▼
 data/flashdeconv/mstopdiff/<stem>_conf_mstopdiff.csv
     │  mstopdiff_compare.py / mstopdiff_unannotated.py
     ▼
 results/   (figures + tables)
```

### Steps

Steps marked **(external)** are run outside this repo; place their outputs under
`data/` as shown (see [`data/README.md`](data/README.md)). The Python steps read
`data/`/`config/` and write `results/`.

1. **(external)** Acquire the `.raw` files → `data/raw/`.
2. **(external)** Convert `.raw` → `.mzML` with MSConvert (ProteoWizard) → `data/mzML/`.
3. **(external)** Deconvolve with FLASHDeconv → `data/flashdeconv/`
   (`src/deconvolution/run_FLASHDeconv.ps1` or `run_FLASHDeconv_parallel.ps1`;
   edit the in-script paths for your machine).
4. `flashdeconv_summary.py` — deconvolution-FDR QC (yield, Qscore).
5. `filter_features.py` — write confident features → `data/flashdeconv/filtered/`.
6. **(external)** Run MSTopDiff (GUI) on the filtered features with the parameters
   in the [MSTopDiff section](#mstopdiff-modification-analysis) →
   `data/flashdeconv/mstopdiff/`.
7. `mstopdiff_compare.py` and `mstopdiff_unannotated.py` — Δmass figures/tables.
8. **(external)** ProSightPD search of the `.raw` files → the `.tdReport` in `data/`.
9. `shared_proteoforms.py`, `proteoform_physiochemical_props.py`,
   `physiochemical_stats.py` — identification + physiochemical analysis.
10. **(external, one-off)** Download the Gene Ontology resources into `data/go/`
    (see [`data/README.md`](data/README.md)), then `go_enrichment.py` — GO /
    membrane-protein comparison of the proteins recovered by each method, and
    `go_method_comparison.py` — method-vs-method, proteoform-weighted GO comparison.
11. **(external)** Export MS1 scans with the instrument noise data using
    ThermoRawFileParser (≥ 1.4.0) → `data/mzML_noise/` (command in
    [`data/README.md`](data/README.md)), then `precursor_snr.py` — dataset-wide
    precursor S/N comparison (also needs the `.tdReport` from step 8 and the
    `*_ms1.tsv` tables from step 3).

The Python steps (4, 5, 7, 9–11) can be run individually, or together once `data/`
is populated:

```bash
make all          # runs every Python step (override the interpreter with PY=...)
make identification   # just the .tdReport analyses; see the Makefile for targets
make test             # unit tests (synthetic data; no inputs required)
```

`make` invokes `conda run -n tdms python …`; without `make`, run the commands
under each script's **Running** heading below.

### Software versions

The published results were produced with:

| Software | Version |
| -------- | ------- |
| Python | 3.12.13 |
| NumPy | 2.5.0 |
| pandas | 3.0.3 |
| SciPy | 1.18.0 |
| matplotlib | 3.11.0 |
| matplotlib-venn | 1.1.2 |
| seaborn | 0.13.2 |
| Biopython | 1.87 |
| goatools | 1.6.5 |
| Gene Ontology (`go-basic.obo`) | releases/2026-07-26 |
| GOA human annotations (`goa_human.gaf`) | generated 2026-05-21 |
| UniProt transmembrane annotations (REST API) | fetched 2026-09-18 |
| FLASHDeconv (OpenMS) | 3.5.0 |
| MSConvert (ProteoWizard) | 3.0.25326-3a190dc |
| MSTopDiff | 1.1.0 |
| ThermoRawFileParser | 1.4.0 |
| ProSightPD | 4.2 |

Python package versions are pinned exactly in `environment.lock.yml`.

---

## Proteoform physiochemical properties (`proteoform_physiochemical_props.py`)

Pulls FDR-confident proteoform sequences **directly from a ProSightPD
`.tdReport`** (a SQLite database) and calculates several biochemical properties
for each, across **all** sample-cleanup conditions grouped by bead type. This
replaces the earlier workflow of reading sequences from a hand-exported TDreport
hit-report CSV.

### Calculated properties

* **Average mass (kDa):** proteoform mass. The DB's `AverageMass` column is only
  ~40 % populated (placeholder `18.0153` Da otherwise), so the fully-populated
  `MonoisotopicMass` is used instead; the two differ by ~0.06 % at these sizes
  (immaterial on a kDa axis).
* **GRAVY (Grand Average of Hydropathicity):** overall hydrophobicity/hydrophilicity of a protein.
* **Isoelectric Point (pI):** the pH at which the protein carries no net charge.
* **Aromaticity** and **Instability Index** are also computed into the CSV/summary
  (not plotted).

GRAVY / pI / aromaticity / instability depend only on the bare amino-acid
sequence; modifications (stored separately in `ModificationHash`) are ignored.
Selenocysteine (`U`) is substituted with `C` for those calculations only —
Biopython's hydropathy and instability tables have no `U` — and a `ContainsU`
flag marks any affected proteoforms (the original sequence is preserved).

Histones dominate this dataset (roughly half the confident proteoforms), so
every summary and figure is produced **twice**: once for all confident
proteoforms and once **excluding histones**. A proteoform is classed as a
histone (`IsHistone` column) when a comma-delimited entry of its description
starts with "Histone" — which excludes "Non-histone chromosomal protein HMG-…".

### Inputs

Uses the shared inputs — the `.tdReport` in `data/` and
`config/experimental_design.csv` (see [Repository layout](#repository-layout) and
[`data/README.md`](data/README.md)). Identification uses the same
`ChemicalProteoformId` identity and confidence rule as `shared_proteoforms.py`:
a proteoform is FDR-confident when it passes 1% global FDR at the proteoform
level and its protein entry passes 1% global FDR at the protein level
(`load_confident_proteoform_ids()`). This is the set TDViewer lists for the
`.tdReport`.

Conditions and their left-to-right order, colours and bead-type grouping are set
by the `CONDITIONS` list (all nine included files: MCW, then the MagReSyn and
Cytiva resuspension series).

### Outputs

| File | Description |
| ---- | ----------- |
| `proteoform_physiochemical_props.csv` | One row per unique proteoform: properties + `IsHistone` + per-condition presence |
| `proteoform_physiochemical_props_long.csv` | Tidy table, one row per proteoform × condition |
| `physiochemical_summary.csv` | Per-condition × per-property summary statistics (all proteoforms) |
| `physiochemical_summary_nohistone.csv` | Per-condition × per-property summary statistics, histones excluded |
| `fig_physiochemical_props.{pdf,png}` | Panel A: average mass, pI and GRAVY stacked, one violin per condition grouped by bead type (all proteoforms) |
| `fig_physiochemical_props_nohistone.{pdf,png}` | Same stacked panel, histones excluded |

The figures use **violin plots** (kernel-density) rather than box plots because
the pI distribution is strongly bimodal, which a box plot hides. The script also
prints per-condition summary statistics to the console.

### Running

```bash
conda run -n tdms python src/identification/proteoform_physiochemical_props.py
```

---

## Testing properties by cleanup method (`physiochemical_stats.py`)

Tests whether the property distributions (average mass, pI, GRAVY) **vary by
cleanup method**, reusing the exact FDR-confident dataset assembled by
`proteoform_physiochemical_props.py` (imported via its shared `load_dataset()`).

Two groupings are tested — **bead type** (MCW vs MagReSyn vs Cytiva, resuspensions
pooled) and **all nine conditions** — each on all proteoforms and with histones
excluded, for each property.

**Key caveat:** a proteoform's property value is a fixed attribute of its
sequence; methods differ only in *which* proteoforms they detect, and the
detected sets overlap heavily. The groups are therefore not independent and the
tests are **descriptive**. With hundreds of proteoforms per group, p-values are
tiny for even trivial differences, so the **effect sizes** (η² for the omnibus,
Cliff's δ for pairwise) are what matter.

Battery (scipy only): Kruskal–Wallis omnibus + η²; pairwise Mann–Whitney U +
Cliff's δ; pairwise two-sample Kolmogorov–Smirnov (distribution shape).
Pairwise p-values are Benjamini–Hochberg corrected within each
grouping × subset × property family.

### Outputs

| File | Description |
| ---- | ----------- |
| `physiochemical_stats_omnibus.csv` | One row per grouping × subset × property: K–W H, p, η² |
| `physiochemical_stats_pairwise.csv` | One row per pairwise comparison: Cliff's δ, MWU & KS p (raw + BH) |

### Running

```bash
conda run -n tdms python src/identification/physiochemical_stats.py
```

---

## Shared proteoforms across conditions (`shared_proteoforms.py`)

Compares the `kelleher_negLog_pScore` of proteoforms that are identified across a
chosen set of sample-cleanup conditions, using a ProSightPD `.tdReport` (a SQLite
database) as the source of identifications.

The study background is a single HeLa lysate prepared with different cleanup
approaches. The script compares three conditions by default:

| Condition          | Cleanup            | Resuspension      |
| ------------------ | ------------------ | ----------------- |
| MCW                | MCW                | 5% ACN, 0.1% FA   |
| Cytiva 0.5% TFA    | Cytiva Carboxyl    | 0.5% TFA          |
| MagReSyn 0.5% TFA  | MagReSyn Hydroxyl  | 0.5% TFA          |

Key analysis decisions (see the module docstring for details):

* **Proteoform identity** = `ChemicalProteoformId` (sequence + modifications + mass).
* **Identified** = 1% global FDR at the proteoform and protein levels
  (`load_confident_proteoform_ids()`).
* **Per-condition score** = the best (maximum) `kelleher_negLog_pScore` over that
  proteoform's FDR-passing hits (PrSM-level q-value ≤ 0.01) in that condition's files.
* **"Shared"** = identified in *every* compared condition.

### Inputs

Uses the shared inputs — the `.tdReport` in `data/` and
`config/experimental_design.csv` (see [Repository layout](#repository-layout) and
[`data/README.md`](data/README.md)). The design has columns
`Name, Cleanup, Resuspension, Include`; rows with `Include == FALSE` (e.g. files
acquired with a different method) are dropped. To compare different conditions,
edit the `CONDITIONS_OF_INTEREST` list in the script.

### Outputs

| File | Description |
| ---- | ----------- |
| `shared_proteoforms_wide.csv` | Proteoform × condition matrix of max negLog P-scores |
| `shared_proteoforms_long.csv` | Tidy table, one row per proteoform × condition |
| `per_sample_score_summary.csv` | Per-condition summary statistics |
| `identification_membership.csv` | Presence/absence of every proteoform per condition |
| `fig_score_distribution.{pdf,png}` | Box/strip plot of scores per condition |
| `fig_score_heatmap.{pdf,png}` | Clustered heatmap (proteoform × condition) |
| `fig_score_paired.{pdf,png}` | Paired lines: same proteoform across conditions |
| `fig_venn_identifications.{pdf,png}` | Venn diagram of identified proteoform sets |

The script also prints a summary to the console, including a **Friedman test**
across conditions and **pairwise Wilcoxon signed-rank** tests on the shared
proteoforms.

### Running

```bash
conda run -n tdms python src/identification/shared_proteoforms.py
```

---

## Identification counts, Table 1 (`identification_table.py`)

Counts proteins and proteoforms per cleanup condition for manuscript Table 1,
using the same confident proteoform set as the other identification scripts
(1% global FDR at the proteoform and protein levels; the set TDViewer lists).
A proteoform is identified in a condition when it has a PrSM in that run, and is
attributed to the annotated-proteoform or subsequence search by the ProSightPD
result set the PrSM came from.

| Column | Description |
| ------ | ----------- |
| `Proteins` | Distinct protein accessions (entries passing protein-level FDR) |
| `UniqueProteoforms` | Distinct proteoforms identified by either search |
| `AnnotatedProteoforms` | Identified by the annotated-proteoform search |
| `SubsequenceProteoforms` | Identified by the subsequence search (overlaps the annotated count) |
| `SubsequenceOnlyProteoforms` | Identified by the subsequence search only; Annotated + SubsequenceOnly = Unique |

The final `Total unique` row counts distinct entries across all conditions. Row
order follows `TABLE_CONDITIONS` in the script.

### Outputs

| File | Description |
| ---- | ----------- |
| `table1_identifications.csv` | One row per condition plus the `Total unique` row |

### Running

```bash
conda run -n tdms python src/identification/identification_table.py
```

---

## GO comparison of recovered proteins (`go_enrichment.py`)

Asks whether the cleanup methods recover different **classes of protein** — in
particular whether the SDS-compatible bead workflows preferentially recover
membrane proteins. Works at the protein level: a protein counts as recovered by a
condition when any of its FDR-confident proteoforms is identified there (the same
identification set as `proteoform_physiochemical_props.py`, imported via
`load_dataset()`). A proteoform consistent with several database entries counts
towards each.

1. **GO enrichment per condition** ([goatools](https://github.com/tanghaibao/goatools);
   Fisher's exact test, Benjamini–Hochberg FDR, annotation counts propagated up the
   ontology) against two backgrounds:
   * `database` — every protein entry in the `.tdReport` search database: what
     top-down proteomics of this lysate recovers at all;
   * `study` — every protein identified by *any* condition: what one method
     recovers preferentially over the others.
2. **Focused membrane test.** Per condition, the fraction of proteins annotated
   to GO *membrane* (GO:0016020, propagated) and the fraction with ≥ 1 UniProt
   transmembrane segment. Because the per-method protein sets overlap heavily they
   are not independent samples, so each bead condition is tested against MCW on
   the **discordant** proteins only (those found by exactly one of the two
   methods): Fisher's exact test of annotation × method, BH-corrected across the
   bead conditions.

### Inputs

The shared `.tdReport` and design, plus `data/go/` (see
[`data/README.md`](data/README.md)): `go-basic.obo`, `goa_human.gaf`, and
`uniprot_topology.tsv`, which is fetched from the UniProt REST API on first run
and cached (so later runs are offline and reproducible).

### Outputs

| File | Description |
| ---- | ----------- |
| `go_enrichment_results.csv` | Significant (FDR < 0.05) terms per condition × background, with counts and fold enrichment |
| `go_membrane_summary.csv` | Per-condition annotation fractions + discordant-protein Fisher tests vs MCW |
| `go_protein_annotations.csv` | One row per identified protein: annotation flags + per-condition presence |
| `go_resources.csv` | Ontology / annotation versions used |
| `fig_go_membrane.{pdf,png}` | GO membrane vs UniProt transmembrane fraction per condition, against the search database; `*` = discordant-protein Fisher test vs MCW, BH p < 0.05 (for the response to reviewers) |

### Running

```bash
conda run -n tdms python src/identification/go_enrichment.py
```

---

## Method-vs-method GO comparison (`go_method_comparison.py`)

`go_enrichment.py` tests each method's protein set against a background. This
script compares the methods **with each other**, two ways:

* **A. Do the methods enrich the same terms?** Each condition is tested against
  the search database (goatools, as above, keeping every tested term). Methods are
  then compared by the Jaccard overlap of their significantly enriched terms and
  by the Spearman correlation of fold enrichment over every term enriched
  anywhere. Significance depends on list size, so the correlation is the
  power-independent view.
* **B. Proteoform-weighted contrasts.** Set-based enrichment counts a histone
  gene with 70 proteoforms the same as a protein seen once, although histones are
  about half of all identified proteoforms. Here each gene carries its number of
  distinct FDR-confident proteoforms per condition. For each contrast (every bead
  condition vs MCW; pooled MagReSyn vs Cytiva; pooled TFA vs FA), each gene gets
  the log2 ratio of its share of the two arms' proteoforms (pseudocount 1), and
  every GO term with ≥ 5 genes is tested with a two-sided Mann–Whitney test of its
  genes' ratios against the other genes (a competitive gene-set test; BH FDR per
  contrast × namespace). The same test is repeated with presence/absence in place
  of proteoform counts, to show what the weighting changes.

Caveats: one run per condition, so the test is between genes, not replicates,
and correlated genes within a term (e.g. histone variants) make competitive
tests anti-conservative. Read the FDRs as a ranking and the proteoform-share
columns as the effect size.

### Outputs

| File | Description |
| ---- | ----------- |
| `go_term_concordance.csv` | Per condition pair: Jaccard of significant terms, Spearman of fold enrichment |
| `go_term_sharing.csv` | Per term enriched anywhere: which conditions and how many |
| `go_method_contrasts.csv` | Every tested term × contrast × weighting: proteoform share of each arm, rank-biserial effect, P, FDR |
| `go_proteoform_share.csv` | % of detected genes vs % of proteoforms per condition for selected terms (nucleosome, ribosome, membrane, …) |
| `fig5_go_method_comparison.{pdf,png}` | Main text Figure 5: (A) most significant enriched cellular-component terms vs the search database (near-duplicate gene sets skipped; colour = log2 fold enrichment, size = % of proteins), (B) term-concordance matrix, (C) genes vs proteoforms per condition |
| `figS_go_method_contrasts.{pdf,png}` | Supporting information: contrast heatmap (proteoform-weighted log2 share; `*` / `+` = FDR < 0.05, proteoform-weighted / presence) |

### Running

```bash
conda run -n tdms python src/identification/go_method_comparison.py
```

---

## Dataset-wide precursor S/N (`precursor_snr.py`)

Asks whether a difference in precursor signal-to-noise between cleanup methods is
a **general** feature of the dataset or specific to individual proteins. The
`.tdReport` carries no quantitative tables, so identifications come from the
`.tdReport` and the MS1 signal from FLASHDeconv.

* **S/N definitions.** Three readings are taken at each proteoform's apex MS1
  scan. The **primary** one is the *instrument* S/N (`VendorSNR`): the Orbitrap
  S/N, (intensity − baseline) / noise, of the tallest isotopic peak of the most
  abundant charge state — the value FreeStyle displays on a peak, which is how
  the manuscript's example was measured by hand. The per-peak noise and baseline
  are read from a ThermoRawFileParser `--noiseData` mzML by `thermo_noise.py`.
  FLASHDeconv's `MassSNR` (a whole-envelope S/N across all charge states) is
  reported alongside as an independent definition, plus `SumIntensity`.
* **Matching.** Each FDR-confident proteoform is mapped onto the spectrum-level
  FLASHDeconv MS1 observations (`<stem>_ms1.tsv`, targets only) **of the same
  run**: observed precursor mass ± `MASS_TOL_PPM` (10 ppm), allowing ±
  `MAX_ISOTOPE_SHIFT` (1) isotope spacing for off-by-one monoisotopic assignments
  between the two deconvolution engines, and retention time within ± `RT_TOL_MIN`
  (1 min) of its fragmentation scan(s). The **apex** observation (highest
  `SumIntensity`) supplies the S/N (`MassSNR`) and intensity. Spectrum-level
  observations are used rather than the traced feature table because FLASHDeconv
  does not assemble every detected mass into a feature.
* **Comparison.** Paired, per proteoform: log2(bead / MCW) for every bead
  condition, over proteoforms identified **and** MS1-matched in both runs.
  Proteoforms that resolve to the same pair of MS1 observations (e.g. positional
  isomers of one mass) are counted once. Two-sided Wilcoxon signed-rank vs 0,
  BH-corrected across the bead conditions. The manuscript's example protein
  (Acyl-CoA-binding protein, `EXAMPLE_ACCESSION`) is located within each
  distribution (its log2 ratio and percentile).

**Caveat:** there is one LC-MS run per condition, so replication is across
proteoforms, not injections; the four resuspension buffers per bead type indicate
whether a shift is reproducible across independent preparations.

### Outputs

| File | Description |
| ---- | ----------- |
| `precursor_snr_matched.csv` | One row per matched proteoform × condition (apex mass, RT, intensity, S/N, isotope shift, ppm error) |
| `precursor_snr_match_rates.csv` | Identified vs MS1-matched proteoform counts per condition |
| `precursor_snr_paired_summary.csv` | Per bead condition × metric: n, median/IQR log2 ratio, fraction improved, Wilcoxon p (raw + BH), example-protein ratio and percentile |
| `fig_precursor_snr.{pdf,png}` | S/N scatter vs MCW for the two 0.5 % TFA bead datasets + log2-ratio distributions (S/N and intensity) for all bead conditions |

### Per-proteoform figure (`precursor_snr_figure.py`)

Reads `precursor_snr_matched.csv` (so run `precursor_snr.py` first) and asks how
the instrument S/N differs **across** proteoforms rather than on average:

| Panel | Shows |
| ----- | ----- |
| A, B | Every commonly identified proteoform ranked by its log2 S/N ratio (bead / MCW) for the two 0.5 % TFA bead datasets; ± 2-fold band shaded, shares gaining / losing > 2-fold annotated, example protein starred |
| C | S/N change vs intensity change per proteoform (dashed = equal change), with Spearman ρ |
| D | Spearman correlation of the per-proteoform S/N changes between the eight independent bead preparations |
| E | The most consistent gainers and losers among proteoforms paired in ≥ `MIN_CONDITIONS` (6) of 8 preparations, by name |

Proteoforms that resolve to the same MCW MS1 observation (e.g. two IDs of one
mass) are one signal and are merged into a single row for panels D and E. Bead
type keeps the manuscript colours wherever a mark stands for a bead type;
log-ratios therefore use a purple–orange diverging scale (neutral midpoint)
rather than red–blue, so a ratio's sign is never confused with a bead type.

Outputs `fig_precursor_snr_proteoforms.{pdf,png}` and
`precursor_snr_consistent_movers.csv` (every proteoform paired in ≥ 6
preparations: n, median log2 ratio, preparations up, per-condition ratios).

### Manuscript figures (`snr_manuscript_figures.py`)

Assembles the two figures used in the manuscript from the panels above (it reuses
their drawing functions, so the panels are identical to the working figures).

**`fig3_lysate` — main text Figure 3**

| Panel | Shows |
| ----- | ----- |
| A | MS1 total-ion chromatograms (0–40 min) of the three publication datasets (MCW, MagReSyn 0.5 % TFA, Cytiva 0.5 % TFA), read from each spectrum's scan-start-time / total-ion-current annotations in `data/mzML_noise/` by `thermo_noise.read_tic()` |
| B | **Raw** instrument S/N of every identified, MS1-matched proteoform in each of the nine runs, including MCW (log scale; n above each violin) |
| C | S/N change vs intensity change per commonly identified proteoform |
| D | The most consistent gainers / losers across preparations, by name |

Panel A draws three stacked axes sharing **one** x- and y-scale rather than
offsetting three traces on a single axis, so every trace is read against true tick
values. The shared limit comes from the tallest trace (the early injection peak),
which is shown in full rather than clipped.

**`figS_precursor_snr` — supporting information**

| Panels | Show |
| ------ | ---- |
| A–B | **Raw** distributions of FLASHDeconv S/N and apex MS1 intensity, drawn like Figure 3B (which shows the instrument S/N). Unpaired: each run contributes its own proteoforms |
| C–E | Instrument S/N, FLASHDeconv S/N and apex intensity as **paired** log2(bead / MCW) ratios over proteoforms identified in both runs |

The working figures star the manuscript's example protein; the manuscript figures
do not single it out (`MARK_EXAMPLE_PROTEIN = False`), though it still appears as an
ordinary row of Figure 3D. Figure 3 is sized in inches (`FIG3_SIZE_IN`) so the
heatmap rows fit their 10 pt labels — font sizes are absolute, so resizing the
figure resizes the panels without changing the text. Also writes
`fig3_tic_traces.csv` (the whole-run traces; panel A shows the `TIC_XLIM_MIN`
window) and `precursor_snr_raw_summary.csv` (per run × metric: n, median,
quartiles).

### Running

```bash
conda run -n tdms python src/identification/precursor_snr.py
conda run -n tdms python src/identification/precursor_snr_figure.py
conda run -n tdms python src/identification/snr_manuscript_figures.py
```

---

## Bead-vs-bead comparison (`bead_comparison.py`)

`precursor_snr.py` compares every bead preparation with MCW; this script compares
the eight bead preparations **with one another**, reusing its matched table.
Because hundreds of paired proteoforms make even small differences significant,
every test is reported with an effect size:

* **Friedman test** across the preparations on the proteoforms measured in
  *every* one of them (complete cases), with **Kendall's W** — the agreement
  between proteoforms on how the preparations rank (0 = none, 1 = identical
  ranking; ≈ 0.1 small, 0.3 moderate, 0.5 strong). Mean rank per preparation is
  reported alongside.
* **Every pair** of preparations, paired per proteoform over the proteoforms
  identified in both: median fold with IQR, fraction of proteoforms higher,
  two-sided Wilcoxon signed-rank (BH-corrected within a metric) and the
  **matched-pairs rank-biserial correlation** *r* — the paired analogue of the
  Cliff's δ used in `physiochemical_stats.py` (|r| < 0.1 negligible, < 0.3 small,
  < 0.5 medium, otherwise large).

Both are run for the instrument S/N and the apex MS1 intensity. The one-run-per-
condition caveat of `precursor_snr.py` applies: differences of tens of percent
between two preparations are within plausible run-to-run variation.

| File | Description |
| ---- | ----------- |
| `precursor_snr_bead_friedman.csv` | One row per metric: n, k, Friedman χ², p, Kendall's W |
| `precursor_snr_bead_ranks.csv` | Per metric × preparation: mean rank and median over the complete cases |
| `precursor_snr_bead_pairwise.csv` | Per metric × pair (A, B): paired summary of B / A with effect size |

The console report re-expresses the pairs involving `FOCUS` (MagReSyn 0.5 % TFA)
as other / focus.

```bash
conda run -n tdms python src/identification/bead_comparison.py
```

---

## MSTopDiff modification analysis

This set of scripts evaluates whether each sample-cleanup approach **introduces
artifactual modifications or suppresses PTMs**, using
[MSTopDiff](https://github.com/PhilippKaulich/MSTopDiff) Δmass histograms of
the FLASHDeconv masses. The approach mirrors Kaulich *et al.* 2024
(*Nat. Methods* **21**, 2397–2407), Figure 5d: per-condition intensity×count
histograms of all pairwise proteoform mass differences, with peaks annotated
against common modifications.

MSTopDiff (v1.1.0) was run on the confident-mass feature tables with these
parameters:

| Parameter | Value |
| --------- | ----- |
| Mass feature filter | 0 – 100 kDa |
| Retention time range | 0 – 60 min |
| Delta mass range | 0 – 150 Da |
| Retention time window | 2 min |
| Maximum charge difference | 2 |
| Bin size | 0.01 Da |

### Confidence filtering (`filter_features.py`)

The raw FLASHDeconv **feature** TSVs (the MSTopDiff inputs) contain ~50 % decoy
features (`IsDecoy=1`) and many low-confidence masses — only ~10 % of features
are confident. The deconvolution FDR / q-values are already computed by
FLASHDeconv and stored in the spectrum-level `*_ms1.tsv` files (per-observation
`Qvalue`, with a `FeatureIndex` linking each observation to a feature). The
charge-state count does **not** control FDR (decoys carry similar charge
envelopes), so confidence must come from the q-value.

`filter_features.py` maps each feature's best (minimum) q-value up from its
`*_ms1.tsv` observations and writes confident copies of the feature tables:

* keep `IsDecoy == 0` and `MSLevel == 1`
* keep feature q-value ≤ `FDR_THRESH` (default 0.05)
* keep `ChargeCount ≥ MIN_CHARGE_STATES` (default 3)

Output: `data/flashdeconv/filtered/<stem>_conf.tsv` (same columns/format). Re-run
MSTopDiff (GUI; no CLI) on these and place the resulting
`<stem>_conf_mstopdiff.csv` into `data/flashdeconv/mstopdiff/`.

### Dataset registry (`mstopdiff_config.py`)

Auto-discovers every `data/flashdeconv/mstopdiff/*_conf_mstopdiff.csv`, then labels,
colours and orders each dataset from `experimental_design.csv` (MCW = green,
Cytiva = blues, MagReSyn = reds, shaded by resuspension), flagging the three
publication datasets (MCW, Cytiva 0.5 % TFA, MagReSyn 0.5 % TFA). Both analysis
scripts import it, so adding a CSV needs no code change. **Note:** the MSTopDiff
CSV's date prefix must match the raw/design date or the dataset is skipped.

### Figures (`mstopdiff_compare.py`)

Reads the MSTopDiff CSV columns (`bin`, `count`, `intensity_lower_mass`,
`intensity_higher_mass`, and the `… x count` variants), rebins to 0.1 Da and
plots single-sided intensity×count histograms (0–90 Da, each normalised to its
own base peak). Outputs:

| File | Description |
| ---- | ----------- |
| `fig_mstopdiff_ixc.{png,pdf}` | Publication figure — stacked histograms for the three datasets |
| `fig_mstopdiff_ixc_all.{png,pdf}` | Stacked histograms for **all** discovered datasets |
| `fig_mstopdiff_mod_heatmap.{png,pdf}` | Modification × dataset heatmap of relative abundance |
| `fig_mstopdiff_mod_enrichment.{png,pdf}` | Relative-abundance bars (publication subset) |
| `mstopdiff_mod_table.csv` | Relative abundance (% of base peak) per modification per dataset |

### Unannotated-peak analysis (`mstopdiff_unannotated.py`)

Detects peaks ≥ `REL_THRESH` (default 10 %) of the base peak and classifies each
by its Δmass as **known** (single modification or pairwise combination),
**off-by-one satellite** of a known mass (±1.0023 Da deconvolution error),
**integer/isotope comb**, or **unannotated**, then reports the intensity-weighted
unexplained fraction (with a threshold sensitivity sweep). Outputs
`fig_mstopdiff_unannotated.{png,pdf}` and `mstopdiff_unannotated_*.csv`.

### Running

```bash
# confident features come from filter_features.py (deconvolution pipeline);
# run MSTopDiff (GUI) on data/flashdeconv/filtered/*_conf.tsv -> data/flashdeconv/mstopdiff/
conda run -n tdms python src/modifications/mstopdiff_compare.py
conda run -n tdms python src/modifications/mstopdiff_unannotated.py
```

---

## Protein-standards study (MCW vs MagReSyn)

A separate, self-contained head-to-head of the two cleanups on simple protein
standards — myoglobin and trypsinogen, alone and mixed — quantified with
[ProteoQuant](https://github.com/drown-lab/proteoquant) rather than the
identification-driven pipelines above. It has its own design file; the main
`experimental_design.csv` is untouched.

### Design (`config/standards_design.csv`)

One row per quantitative acquisition — 4 preparation replicates across each of
6 conditions × 2 cleanups, 48 in all. `File` is the RAW basename, which is what
ProteoQuant reports in its `file` column, so the two join directly.

| Column | Description |
| ------ | ----------- |
| `File` | RAW filename (basename) |
| `Date` | Acquisition date (ISO) |
| `Cleanup` | `MCW` or `MagReSyn Hydroxyl` (`Beads` in the filenames) |
| `Resuspension` | Resuspension solvent — `0.5% TFA` throughout |
| `Analyte` | `Myoglobin`, `Trypsinogen`, or `Myoglobin + Trypsinogen` |
| `Myoglobin_ng`, `Trypsinogen_ng`, `Total_ng` | Protein loaded into the preparation |
| `Replicate` | Preparation replicate, 1–4 |

The filename shorthand maps to those columns as: `Myo`/`Tryp` + `400`/`600` is a
single protein at that load in ng; `46`/`64` + `MT` is a mixture of 400 ng
myoglobin + 600 ng trypsinogen, or 600 + 400 respectively.

### Targets (`config/myo_tryp_targets.csv`)

ProteoQuant target list in the format its `--targets` flag expects
(`proteoform`, `charge_states`, `rt_center`, `rt_window`, `protein`,
`description`). Two proteoforms — the forms these standards actually present:

| `description` | `protein` | Form | `charge_states` | `rt_center` |
| ------------- | --------- | ---- | --------------- | ----------- |
| `Myo_noM` | `P68082-2` | Horse myoglobin, N-terminal Met removed | 27-10 | 13.9 |
| `Tryp_disulfides` | `Q29463-2` | Bovine trypsinogen from K-IVGGY, 12 half-cystines (`MOD:00798`) | 18-11 | 11.7 |

The accessions carry a suffix because neither form is the canonical UniProt
sequence, and because ProteoQuant keys its charge-state and XIC-trace outputs on
`(file, proteoform, protein, charge_state)`.

`rt_center` / `rt_window` come from the observed apexes: myoglobin 12.9–14.6 min,
trypsinogen 11.2–12.2 min.

### Running ProteoQuant

The ProteoQuant CSV tables are tracked under `data/proteoquant/`, so this step
is only needed to regenerate them or the XIC traces and diagnostic plots.

Run it over all of `data/raw/`. ProteoQuant has no file-list option, and there is
no reason to want one: selecting the study's acquisitions is the design file's
job, done with an inner join at analysis time, which keeps one source of truth
instead of a second directory that can drift out of step with it.

```bash
proteoquant quantify \
  --raw-dir data/raw \
  --targets config/myo_tryp_targets.csv \
  --output-dir data/proteoquant \
  --output-prefix standards --output-format csv \
  --mass-tolerance 25 --refit-tolerance 8 --write-xic-traces \
  --plot-output-dir data/proteoquant/plots --plot-format html \
  --threads 16
```

That quantifies every acquisition in `data/raw/`, which is a superset of the
study: an inner join of `standards_summary.csv` on the design (`file` = `File`)
selects the 48 that belong to it and drops the rest, such as the superseded
`20260912_..._MCW_Tryp_600_1.raw`. Keeping the selection in the design rather
than in the directory means a run can be excluded without moving files:

```python
summ = pd.read_csv("data/proteoquant/standards_summary.csv", encoding="utf-8-sig")
design = pd.read_csv("config/standards_design.csv")
df = summ.merge(design, left_on="file", right_on="File", validate="m:1")
```

### Abundance figure (`standards_abundance.py`)

`src/proteoquant/standards_abundance.py` plots recovered abundance for both
standards across every condition, one point per preparation. A replicate that
produced no usable envelope fit on any charge state is drawn hollow at the panel
floor.

Abundance sums only the charge states that fit regardless of signal strength,
set by `KEEP_CHARGES` in the script; ProteoQuant still quantifies the full
envelope.

| Proteoform | Kept | Dropped |
| ---------- | ---- | ------- |
| Myoglobin | z14–z27 | z10–z13: fit in 75–94% of runs (69–88% of the weaker ones), 4% of the signal |
| Trypsinogen | z12–z17 | z18: fits in 62% of the stronger half of runs but 6% of the weaker half, ~15% of the median signal; z11: fits in no run |

The trim retains 96–99% of myoglobin signal and ≥98.9% of trypsinogen, moves no
condition median by more than 4%, and raises charge-matrix completeness from
96.7% to 99.8% (myoglobin) and 75.8% to 95.3% (trypsinogen).

```bash
conda run -n tdms python src/proteoquant/standards_abundance.py   # or: make standards
```

Outputs `results/figures/fig_standards_abundance.{pdf,png}` and
`results/tables/standards_abundance.csv` (per-condition median, range, replicate
fold-spread, contributing charge states, and `charge_completeness`, the fraction
of kept charge-state cells that fitted).

### Cleanup comparison (`standards_cleanup_test.py`)

The cleanup comparison is eight contrasts — four conditions × two proteins —
each pitting four preparations against four. `standards_cleanup_test.py` reports
them as **effect sizes**, and tests the global null **once**, by permutation. It
deliberately does not attach a p-value to each contrast.

**Why not eight tests with multiple-testing correction.** At four preparations
per arm the smallest two-sided p a Mann-Whitney can return is 2/C(8,4) = 0.0286,
and only on complete separation, so a per-contrast p carries one bit: did the
groups separate. Benjamini-Hochberg rejects at rank *i* when p ≤ (i/8) × 0.05,
and 0.0286 first clears that at *i* = 5 — so **at least five of the eight
contrasts would have to separate completely before BH could reject any of
them.** Four do. "Nothing survives correction" would describe the correction,
not the data, so it is not reported.

**The global test.** Under the null the cleanup label is arbitrary: any 4-and-4
split of a preparation set's eight acquisitions is as plausible as the real one.
The script shuffles labels within each of the six preparation sets, recomputes
all eight contrasts, and repeats a million times. The headline statistic is the
number of contrasts showing complete separation, which has a plain combinatorial
reading — 2 of the 70 possible splits separate completely, so 0.23 separations
are expected across eight, against 4 observed. Summed |Cliff's delta| is
reported as a secondary, graded statistic.

Permutation rather than that binomial argument directly, because the contrasts
are **not independent**: each mixture acquisition is measured for both proteins,
so myoglobin at 400 ng in mix and trypsinogen at 600 ng in mix come from the
same eight runs. Shuffling a preparation set carries both proteins with it,
reproducing the dependence instead of assuming it away — and returning the more
conservative answer for it (2.8e-04, against 4.3e-05 under independence).

A global test says an effect exists, not where; the effect-size table says where.
Since the directions conflict, "cleanup matters" is supportable from these data
and "method X is better" is not.

The script also runs two pre-specified confirmatory tests of the co-loading
effect, pooled per protein (16 vs 16, balanced across loads and cleanups) — the
design's only well-powered comparison.

```bash
conda run -n tdms python src/proteoquant/standards_cleanup_test.py   # or: make standards
```

Outputs `results/tables/standards_cleanup_effects.csv` (the eight contrasts,
effect sizes only) and `standards_global_tests.csv` (the permutation test and
the confirmatory tests).

## ContamSpot SDS detection limit (`sds_detection_limit.py`)

ContamSpot reports residual SDS, but TFA is also an ion-pairing agent and raises
the signal of an SDS-free sample, so in 0.5% TFA the assay's floor is higher
than in water. A dilution series of SDS in 0.5% TFA (0 and 0.000156–0.01%
w/v, twofold steps, three spots per level) sets the smallest amount it can
distinguish from none. The signal is the ImageJ mean intensity of a fixed
716-pixel ROI per spot. Spot replicates carry no run effect (two-way ANOVA,
p = 0.80), so they are treated as independent.

Two limits, for two uses:

- **Triplicate means vs the blank.** A one-sided Dunnett test of each level
  against 0% SDS. The minimum discriminable level is the lowest level at and
  above which every level differs from the blank.
- **Single-spot limits (CLSI EP17 form).** LoB = blank mean + *t*·SD and
  LoD = LoB + *t*·SD, with SD pooled over all 24 spots (16 df; Levene p = 0.91)
  and *t* the one-sided 95% quantile. The blank alone gives only 2 df. Signals
  are converted to concentration by inverting a four-parameter logistic fit.

| | Signal | SDS (% w/v) | µg/mL |
| --- | --- | --- | --- |
| Blank mean | 78.6 | 0 | 0 |
| LoB | 86.6 | 0.0006 | 6 |
| Lowest level distinguishable, triplicates (Dunnett p = 0.008) | 91.5 | 0.00125 | 12.5 |
| LoD, single spot | 94.5 | 0.0022 | 22 |

The response saturates above ~0.005% SDS and spans only ~25 intensity units over
the blank, against a pooled SD of 4.6.

```bash
conda run -n tdms python src/contamspot/sds_detection_limit.py   # or: make contamspot
```

Outputs `results/tables/contamspot_sds_levels.csv` (per level: mean, SD,
difference from the blank, Dunnett p), `contamspot_sds_detection_limit.csv`
(pooled SD, LoB/LoD in signal and % SDS, 4PL parameters) and
`results/figures/fig_contamspot_sds_lod.{pdf,png}`.

---

## License

This project is released under an [MIT license](LICENSE) as-is, without warranty
of any kind.
