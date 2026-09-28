# data/

Input data for the analysis scripts. **Everything in this directory except
`contamspot/` and the ProteoQuant CSV tables in `proteoquant/` is
git-ignored** — the files are large and are distributed through data
repositories, not GitHub. Recreate this layout locally to run the scripts.

| Path | Contents | Source |
| ---- | -------- | ------ |
| `raw/` | Thermo `.raw` acquisitions (one per cleanup condition) | ProteomeXchange/PRIDE accession **<ADD ACCESSION>** |
| `mzML/` | `.raw` converted to `.mzML` (MSConvert / ProteoWizard 3.0.25326-3a190dc) | derive from `raw/` |
| `flashdeconv/` | FLASHDeconv feature/spectrum TSVs, plus `filtered/` and `mstopdiff/` subfolders | produced by `src/deconvolution/` + MSTopDiff |
| `20250723_ifeltens_SP3_TDP_annotated_subsequence_2.tdReport` | ProSightPD identification report (SQLite) | ProSightPD search; **<ADD ACCESSION/DOI>** |
| `go/` | Gene Ontology resources for `src/identification/go_enrichment.py` | see below |
| `mzML_noise/` | MS1-only centroided mzML carrying the Orbitrap per-peak noise / baseline, for `src/identification/precursor_snr.py` | derive from `raw/` (below) |
| `proteoquant/` | ProteoQuant quantification of the protein standards, plus `plots/` diagnostic figures | produced by ProteoQuant (below); the three summary CSVs are tracked |
| `contamspot/contamspot_sds_0p5TFA.csv` | ContamSpot SDS dilution series in 0.5% TFA: `SDS %`, `Rep`, and the ImageJ ROI measurements `Area`, `Mean`, `IntDen`, `RawIntDen` | ImageJ measurement of the ContamSpot membrane |

`mzML_noise/` is written by ThermoRawFileParser (1.4.0), one file per run:

```bash
ThermoRawFileParser -i data/raw/<run>.raw -o data/mzML_noise -f 1 -L 1 -N -m 0
```

(`-L 1` keeps MS1 only, `-N` adds the instrument noise data, `-f 1` writes mzML.)

`go/` holds three files. Download the first two (the published analysis used GO
release 2026-07-26 and GOA human annotations generated 2026-05-21; goatools reads
the GAF uncompressed):

```bash
mkdir -p data/go && cd data/go
curl -LO https://current.geneontology.org/ontology/go-basic.obo
curl -LO https://current.geneontology.org/annotations/goa_human.gaf.gz && gzip -dk goa_human.gaf.gz
```

The third, `uniprot_topology.tsv` (`Accession`, `NumTransmembrane`, `FetchedOn`),
is created by `go_enrichment.py` itself: it queries the UniProt REST API for
transmembrane annotations on first run and caches the result here, so later runs
are offline. The live API carries no release to pin, so each row records the date
it was fetched (published analysis: 2026-09-18) and `go_resources.csv` reports it.
Delete the file to refresh the annotations.

Expected sub-structure under `flashdeconv/` (see `src/deconvolution/` and
`src/modifications/` for how each is generated/consumed):

```
flashdeconv/
├── <stem>.tsv                 # FLASHDeconv feature tables
├── <stem>_ms1.tsv             # spectrum-level tables (carry the q-values)
├── filtered/<stem>_conf.tsv   # confident features  (filter_features.py)
└── mstopdiff/<stem>_conf_mstopdiff.csv   # MSTopDiff exports of the above
```

`proteoquant/` is written by the `proteoquant quantify` command in the README's
[protein-standards section](../README.md#running-proteoquant), run over all of
`raw/`: `standards_charge_states.csv`, `standards_summary.csv`,
`standards_quant_matrix.csv` and `standards_xic_traces.csv`, plus one
self-contained HTML figure per (proteoform, run) under `plots/`. Selecting the
study's 48 acquisitions is done by joining on `config/standards_design.csv`, not
by staging a subset of the files, so `raw/` may hold runs the study does not use.
ProteoQuant quantifies each acquisition independently, so which other files sit
in the directory has no effect on the numbers.

`standards_charge_states.csv`, `standards_summary.csv` and
`standards_quant_matrix.csv` are tracked, so `make standards` runs without
ProteoQuant or the raw files. `standards_xic_traces.csv` (~70 MB) and `plots/`
(~40 MB) are not; rerun ProteoQuant to regenerate them.

The sample-to-condition mapping lives in `config/experimental_design.csv`;
the protein standards use `config/standards_design.csv` instead.
