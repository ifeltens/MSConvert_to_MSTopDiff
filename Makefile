# Run the Python analysis steps. The external steps (MSConvert, FLASHDeconv,
# MSTopDiff, ProSightPD) must be done first and their outputs placed under data/
# (see README "Reproducing the analysis" and data/README.md).
#
# Override the interpreter if conda is not on PATH or you use a different env:
#   make all PY="conda run -n tdms python"
#   make all PY=python            # if the tdms env is already active

PY ?= conda run -n tdms python

.PHONY: all deconv-summary filter mods identification standards contamspot test clean

all: deconv-summary filter mods identification standards contamspot

# --- deconvolution pipeline (needs data/flashdeconv/ from FLASHDeconv) ---
deconv-summary:
	$(PY) src/deconvolution/flashdeconv_summary.py

filter:
	$(PY) src/deconvolution/filter_features.py

# --- modification pipeline (needs data/flashdeconv/mstopdiff/ from MSTopDiff) ---
mods:
	$(PY) src/modifications/mstopdiff_compare.py
	$(PY) src/modifications/mstopdiff_unannotated.py

# --- identification pipeline (needs the .tdReport in data/; go_enrichment and
#     go_method_comparison also need data/go/; precursor_snr needs data/flashdeconv/*_ms1.tsv and
#     data/mzML_noise/) ---
identification:
	$(PY) src/identification/identification_table.py
	$(PY) src/identification/shared_proteoforms.py
	$(PY) src/identification/proteoform_physiochemical_props.py
	$(PY) src/identification/physiochemical_stats.py
	$(PY) src/identification/go_enrichment.py
	$(PY) src/identification/go_method_comparison.py
	$(PY) src/identification/precursor_snr.py
	$(PY) src/identification/precursor_snr_figure.py
	$(PY) src/identification/snr_manuscript_figures.py
	$(PY) src/identification/bead_comparison.py

# --- protein standards (reads the tracked ProteoQuant tables in
#     data/proteoquant/; see the protein-standards section of README.md) ---
standards:
	$(PY) src/proteoquant/standards_abundance.py
	$(PY) src/proteoquant/standards_cleanup_test.py

# --- ContamSpot SDS detection limit (needs data/contamspot/) ---
contamspot:
	$(PY) src/contamspot/sds_detection_limit.py

# Unit tests for the matching / enrichment helpers (synthetic data; no inputs needed).
test:
	$(PY) -m pytest tests -q

# Remove generated outputs (figures + tables). Inputs under data/ are untouched.
clean:
	rm -f results/figures/* results/tables/*
