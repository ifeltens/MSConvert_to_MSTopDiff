"""Unit tests for the data-shaping helper behind the manuscript S/N figures
(synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

from snr_manuscript_figures import log10_by_condition


def test_log10_by_condition_keeps_every_run_including_the_reference():
    matched = pd.DataFrame({"Condition": ["MCW", "MCW", "Bead", "Bead"],
                            "VendorSNR": [10.0, 1000.0, 100.0, 100.0]})

    out = log10_by_condition(matched, "VendorSNR", ["MCW", "Bead"])

    assert list(out) == ["MCW", "Bead"]
    np.testing.assert_allclose(out["MCW"], [1.0, 3.0])
    np.testing.assert_allclose(out["Bead"], [2.0, 2.0])


def test_log10_by_condition_drops_values_with_no_logarithm():
    matched = pd.DataFrame({"Condition": ["MCW"] * 4,
                            "VendorSNR": [10.0, 0.0, -5.0, np.nan]})

    out = log10_by_condition(matched, "VendorSNR", ["MCW"])

    np.testing.assert_allclose(out["MCW"], [1.0])


def test_log10_by_condition_can_skip_runs_without_usable_values():
    # the example protein may lack an instrument S/N in one run (NaN when its peak
    # is unavailable); that must omit the run's star, not abort the whole figure
    example = pd.DataFrame({"Condition": ["MCW", "Bead"],
                            "VendorSNR": [50.0, np.nan]})

    out = log10_by_condition(example, "VendorSNR", ["MCW", "Bead"],
                             require_all=False)

    assert list(out) == ["MCW"]


def test_log10_by_condition_rejects_a_run_with_no_usable_values():
    matched = pd.DataFrame({"Condition": ["MCW"], "VendorSNR": [10.0]})

    with pytest.raises(SystemExit, match="Bead"):
        log10_by_condition(matched, "VendorSNR", ["MCW", "Bead"])
