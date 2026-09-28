"""Unit tests for the ContamSpot detection-limit helpers in sds_detection_limit.py
(synthetic data only)."""
import numpy as np
import pandas as pd
import pytest

from sds_detection_limit import (detection_limit, fit_logistic4, inverse_logistic4,
                                 level_table, load, logistic4, minimum_discriminable,
                                 pooled_sd)

PARAMS = (80.0, 105.0, 0.002, 1.0)
LEVELS = [0, 0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008]


def synthetic(noise=(-1.0, 0.0, 1.0)):
    """Three spots per level on a known 4PL curve."""
    rows = [(c, i + 1, logistic4(np.array([c]), *PARAMS)[0] + e) for c in LEVELS
            for i, e in enumerate(noise)]
    return pd.DataFrame(rows, columns=["sds_pct", "rep", "signal"])


def write_raw(tmp_path, df, mean_offset=0.0):
    area = 716
    raw = pd.DataFrame({"SDS %": df["sds_pct"], "Rep": df["rep"], "Area": area,
                        "Mean": df["signal"] + mean_offset,
                        "IntDen": df["signal"] * area})
    path = tmp_path / "contamspot.csv"
    raw.to_csv(path, index=False)
    return path


def test_logistic4_equals_bottom_at_zero():
    assert logistic4(np.array([0.0]), *PARAMS)[0] == pytest.approx(PARAMS[0])


def test_inverse_logistic4_round_trips():
    for c in (0.0005, 0.002, 0.006):
        signal = logistic4(np.array([c]), *PARAMS)[0]
        assert inverse_logistic4(signal, *PARAMS) == pytest.approx(c)


def test_inverse_logistic4_is_nan_outside_range():
    assert np.isnan(inverse_logistic4(79.0, *PARAMS))
    assert np.isnan(inverse_logistic4(106.0, *PARAMS))


def test_fit_logistic4_recovers_parameters():
    fitted = fit_logistic4(synthetic(noise=(0.0, 0.0, 0.0)))
    assert fitted == pytest.approx(PARAMS, rel=1e-3)


def test_pooled_sd_of_unit_spread():
    sd, dof = pooled_sd(synthetic())
    assert sd == pytest.approx(1.0)
    assert dof == len(LEVELS) * 3 - len(LEVELS)


def test_minimum_discriminable_requires_every_higher_level():
    levels = pd.DataFrame({"sds_pct": [0, 1, 2, 3, 4],
                           "differs_from_blank": [False, True, False, True, True]})
    assert minimum_discriminable(levels) == 3


def test_minimum_discriminable_is_nan_when_top_level_fails():
    levels = pd.DataFrame({"sds_pct": [0, 1, 2],
                           "differs_from_blank": [False, True, False]})
    assert np.isnan(minimum_discriminable(levels))


def test_level_table_flags_large_differences_only():
    table = level_table(synthetic()).set_index("sds_pct")
    assert not table.loc[0, "differs_from_blank"]
    assert np.isnan(table.loc[0, "dunnett_p"])
    assert table.loc[0.008, "differs_from_blank"]
    assert table.loc[0.001, "ug_per_mL"] == pytest.approx(10.0)


def test_detection_limit_orders_lob_below_lod():
    df = synthetic()
    lim = detection_limit(df, fit_logistic4(df))
    assert lim["LoB_signal"] < lim["LoD_signal"]
    assert lim["LoB_sds_pct"] < lim["LoD_sds_pct"]
    assert lim["LoD_signal"] - lim["LoB_signal"] == pytest.approx(
        lim["t_quantile"] * lim["pooled_sd"])


def test_load_renames_columns(tmp_path):
    df = load(write_raw(tmp_path, synthetic()))
    assert list(df.columns) == ["sds_pct", "rep", "signal"]


def test_load_rejects_mean_that_disagrees_with_intden(tmp_path):
    with pytest.raises(ValueError, match="IntDen"):
        load(write_raw(tmp_path, synthetic(), mean_offset=0.5))


def test_load_requires_a_blank(tmp_path):
    df = synthetic()
    with pytest.raises(ValueError, match="blank"):
        load(write_raw(tmp_path, df[df["sds_pct"] > 0]))
