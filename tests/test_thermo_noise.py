"""Unit tests for thermo_noise.py: Orbitrap label-noise lookup from a
ThermoRawFileParser mzML (tiny synthetic mzML only; no raw data needed)."""
import base64
import zlib

import numpy as np
import pytest

from thermo_noise import (ScanPeaks, peak_snr, read_scans, read_tic,
                          top_charge_state_peak)

ARRAY_NAMES = {"mz": "m/z array", "intensity": "intensity array",
               "noise": "sampled noise intensity array",
               "baseline": "sampled noise baseline array"}


def encode(values) -> str:
    return base64.b64encode(zlib.compress(np.asarray(values, "<f8").tobytes())).decode()


def spectrum_xml(scan: int, arrays: dict) -> str:
    blocks = "".join(
        f'<binaryDataArray><cvParam name="{ARRAY_NAMES[key]}"/>'
        f'<cvParam name="64-bit float"/><cvParam name="zlib compression"/>'
        f"<binary>{encode(vals)}</binary></binaryDataArray>"
        for key, vals in arrays.items())
    return (f'<spectrum id="controllerType=0 controllerNumber=1 scan={scan}" '
            f'index="0"><binaryDataArrayList>{blocks}</binaryDataArrayList></spectrum>')


def write_mzml(path, spectra: list[str]):
    path.write_text('<mzML xmlns="http://psi.hupo.org/ms/mzml"><run><spectrumList>'
                    + "".join(spectra) + "</spectrumList></run></mzML>",
                    encoding="utf-8")
    return path


def make_scan(mz, intensity, noise, baseline) -> ScanPeaks:
    return ScanPeaks(*(np.asarray(a, float) for a in (mz, intensity, noise, baseline)))


def test_read_scans_decodes_only_the_requested_scans(tmp_path):
    arrays = {"mz": [500.0, 600.0], "intensity": [1e6, 2e6],
              "noise": [1e3, 2e3], "baseline": [10.0, 20.0]}
    path = write_mzml(tmp_path / "run.mzML",
                      [spectrum_xml(7, arrays), spectrum_xml(9, arrays)])

    scans = read_scans(path, {9})

    assert set(scans) == {9}
    np.testing.assert_allclose(scans[9].mz, [500.0, 600.0])
    np.testing.assert_allclose(scans[9].noise, [1e3, 2e3])
    np.testing.assert_allclose(scans[9].baseline, [10.0, 20.0])


def test_read_scans_rejects_mzml_without_noise_arrays(tmp_path):
    arrays = {"mz": [500.0], "intensity": [1e6]}
    path = write_mzml(tmp_path / "run.mzML", [spectrum_xml(7, arrays)])

    with pytest.raises(SystemExit, match="noise"):
        read_scans(path, {7})


def test_read_scans_rejects_misaligned_noise_arrays(tmp_path):
    arrays = {"mz": [500.0, 600.0], "intensity": [1e6, 2e6],
              "noise": [1e3], "baseline": [10.0, 20.0]}   # noise is one short
    path = write_mzml(tmp_path / "run.mzML", [spectrum_xml(7, arrays)])

    with pytest.raises(SystemExit, match="scan 7"):
        read_scans(path, {7})


def test_read_scans_handles_many_unrequested_spectra(tmp_path):
    arrays = {"mz": [500.0], "intensity": [1e6], "noise": [1e3], "baseline": [0.0]}
    path = write_mzml(tmp_path / "run.mzML",
                      [spectrum_xml(n, arrays) for n in range(1, 301)])

    scans = read_scans(path, {1, 150, 300})

    assert set(scans) == {1, 150, 300}


@pytest.mark.parametrize("peak_mzs", [float("nan"), None, "", "   "])
def test_top_charge_state_peak_is_none_for_a_missing_peak_list(peak_mzs):
    assert top_charge_state_peak(peak_mzs, "1 2 ", "10 10 ") is None


def tic_spectrum_xml(scan: int, level: int, minutes: float, tic: float) -> str:
    return (f'<spectrum id="controllerType=0 controllerNumber=1 scan={scan}" index="0">'
            f'<cvParam accession="MS:1000511" name="ms level" value="{level}"/>'
            f'<cvParam accession="MS:1000285" name="total ion current" value="{tic}"/>'
            f'<scanList><scan><cvParam accession="MS:1000016" name="scan start time" '
            f'value="{minutes}"/></scan></scanList></spectrum>')


def test_read_tic_returns_ms1_retention_times_and_total_ion_current(tmp_path):
    path = write_mzml(tmp_path / "run.mzML", [
        tic_spectrum_xml(1, 1, 0.5, 1e9),
        tic_spectrum_xml(2, 2, 0.6, 5e6),      # MS2: not part of the MS1 trace
        tic_spectrum_xml(3, 1, 0.7, 3e9)])

    retention_time, tic = read_tic(path)

    np.testing.assert_allclose(retention_time, [0.5, 0.7])
    np.testing.assert_allclose(tic, [1e9, 3e9])


def test_read_tic_rejects_a_file_without_ms1_spectra(tmp_path):
    path = write_mzml(tmp_path / "run.mzML", [tic_spectrum_xml(2, 2, 0.6, 5e6)])

    with pytest.raises(SystemExit, match="MS1"):
        read_tic(path)


def test_peak_snr_is_baseline_corrected_intensity_over_noise():
    scan = make_scan([800.000, 900.000], [1.1e6, 5e5], [1e3, 1e3], [1e5, 0.0])

    snr = peak_snr(scan, 800.002, ppm_tol=10.0)   # 2.5 ppm away

    assert snr == pytest.approx((1.1e6 - 1e5) / 1e3)


def test_peak_snr_uses_the_most_intense_centroid_in_the_window():
    scan = make_scan([800.000, 800.004], [1e5, 9e5], [1e3, 1e3], [0.0, 0.0])

    snr = peak_snr(scan, 800.002, ppm_tol=10.0)

    assert snr == pytest.approx(900.0)


def test_peak_snr_is_nan_when_no_centroid_is_within_tolerance():
    scan = make_scan([800.0], [1e6], [1e3], [0.0])

    assert np.isnan(peak_snr(scan, 801.0, ppm_tol=10.0))


def test_top_charge_state_peak_is_tallest_peak_of_the_most_abundant_charge():
    # z=10 carries the most summed intensity (30+50); its tallest peak is 1000.2
    mz = "1000.1 1000.2 1111.3 1111.4 "
    intensity = "30 50 60 5 "
    charge = "10 10 9 9 "

    charge_state, peak_mz = top_charge_state_peak(mz, intensity, charge)

    assert charge_state == 10
    assert peak_mz == pytest.approx(1000.2)
