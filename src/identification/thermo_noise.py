"""
thermo_noise.py

Vendor (Orbitrap) signal-to-noise of individual MS1 peaks, read from a
ThermoRawFileParser mzML that carries the instrument's noise data.

Thermo .raw files store, for every centroid ("label") peak of an FTMS scan, the
local NOISE and BASELINE the instrument estimated. FreeStyle / Xcalibur display a
peak's S/N from these as

    S/N = (intensity - baseline) / noise

which is how the manuscript's example (Figure 3) was measured by hand: open the
MS1 scan, read the S/N of the most abundant charge state. This module reproduces
that reading programmatically so it can be applied to every identified proteoform.

Input mzML (git-ignored, data/mzML_noise/) -- MS1 only, centroided, with noise:

    ThermoRawFileParser -i <run>.raw -o data/mzML_noise -f 1 -L 1 -N -m 0

ThermoRawFileParser writes the per-centroid noise / baseline as the
"sampled noise intensity array" / "sampled noise baseline array", aligned with the
m/z and intensity arrays.
"""
from __future__ import annotations
import base64
import re
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np

MZML_NS = "{http://psi.hupo.org/ms/mzml}"
SCAN_RE = re.compile(r"scan=(\d+)")
# mzML binary array name -> ScanPeaks field
ARRAY_FIELDS = {
    "m/z array": "mz",
    "intensity array": "intensity",
    "sampled noise intensity array": "noise",
    "sampled noise baseline array": "baseline",
}
PEAK_TOL_PPM = 10.0
# PSI-MS accessions of the per-spectrum annotations read_tic() uses.
CV_MS_LEVEL = "MS:1000511"
CV_TOTAL_ION_CURRENT = "MS:1000285"
CV_SCAN_START_TIME = "MS:1000016"


class ScanPeaks(NamedTuple):
    """Centroids of one MS1 scan with the instrument's per-peak noise / baseline."""
    mz: np.ndarray
    intensity: np.ndarray
    noise: np.ndarray
    baseline: np.ndarray


def decode_array(element: ET.Element) -> tuple[str | None, np.ndarray]:
    """(ScanPeaks field, values) of one <binaryDataArray>; field is None for
    arrays this module does not use."""
    names = {cv.get("name") for cv in element.iter(f"{MZML_NS}cvParam")}
    field = next((f for name, f in ARRAY_FIELDS.items() if name in names), None)
    if field is None:
        return None, np.empty(0)
    raw = base64.b64decode(element.findtext(f"{MZML_NS}binary") or "")
    if "zlib compression" in names:
        raw = zlib.decompress(raw)
    return field, np.frombuffer(raw, "<f4" if "32-bit float" in names else "<f8")


def iter_spectra(path: Path) -> Iterator[ET.Element]:
    """Stream the <spectrum> elements of an mzML one at a time. Each element is
    released after the caller has handled it, so memory stays bounded."""
    spectrum_list = None
    for event, element in ET.iterparse(path, events=("start", "end")):
        if event == "start":
            if element.tag == f"{MZML_NS}spectrumList":
                spectrum_list = element
            continue
        if element.tag != f"{MZML_NS}spectrum":
            continue
        yield element
        # element.clear() alone leaves an empty node attached to the parent for
        # every spectrum in the file; detach them instead.
        if spectrum_list is not None:
            spectrum_list.clear()
        else:
            element.clear()


def read_scans(path: Path, scan_numbers: set[int]) -> dict[int, ScanPeaks]:
    """Decode the requested scans of a noise-bearing mzML (streamed; spectra that
    are not requested are skipped without decoding)."""
    scans: dict[int, ScanPeaks] = {}
    for element in iter_spectra(path):
        found = SCAN_RE.search(element.get("id", ""))
        if found and int(found.group(1)) in scan_numbers:
            scans[int(found.group(1))] = decode_spectrum(element, path)
    return scans


def read_tic(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """MS1 total-ion chromatogram of a run: (retention time in minutes, TIC), read
    from each spectrum's scan-start-time and total-ion-current annotations."""
    times, currents = [], []
    for element in iter_spectra(path):
        params = {cv.get("accession"): cv.get("value")
                  for cv in element.iter(f"{MZML_NS}cvParam")}
        if params.get(CV_MS_LEVEL) != "1":
            continue
        if CV_SCAN_START_TIME not in params or CV_TOTAL_ION_CURRENT not in params:
            raise SystemExit(f"{path} {element.get('id', '')}: spectrum has no "
                             "scan start time / total ion current")
        times.append(float(params[CV_SCAN_START_TIME]))
        currents.append(float(params[CV_TOTAL_ION_CURRENT]))
    if not times:
        raise SystemExit(f"{path} contains no MS1 spectra")
    order = np.argsort(times)
    return np.asarray(times)[order], np.asarray(currents)[order]


def decode_spectrum(element: ET.Element, path: Path) -> ScanPeaks:
    """ScanPeaks of one <spectrum>; fails loudly if the noise arrays are absent or
    not aligned one-to-one with the centroids."""
    scan_id = element.get("id", "")
    found = SCAN_RE.search(scan_id)
    label = f"scan {found.group(1)}" if found else scan_id
    arrays = dict(decode_array(a)
                  for a in element.iter(f"{MZML_NS}binaryDataArray"))
    absent = [f for f in ScanPeaks._fields if f not in arrays]
    if absent:
        raise SystemExit(
            f"{path} {label} has no {absent} array(s): convert the .raw with "
            "ThermoRawFileParser --noiseData (see thermo_noise.py)")
    lengths = {f: arrays[f].size for f in ScanPeaks._fields}
    if len(set(lengths.values())) != 1:
        raise SystemExit(f"{path} {label}: noise arrays are not aligned with the "
                         f"centroids (lengths {lengths})")
    return ScanPeaks(*(arrays[f] for f in ScanPeaks._fields))


def peak_snr(scan: ScanPeaks, mz: float, ppm_tol: float = PEAK_TOL_PPM) -> float:
    """Vendor S/N, (intensity - baseline) / noise, of the most intense centroid
    within ppm_tol of `mz`; NaN when the scan has no such centroid."""
    near = np.flatnonzero((np.abs(scan.mz - mz) <= mz * ppm_tol * 1e-6)
                          & (scan.noise > 0))
    if near.size == 0:
        return float("nan")
    top = near[np.argmax(scan.intensity[near])]
    return float((scan.intensity[top] - scan.baseline[top]) / scan.noise[top])


def top_charge_state_peak(peak_mzs: str | None, peak_intensities: str | None,
                          peak_charges: str | None) -> tuple[int, float] | None:
    """From a FLASHDeconv _ms1.tsv observation's space-separated peak lists: the
    most abundant charge state (largest summed intensity) and the m/z of its
    tallest isotopic peak. None when FLASHDeconv reported no peak list."""
    lists = (peak_mzs, peak_intensities, peak_charges)
    if not all(isinstance(text, str) and text.strip() for text in lists):
        return None
    mz = np.array(peak_mzs.split(), float)
    intensity = np.array(peak_intensities.split(), float)
    charge = np.array(peak_charges.split(), int)
    charges = np.unique(charge)
    totals = [intensity[charge == z].sum() for z in charges]
    best = charges[int(np.argmax(totals))]
    members = np.flatnonzero(charge == best)
    return int(best), float(mz[members[np.argmax(intensity[members])]])
