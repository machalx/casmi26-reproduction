"""Validate measured centroid lists and identify duplicate physical spectra independent of peak order and scale."""

import hashlib
from collections.abc import Sequence

import numpy as np

from src.spectra.datamodels import Spectrum


def peak_checks(
    mzs: np.ndarray, intensities: np.ndarray, expected_count: int | None = None, *, minimum_fingerprint_peaks: int = 3
) -> tuple[list[str], bytes | None]:
    reasons = []
    if not mzs.size or not intensities.size:
        reasons.append("missing_peaks")
    if mzs.size != intensities.size:
        reasons.append("peak_length_mismatch")
    if expected_count is not None and expected_count != mzs.size:
        reasons.append("declared_peak_count_mismatch")
    if mzs.size and (not np.isfinite(mzs).all() or np.any(mzs <= 0)):
        reasons.append("invalid_fragment_mz")
    if intensities.size:
        if not np.isfinite(intensities).all() or np.any(intensities < 0):
            reasons.append("invalid_fragment_intensity")
        if not np.any(intensities > 0):
            reasons.append("nonpositive_signal")
    if reasons or mzs.size < minimum_fingerprint_peaks:
        return reasons, None
    # Identical normalized centroid lists, allowing reordered peaks and a changed intensity scale.
    positive = intensities > 0
    if np.count_nonzero(positive) < minimum_fingerprint_peaks:
        return reasons, None
    q_mz = np.rint(mzs[positive] * 10_000)
    q_intensity = np.rint(intensities[positive] / np.max(intensities) * 10_000)
    order = np.lexsort((q_intensity, q_mz))
    quantized = np.column_stack((q_mz[order], q_intensity[order])).astype("<f8")
    return reasons, hashlib.blake2b(quantized.tobytes(), digest_size=16).digest()


def distinct_acquisitions(spectra: Sequence[Spectrum]) -> list[Spectrum]:
    """Apply the fitting study's physical signature before either scorer reads the raw intensities."""
    kept = []
    seen = set()
    for scan in spectra:
        reasons, signature = peak_checks(scan.mzs, scan.intensities)
        if reasons or (signature is not None and signature in seen):
            continue
        kept.append(scan)
        if signature is not None:
            seen.add(signature)
    return kept
