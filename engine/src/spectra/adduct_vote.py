"""Measured and generated spectra and their rank vote for the adduct-conditioned studies and serving."""

import numpy as np

from src.spectra.adduct_peak_routing import PRECURSOR_MARGIN
from src.spectra.datamodels import Spectrum
from src.spectra.greedy_cosine import greedy_total, peak_pairs


def root_spectrum(mzs, intensities, *, precursor=np.inf):
    """Convert positive linear intensities into unit-norm root amplitudes after the precursor exclusion."""
    mzs, intensities = np.asarray(mzs, dtype=float), np.asarray(intensities, dtype=float)
    if mzs.shape != intensities.shape or mzs.ndim != 1:
        raise ValueError("Malformed peak vectors")
    kept = np.isfinite(mzs) & (mzs > 0) & (mzs <= precursor - PRECURSOR_MARGIN)
    kept &= np.isfinite(intensities) & (intensities > 0)
    if not kept.any():
        return None
    masses, weights = mzs[kept], intensities[kept]
    order = np.argsort(masses, kind="stable")
    roots = np.sqrt(weights[order] / weights.sum())
    return Spectrum(spectrum_id="", adduct="", precursor_mz=precursor, mzs=masses[order], intensities=roots)


def cosine(query, candidate):
    tolerance = np.maximum(0.01, query.mzs * 1e-5) + 1e-12
    left, right = peak_pairs(query.mzs, candidate.mzs, tolerance)
    if not len(left):
        return 0.0
    return greedy_total(query, candidate, left, right)


def fixed_orders(scores):
    """Hold abstaining candidates in their seats. Exact ties favour the frozen order of the usable candidates."""
    original = np.arange(len(scores))
    available = np.flatnonzero(np.isfinite(scores))
    if len(available) < 2 or np.ptp(scores[available]) == 0:
        return original, original.copy()
    by_spectrum = original.copy()
    by_spectrum[available] = available[np.argsort(-scores[available], kind="stable")]
    synthetic_rank = np.argsort(by_spectrum)
    vote = 1 / (4 + available) + 0.25 / (4 + synthetic_rank[available])
    fused = original.copy()
    fused[available] = available[np.argsort(-vote, kind="stable")]
    return by_spectrum, fused
