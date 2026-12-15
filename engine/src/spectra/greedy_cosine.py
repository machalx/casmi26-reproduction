
import numpy as np

from src.spectra.base import BaseSpectrumSimilarity
from src.spectra.datamodels import Spectrum


class GreedyCosineSimilarity(BaseSpectrumSimilarity):
    """The greedy cosine of two preprocessed spectra (unit-norm intensities, m/z sorted)."""

    def __init__(self, tolerance: float = 0.01):
        # The largest m/z difference of two paired peaks, in Da.
        self.tolerance = tolerance

    def score(self, query: Spectrum, reference: Spectrum) -> float:
        if len(query.mzs) == 0 or len(reference.mzs) == 0:
            return 0.0
        query_peaks, reference_peaks = peak_pairs(query.mzs, reference.mzs, self.tolerance)
        if len(query_peaks) == 0:
            return 0.0
        return greedy_total(query, reference, query_peaks, reference_peaks)


def peak_pairs(query_mzs: np.ndarray, reference_mzs: np.ndarray, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Every pair of a query peak and a reference peak at most `tolerance` apart in m/z, both sorted: the query
    peak's position and the reference peak's, the query peaks in order and each one's reference peaks in order."""
    # For each query peak, the reference peaks within tolerance: a slice [first, last) of the sorted m/z values.
    first = np.searchsorted(reference_mzs, query_mzs - tolerance, side="left")
    last = np.searchsorted(reference_mzs, query_mzs + tolerance, side="right")
    counts = last - first
    query_peaks = np.repeat(np.arange(len(query_mzs)), counts)
    # The reference peak of each pair: `first` of its query peak plus its position within that query peak's slice.
    slice_starts = np.repeat(np.cumsum(counts) - counts, counts)
    reference_peaks = np.repeat(first, counts) + np.arange(counts.sum()) - slice_starts
    return query_peaks, reference_peaks


def greedy_matches(
    query: Spectrum, reference: Spectrum, query_peaks: np.ndarray, reference_peaks: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The pairs `greedy_total` takes, in the order it takes them: the query peaks, the reference peaks, their     products, and the score it gives (the sum of the products, in that order, at most 1)."""
    products = query.intensities[query_peaks] * reference.intensities[reference_peaks]
    used_query = np.zeros(len(query.mzs), dtype=bool)
    used_reference = np.zeros(len(reference.mzs), dtype=bool)
    taken = []
    total = 0.0
    for pair in np.argsort(-products, kind="stable"):
        query_peak, reference_peak = query_peaks[pair], reference_peaks[pair]
        if used_query[query_peak] or used_reference[reference_peak]:
            continue
        used_query[query_peak] = used_reference[reference_peak] = True
        total += products[pair]
        taken.append(pair)
    taken_pairs = np.asarray(taken, dtype=np.int64)
    return query_peaks[taken_pairs], reference_peaks[taken_pairs], products[taken_pairs], min(float(total), 1.0)


def greedy_total(query: Spectrum, reference: Spectrum, query_peaks: np.ndarray, reference_peaks: np.ndarray) -> float:
    """The sum of the products of the pairs taken from the largest down, each peak used once, at most 1. Equal
    products are taken in the pairs' order."""
    products = query.intensities[query_peaks] * reference.intensities[reference_peaks]
    used_query = np.zeros(len(query.mzs), dtype=bool)
    used_reference = np.zeros(len(reference.mzs), dtype=bool)
    total = 0.0
    for pair in np.argsort(-products, kind="stable"):
        query_peak, reference_peak = query_peaks[pair], reference_peaks[pair]
        if used_query[query_peak] or used_reference[reference_peak]:
            continue
        used_query[query_peak] = used_reference[reference_peak] = True
        total += products[pair]
    return min(float(total), 1.0)
