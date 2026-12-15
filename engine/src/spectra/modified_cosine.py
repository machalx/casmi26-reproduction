
import numpy as np

from src.spectra.base import BaseSpectrumSimilarity
from src.spectra.datamodels import Spectrum
from src.spectra.greedy_cosine import greedy_matches, greedy_total, peak_pairs


class ModifiedCosineSimilarity(BaseSpectrumSimilarity):
    """The modified cosine of two preprocessed spectra of one adduct (unit-norm intensities, m/z sorted)."""

    def __init__(self, tolerance: float = 0.01):
        # The largest m/z difference of two paired peaks, in Da, after the shift.
        self.tolerance = tolerance

    def _pairs(self, query: Spectrum, reference: Spectrum) -> tuple[np.ndarray, np.ndarray]:
        query_peaks, reference_peaks = peak_pairs(query.mzs, reference.mzs, self.tolerance)
        shift = query.precursor_mz - reference.precursor_mz
        if abs(shift) > self.tolerance:
            shifted_query_peaks, shifted_reference_peaks = peak_pairs(
                query.mzs, np.asarray(reference.mzs) + shift, self.tolerance
            )
            # A pair within tolerance both ways is one pair: kept once, where the unshifted pairs have it.
            pairs = np.concatenate([query_peaks, shifted_query_peaks]) * len(reference.mzs) + np.concatenate(
                [reference_peaks, shifted_reference_peaks]
            )
            _, first = np.unique(pairs, return_index=True)
            kept = np.sort(first)
            query_peaks = np.concatenate([query_peaks, shifted_query_peaks])[kept]
            reference_peaks = np.concatenate([reference_peaks, shifted_reference_peaks])[kept]
        return query_peaks, reference_peaks

    def score(self, query: Spectrum, reference: Spectrum) -> float:
        if len(query.mzs) == 0 or len(reference.mzs) == 0:
            return 0.0
        query_peaks, reference_peaks = self._pairs(query, reference)
        if len(query_peaks) == 0:
            return 0.0
        return greedy_total(query, reference, query_peaks, reference_peaks)

    def score_with_count(self, query: Spectrum, reference: Spectrum) -> tuple[float, int]:
        """Return the same score and how many one-to-one product pairs contributed."""
        if len(query.mzs) == 0 or len(reference.mzs) == 0:
            return 0.0, 0
        query_peaks, reference_peaks = self._pairs(query, reference)
        matched, _, _, score = greedy_matches(query, reference, query_peaks, reference_peaks)
        return score, len(matched)
