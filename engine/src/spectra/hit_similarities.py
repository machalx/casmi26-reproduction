
from collections.abc import Collection, Sequence

import numpy as np

from src.spectra.base import BaseHitSimilarity, BaseSpectrumSimilarity
from src.spectra.datamodels import Spectrum
from src.spectra.fragment_peaks import fragment_peak_count
from src.spectra.library_peaks import LibraryPeaks
from src.spectra.peak_cleaning import PeakCleaner


class PeakHitSimilarity(BaseHitSimilarity):
    """`spectrum_similarity` of the query, cleaned by `peak_cleaner`, with each row's peaks in `library_peaks`."""

    def __init__(
        self,
        library_peaks: LibraryPeaks,
        spectrum_similarity: BaseSpectrumSimilarity,
        peak_cleaner: PeakCleaner | None = None,
    ):
        # The library's peaks, cleaned as the binned index's vectors were.
        self.library_peaks = library_peaks
        self.spectrum_similarity = spectrum_similarity

        self.peak_cleaner = peak_cleaner

    def similarities(self, query: Spectrum, rows: np.ndarray) -> np.ndarray:
        cleaned = self.peak_cleaner.clean(query) if self.peak_cleaner is not None else query
        return np.array(
            [self.spectrum_similarity.score(cleaned, self.library_peaks.spectrum(int(row))) for row in rows],
            dtype=np.float32,
        )


def standardized_sum(columns: Sequence[np.ndarray]) -> np.ndarray:
    """The sum of `columns`, each standardized over its values; a column without spread adds 0."""
    total = np.zeros(len(columns[0]), dtype=np.float64)
    for column in columns:
        values = np.asarray(column, dtype=np.float64)
        spread = values.std()
        if spread > 0:
            total += (values - values.mean()) / spread
    return total


class StandardizedSumHitSimilarity(BaseHitSimilarity):
    """The standardized sum of `hit_similarities` over the hits asked about, read through the logistic function."""

    def __init__(self, hit_similarities: Sequence[BaseHitSimilarity]):
        if len(hit_similarities) < 2:
            raise ValueError("a standardized sum needs two similarities or more")
        self.hit_similarities = hit_similarities

    def similarities(self, query: Spectrum, rows: np.ndarray) -> np.ndarray:
        if len(rows) == 0:
            return np.zeros(0, dtype=np.float32)
        total = standardized_sum([similarity.similarities(query, rows) for similarity in self.hit_similarities])
        return (1.0 / (1.0 + np.exp(-total))).astype(np.float32)


def readable_by_reader(query: Spectrum, adducts: Collection[str], minimum_fragment_peaks: int) -> bool:
    """Whether a reader of `adducts` reads `query`: its adduct is one of them and it has `minimum_fragment_peaks`
    fragment peaks or more."""
    return query.adduct in adducts and fragment_peak_count(query.precursor_mz, query.mzs) >= minimum_fragment_peaks


class ReadableQueryHitSimilarity(BaseHitSimilarity):
    """`reader_similarity` for a query the reader reads (`readable_by_reader`), `fallback` for any other."""

    def __init__(
        self,
        reader_similarity: BaseHitSimilarity,
        fallback: BaseHitSimilarity,
        adducts: Collection[str],
        minimum_fragment_peaks: int,
    ):
        self.reader_similarity = reader_similarity
        self.fallback = fallback
        self.adducts = frozenset(adducts)
        self.minimum_fragment_peaks = minimum_fragment_peaks

    def similarities(self, query: Spectrum, rows: np.ndarray) -> np.ndarray:
        if readable_by_reader(query, self.adducts, self.minimum_fragment_peaks):
            return self.reader_similarity.similarities(query, rows)
        return self.fallback.similarities(query, rows)
