
import numpy as np

from src.spectra.datamodels import PeakCleaningConfig, Spectrum

# 13C less 12C, in Da: the distance from a fragment's peak to its copy with one 13C.
C13_SPACING = 1.003355
# The share of carbon atoms that are 13C, and a carbon's mass: a fragment of m/z m has at most about m / 12 carbons,
# so its one-13C copy is at most about m / 12 x 1.1% as tall as itself.
C13_ABUNDANCE = 0.011
CARBON_MASS = 12.0


class PeakCleaner:
    """Drops the peaks its config names: isotope copies, the precursor region, or both."""

    def __init__(self, config: PeakCleaningConfig):
        self.config = config

    def clean(self, spectrum: Spectrum) -> Spectrum:
        """`spectrum`, from `SpectrumPreprocessor`, without the dropped peaks, its intensities scaled back to length 1.
        A spectrum with every peak dropped comes back with none."""
        mzs = np.asarray(spectrum.mzs, dtype=np.float64)
        intensities = np.asarray(spectrum.intensities, dtype=np.float64)
        # The preprocessor took square roots; the squares keep the measured ratios the copy bound reads.
        kept = self.kept_peaks(
            np.zeros(len(mzs), dtype=np.int64), mzs, intensities**2, np.array([spectrum.precursor_mz])
        )
        mzs, intensities = mzs[kept], intensities[kept]
        norm = np.linalg.norm(intensities)
        if norm > 0:
            intensities = intensities / norm
        return spectrum.model_copy(update={"mzs": mzs, "intensities": intensities})

    def kept_peaks(
        self, spectrum_positions: np.ndarray, mzs: np.ndarray, intensities: np.ndarray, precursor_mzs: np.ndarray
    ) -> np.ndarray:
        """Which peaks stay, for the peaks of many spectra at once, in any order: each peak's spectrum (a position in
        `precursor_mzs`), its m/z and its intensity as measured (any scale shared within a spectrum)."""
        kept = np.ones(len(mzs), dtype=bool)
        if self.config.isotope_copies:
            kept &= ~self._isotope_copies(spectrum_positions, mzs, intensities)
        if self.config.precursor_margin_below is not None:
            kept &= mzs <= precursor_mzs[spectrum_positions] - self.config.precursor_margin_below
        return kept

    def _isotope_copies(self, spectrum_positions: np.ndarray, mzs: np.ndarray, intensities: np.ndarray) -> np.ndarray:
        """Whether each peak sits one or two 13C spacings above a more intense peak of its spectrum, within the
        tolerance; with the bound, also no taller than such a copy can be."""
        is_copy = np.zeros(len(mzs), dtype=bool)
        if len(mzs) == 0:
            return is_copy
        order = np.lexsort((mzs, spectrum_positions))
        positions, sorted_mzs, sorted_intensities = spectrum_positions[order], mzs[order], intensities[order]
        # One sorted line for all spectra: a spectrum's peaks start a stride after the previous spectrum's, the stride
        # wider than any m/z plus the largest offset, so a peak's window never reaches into another spectrum.
        stride = np.ceil(sorted_mzs.max()) + 3.0 * C13_SPACING + self.config.isotope_tolerance + 1.0
        line = positions * stride + sorted_mzs
        sorted_copy = np.zeros(len(mzs), dtype=bool)
        for carbons in (1, 2):
            offset = carbons * C13_SPACING
            first = np.searchsorted(line, line - offset - self.config.isotope_tolerance, side="left")
            last = np.searchsorted(line, line - offset + self.config.isotope_tolerance, side="right")
            counts = last - first
            if not counts.any():
                continue
            # Every pair of a peak and a peak at the offset under it, as the greedy cosine pairs its peaks.
            peaks = np.repeat(np.arange(len(line)), counts)
            slice_starts = np.repeat(np.cumsum(counts) - counts, counts)
            fragments = np.repeat(first, counts) + np.arange(counts.sum()) - slice_starts
            copies = sorted_intensities[fragments] > sorted_intensities[peaks]
            if self.config.isotope_copy_bound:
                bound = sorted_mzs[fragments] / CARBON_MASS * C13_ABUNDANCE
                copies &= sorted_intensities[peaks] <= bound * sorted_intensities[fragments]
            sorted_copy[peaks[copies]] = True
        is_copy[order] = sorted_copy
        return is_copy
