
import numpy as np

from src.forward.datamodels import GeneratedSpectrum, MatchConfig
from src.spectra.datamodels import PeakCleaningConfig, Spectrum
from src.spectra.peak_cleaning import PeakCleaner


class MeasuredPeaks:
    """A measured spectrum's peaks as the match score reads them: m/z sorted, and each peak's share of the
    intensity. The spectrum comes from `SpectrumPreprocessor`, whose intensities are square roots."""

    def __init__(self, mzs: np.ndarray, shares: np.ndarray):
        self.mzs = mzs
        self.shares = shares

    @classmethod
    def of(cls, spectrum: Spectrum, config: MatchConfig) -> "MeasuredPeaks":
        cleaner = PeakCleaner(
            PeakCleaningConfig(
                isotope_copies=config.isotope_copies_out,
                isotope_copy_bound=config.isotope_copies_out,
                precursor_margin_below=config.precursor_margin_below,
            )
        )
        mzs = np.asarray(spectrum.mzs, dtype=np.float64)
        intensities = np.asarray(spectrum.intensities, dtype=np.float64) ** 2
        kept = cleaner.kept_peaks(
            np.zeros(len(mzs), dtype=np.int64), mzs, intensities, np.array([spectrum.precursor_mz])
        )
        mzs, intensities = mzs[kept], intensities[kept]
        order = np.argsort(mzs, kind="stable")
        mzs, intensities = mzs[order], intensities[order]
        total = intensities.sum()
        return cls(mzs, intensities / total if total > 0 else intensities)

    @property
    def empty(self) -> bool:
        return not len(self.mzs) or float(self.shares.sum()) <= 0.0


def peak_assignment(channel_mzs: np.ndarray, peak_mzs: np.ndarray, config: MatchConfig) -> np.ndarray:
    """For each channel m/z, the position of the measured peak (sorted `peak_mzs`) it lands on, or -1: the nearer of
    its two neighbours, if within that peak's tolerance (`tolerance_ppm` of the peak's m/z, at least the floor)."""
    channel_mzs = np.asarray(channel_mzs, dtype=np.float64)
    if not len(peak_mzs) or not len(channel_mzs):
        return np.full(len(channel_mzs), -1, dtype=np.int64)
    above = np.clip(np.searchsorted(peak_mzs, channel_mzs), 0, len(peak_mzs) - 1)
    below = np.clip(above - 1, 0, len(peak_mzs) - 1)
    nearer = np.where(np.abs(peak_mzs[below] - channel_mzs) <= np.abs(peak_mzs[above] - channel_mzs), below, above)
    tolerance = np.maximum(peak_mzs[nearer] * config.tolerance_ppm * 1e-6, config.tolerance_floor)
    return np.where(np.abs(peak_mzs[nearer] - channel_mzs) <= tolerance, nearer, -1)


def landed_shares(measured: MeasuredPeaks, generated: GeneratedSpectrum, config: MatchConfig) -> np.ndarray:
    if measured.empty or not len(generated.mzs):
        return np.zeros(len(measured.mzs))
    assignment = peak_assignment(generated.mzs, measured.mzs, config)
    landed = assignment >= 0
    return np.bincount(assignment[landed], weights=generated.shares[landed], minlength=len(measured.mzs))


def match_score(measured: MeasuredPeaks, generated: GeneratedSpectrum, config: MatchConfig) -> float:
    """`m(c, S)`, from 0 to 1."""
    if measured.empty or not len(generated.mzs):
        return 0.0
    return float(np.sqrt(measured.shares * landed_shares(measured, generated, config)).sum())


def merged_channels(mzs: np.ndarray, shares: np.ndarray, decimals: int = 5) -> GeneratedSpectrum:
    """Channels of one m/z (to `decimals`) as one ion with their shares summed, the shares scaled to sum 1."""
    keep = shares > 0
    rounded = np.round(np.asarray(mzs, dtype=np.float64)[keep], decimals)
    distinct, positions = np.unique(rounded, return_inverse=True)
    summed = np.bincount(positions, weights=np.asarray(shares, dtype=np.float64)[keep], minlength=len(distinct))
    total = summed.sum()
    return GeneratedSpectrum(mzs=distinct, shares=summed / total if total > 0 else summed)
