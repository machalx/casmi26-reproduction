
import numpy as np

from src.spectra.datamodels import PeakBatch, SpectrumPreprocessingConfig
from src.spectra.peak_cleaning import PeakCleaner


def strongest_peaks(
    batch: PeakBatch, config: SpectrumPreprocessingConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The valid peaks of each spectrum of `batch`, at most `max_peaks` of them, the most intense kept: each peak's
    spectrum (its position in the batch), its rank in that spectrum by falling intensity (0 for the strongest), its
    m/z and its raw intensity. Valid: finite, positive, and no further above the precursor than the margin."""
    count = len(batch.peak_counts)
    row = np.repeat(np.arange(count), batch.peak_counts)
    mzs, intensities = batch.mzs, batch.intensities
    keep = np.isfinite(mzs) & np.isfinite(intensities) & (mzs > 0) & (intensities > 0)
    keep &= mzs <= batch.precursor_mzs[row] + config.precursor_margin
    mzs, intensities, row = mzs[keep], intensities[keep], row[keep]

    # Sort by spectrum, then by falling intensity (ties by m/z, so the choice is deterministic), and keep the first.
    order = np.lexsort((mzs, -intensities, row))
    mzs, intensities, row = mzs[order], intensities[order], row[order]
    rank = np.arange(len(row)) - np.searchsorted(row, np.arange(count))[row]
    strongest = rank < config.max_peaks
    return row[strongest], rank[strongest], mzs[strongest], intensities[strongest]


def cleaned_peaks(
    batch: PeakBatch, config: SpectrumPreprocessingConfig, peak_cleaner: PeakCleaner | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row, _, mzs, intensities = strongest_peaks(batch, config)
    if peak_cleaner is not None:
        kept = peak_cleaner.kept_peaks(row, mzs, intensities, batch.precursor_mzs)
        row, mzs, intensities = row[kept], mzs[kept], intensities[kept]
    return row, mzs, intensities


def padded_peaks(batch: PeakBatch, config: SpectrumPreprocessingConfig) -> tuple[np.ndarray, np.ndarray]:
    """Each spectrum of `batch` as one row of `max_peaks` m/z values and one of intensities, zeros after its last
    peak. The intensities are square roots scaled to length 1, as `SpectrumPreprocessor` leaves them.

    Example with `max_peaks` 3: a spectrum with peaks (100.0, 0.25) and (150.0, 1.0) becomes m/z [150, 100, 0] and
    intensities [0.894, 0.447, 0].
    """
    count = len(batch.peak_counts)
    row, rank, peak_mzs, peak_intensities = strongest_peaks(batch, config)
    mzs = np.zeros((count, config.max_peaks), dtype=np.float32)
    intensities = np.zeros((count, config.max_peaks), dtype=np.float32)
    mzs[row, rank] = peak_mzs
    intensities[row, rank] = np.sqrt(peak_intensities)
    norms = np.linalg.norm(intensities, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mzs, intensities / norms
