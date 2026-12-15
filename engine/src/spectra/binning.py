
import numpy as np
from scipy import sparse

from src.spectra.batch_peaks import cleaned_peaks
from src.spectra.datamodels import BinnedSpectrumIndexConfig, PeakBatch, Spectrum, SpectrumPreprocessingConfig
from src.spectra.peak_cleaning import PeakCleaner


class SpectrumBinner:
    """Turns spectra into unit vectors over m/z bins."""

    def __init__(
        self,
        preprocessing_config: SpectrumPreprocessingConfig,
        index_config: BinnedSpectrumIndexConfig,
        peak_cleaner: PeakCleaner | None = None,
    ):
        self.preprocessing_config = preprocessing_config
        self.index_config = index_config
        # Without one, the peaks the preprocessor keeps are binned as they are.
        self.peak_cleaner = peak_cleaner
        self.dimensions = int(index_config.max_mz / index_config.bin_width) + 1

    def bins(self, mzs: np.ndarray) -> np.ndarray:
        """Each m/z's bin: `floor(m/z / bin_width)`, the last bin for anything above `max_mz`."""
        return np.minimum((mzs / self.index_config.bin_width).astype(np.int64), self.dimensions - 1)

    def bin_batch(self, batch: PeakBatch) -> sparse.csr_matrix:
        """One row for each spectrum of `batch`, raw from the file: cleaned, binned, of length 1 (0 without peaks)."""
        return self.bin_peaks(len(batch.peak_counts), *self.cleaned_peaks(batch))

    def cleaned_peaks(self, batch: PeakBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The peaks of `batch` this binner bins, as `cleaned_peaks` gives them: each peak's spectrum, m/z and raw
        intensity."""
        return cleaned_peaks(batch, self.preprocessing_config, self.peak_cleaner)

    def bin_peaks(self, count: int, row: np.ndarray, mzs: np.ndarray, intensities: np.ndarray) -> sparse.csr_matrix:
        """One row for each of `count` spectra from peaks already cleaned (`cleaned_peaks`): binned, of length 1."""
        # Building from (row, bin) pairs sums the peaks that share a bin.
        matrix = sparse.csr_matrix(
            (np.sqrt(intensities).astype(np.float32), (row, self.bins(mzs))), shape=(count, self.dimensions)
        )
        return _unit_rows(matrix)

    def bin_spectrum(self, spectrum: Spectrum) -> sparse.csr_matrix:
        """`spectrum`, already cleaned by `SpectrumPreprocessor`, as a matrix of one row."""
        if self.peak_cleaner is not None:
            spectrum = self.peak_cleaner.clean(spectrum)
        columns = self.bins(np.asarray(spectrum.mzs, dtype=np.float64))
        values = np.asarray(spectrum.intensities, dtype=np.float32)
        matrix = sparse.csr_matrix(
            (values, (np.zeros(len(columns), dtype=np.int64), columns)), shape=(1, self.dimensions)
        )
        return _unit_rows(matrix)

    def with_neighbour_bins(self, matrix: sparse.csr_matrix) -> sparse.csr_matrix:
        """`matrix` with every value copied into `neighbour_bins` bins on each side: a query peak that also answers
        for its neighbours. Example with one neighbour: a peak in bin 30,304 also fills bins 30,303 and 30,305."""
        coordinates = matrix.tocoo()
        shifts = range(-self.index_config.neighbour_bins, self.index_config.neighbour_bins + 1)
        rows = np.concatenate([coordinates.row for _ in shifts])
        columns = np.concatenate([coordinates.col + shift for shift in shifts])
        values = np.concatenate([coordinates.data for _ in shifts])
        inside = (columns >= 0) & (columns < self.dimensions)
        return sparse.csr_matrix((values[inside], (rows[inside], columns[inside])), shape=matrix.shape)


def _unit_rows(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    """Each row divided by its length; a row of zeros stays."""
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return (sparse.diags((1.0 / norms).astype(np.float32)) @ matrix).tocsr()
