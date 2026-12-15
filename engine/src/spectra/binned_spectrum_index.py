
from collections.abc import Collection, Iterable

import numpy as np
from scipy import sparse

from src.spectra.base import BaseSpectrumIndex
from src.spectra.binning import SpectrumBinner
from src.spectra.datamodels import PeakBatch, Spectrum, SpectrumHits
from src.spectra.library_peaks import LibraryPeaksCollector

EMPTY_HITS = SpectrumHits(rows=np.array([], dtype=np.int64), similarities=np.array([], dtype=np.float32))


class BinnedSpectrumIndex(BaseSpectrumIndex):
    """Library spectra as binned unit vectors, one block of rows for each adduct."""

    def __init__(
        self,
        blocks: dict[str, tuple[np.ndarray, sparse.csr_matrix]],
        spectrum_binner: SpectrumBinner,
        allowed: dict[str, np.ndarray] | None = None,
    ):
        # For each adduct: the file positions of its library spectra, rising, and their vectors as a matrix of bins by
        # spectra, the spectra in the same order.
        self.blocks = blocks
        self.spectrum_binner = spectrum_binner
        # For each adduct, which of its spectra may be returned; all of them when the adduct is absent.
        self.allowed = allowed or {}

    @property
    def spectrum_count(self) -> int:
        return sum(len(rows) for rows, _ in self.blocks.values())

    def restricted_to(self, rows: np.ndarray) -> "BinnedSpectrumIndex":
        rows = np.unique(rows)
        allowed = {
            adduct: np.isin(block_rows, rows, assume_unique=True) for adduct, (block_rows, _) in self.blocks.items()
        }
        return BinnedSpectrumIndex(self.blocks, self.spectrum_binner, allowed)

    def search(self, query: Spectrum, count: int) -> SpectrumHits:
        if query.adduct not in self.blocks or count <= 0:
            return EMPTY_HITS
        block_rows, spectra_by_bin = self.blocks[query.adduct]
        vector = self.spectrum_binner.with_neighbour_bins(self.spectrum_binner.bin_spectrum(query))
        similarities = (vector @ spectra_by_bin).toarray().ravel()
        if query.adduct in self.allowed:
            similarities[~self.allowed[query.adduct]] = 0.0
        found = np.flatnonzero(similarities > 0)
        if len(found) > count:
            found = found[np.argpartition(-similarities[found], count - 1)[:count]]
        # Best first; equal similarities by file position, so the order is deterministic.
        found = found[np.lexsort((block_rows[found], -similarities[found]))]
        return SpectrumHits(rows=block_rows[found], similarities=np.minimum(similarities[found], 1.0))


# Cache-friendly sub-batch size for per-spectrum peak sorting/binning when `isotope_copies` is off.
BINNING_CHUNK_ROWS = 256


def _iter_chunked_views(batch: PeakBatch, chunk_rows: int = BINNING_CHUNK_ROWS) -> Iterable[PeakBatch]:
    """Slice `batch` into zero-copy views of at most `chunk_rows` consecutive spectra, advancing `first_row`."""
    total = len(batch.peak_counts)
    if total <= chunk_rows:
        yield batch
        return
    offsets = np.empty(total + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(batch.peak_counts, out=offsets[1:])
    for start in range(0, total, chunk_rows):
        end = min(start + chunk_rows, total)
        p_start = int(offsets[start])
        p_end = int(offsets[end])
        yield PeakBatch.model_construct(
            first_row=batch.first_row + start,
            adducts=batch.adducts[start:end],
            precursor_mzs=batch.precursor_mzs[start:end],
            peak_counts=batch.peak_counts[start:end],
            mzs=batch.mzs[p_start:p_end],
            intensities=batch.intensities[p_start:p_end],
        )


def build_binned_spectrum_index(
    peak_batches: Iterable[PeakBatch],
    spectrum_binner: SpectrumBinner,
    adducts: Collection[str],
    library_peaks_collector: LibraryPeaksCollector | None = None,
) -> BinnedSpectrumIndex:
    """The index of the spectra in `peak_batches` whose adduct is one of `adducts`: the adducts the queries will have."""
    if library_peaks_collector is not None and not library_peaks_collector.cleans_like(spectrum_binner):
        raise ValueError("the library peaks collector cleans peaks otherwise than the binner: they cannot share a pass")
    use_chunks = spectrum_binner.peak_cleaner is None or not spectrum_binner.peak_cleaner.config.isotope_copies
    matrices, batch_adducts, first_rows = [], [], []
    for batch in peak_batches:
        views = _iter_chunked_views(batch) if use_chunks else (batch,)
        sub_matrices = []
        for view in views:
            peaks = spectrum_binner.cleaned_peaks(view)
            sub_matrices.append(spectrum_binner.bin_peaks(len(view.peak_counts), *peaks))
            if library_peaks_collector is not None:
                library_peaks_collector.add_peaks(view, *peaks)
        batch_matrix = sub_matrices[0] if len(sub_matrices) == 1 else sparse.vstack(sub_matrices, format="csr")
        matrices.append(batch_matrix)
        batch_adducts.extend(batch.adducts)
        first_rows.append(batch.first_row)
    if not matrices:
        return BinnedSpectrumIndex({}, spectrum_binner)
    matrix = sparse.vstack(matrices, format="csr")
    rows = np.concatenate(
        [
            first_row + np.arange(batch_matrix.shape[0])
            for first_row, batch_matrix in zip(first_rows, matrices, strict=True)
        ]
    )
    spectrum_adducts = np.array(batch_adducts, dtype=object)
    blocks = {}
    for adduct in sorted(adducts):
        positions = np.flatnonzero(spectrum_adducts == adduct)
        if len(positions):
            blocks[adduct] = (rows[positions], matrix[positions].T.tocsr())
    return BinnedSpectrumIndex(blocks, spectrum_binner)
