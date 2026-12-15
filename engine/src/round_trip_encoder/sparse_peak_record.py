"""The native RTE vector beside a sparse record of measured nominal peaks."""

import numpy as np

from src.round_trip_encoder.peak_objective import FRAGMENT_BINS

NATIVE_VALUES = 256
SPARSE_PEAKS = 64
RECORD_VALUES = NATIVE_VALUES + 2 * SPARSE_PEAKS
BLOCK_ROWS = 512


def pack_sparse_peaks(z: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Keep native z and 64 (nominal mass, root intensity) pairs as 384 float32 values."""
    if (
        z.ndim != 2
        or z.shape[1] != NATIVE_VALUES
        or bins.shape != (len(z), FRAGMENT_BINS)
        or z.dtype != np.float32
        or bins.dtype != np.float32
    ):
        raise ValueError("expected one 256-value vector and one nominal histogram per scan, both float32")
    if not np.isfinite(z).all():
        raise ValueError("expected finite native spectrum vectors")
    record = np.empty((len(z), RECORD_VALUES), dtype=np.float32)
    record[:, :NATIVE_VALUES] = z
    record[:, NATIVE_VALUES:] = sparse_peak_pairs(bins).reshape(len(z), 2 * SPARSE_PEAKS)
    return record


def sparse_peak_pairs(bins: np.ndarray) -> np.ndarray:
    """The measured 64 mass and root-intensity pairs, independent of the learned query coordinates."""
    if (
        bins.ndim != 2
        or bins.shape[1] != FRAGMENT_BINS
        or bins.dtype != np.float32
        or not np.isfinite(bins).all()
        or (bins < 0).any()
    ):
        raise ValueError("Expected finite nonnegative nominal peak bins")
    pairs = np.empty((len(bins), SPARSE_PEAKS, 2), dtype=np.float32)
    for start in range(0, len(bins), BLOCK_ROWS):
        rows = slice(start, start + BLOCK_ROWS)
        block = bins[rows]
        mass = np.argsort(-block, axis=1, stable=True)[:, :SPARSE_PEAKS]
        amplitude = np.take_along_axis(block, mass, axis=1)
        pairs[rows, :, 0] = np.where(amplitude > 0, mass, 0)
        pairs[rows, :, 1] = amplitude
    return pairs


def unpack_sparse_peaks(record: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover native z and the measured sparse histogram without rescaling its amplitudes."""
    if record.dtype != np.float32 or record.ndim != 2 or record.shape[1] != RECORD_VALUES:
        raise ValueError("a sparse peak record has exactly 384 float32 values per scan")
    pair = record[:, NATIVE_VALUES:].reshape(-1, SPARSE_PEAKS, 2)
    masses, amplitudes = pair[..., 0], pair[..., 1]
    if (
        not np.isfinite(record).all()
        or (masses < 0).any()
        or (masses >= FRAGMENT_BINS).any()
        or (masses != np.floor(masses)).any()
        or (amplitudes < 0).any()
        or ((masses != 0) & (amplitudes == 0)).any()
    ):
        raise ValueError("invalid nominal mass or root intensity in the sparse peak record")
    kept = amplitudes > 0
    sorted_masses = np.sort(np.where(kept, masses, FRAGMENT_BINS), axis=1)
    if ((sorted_masses[:, 1:] < FRAGMENT_BINS) & (np.diff(sorted_masses, axis=1) == 0)).any():
        raise ValueError("a recorded nominal mass occurs twice in the sparse peak record")
    bins = np.zeros((len(record), FRAGMENT_BINS), dtype=np.float32)
    row, column = np.nonzero(kept)
    bins[row, masses[row, column].astype(np.intp)] = amplitudes[row, column]
    return record[:, :NATIVE_VALUES], bins


def sparse_spectrum_scores(
    query: np.ndarray,
    library: np.ndarray,
    *,
    native_scores: np.ndarray | None = None,
    query_root_intensities: np.ndarray | None = None,
) -> np.ndarray:
    """Score one sparse64 measured record against other records from the same RTE.

    Average the native structure-query cosine and the cosine of root intensities aligned by
    nominal fragment mass. An empty peak distribution contributes zero. For a shortlist from
    an existing spectrum index, pass its native similarities in the same row order to preserve
    that index's precision. Supply decoded root intensities to compare a predicted energy
    with the same references. Returns one float32 score per library row.
    """
    if query.shape != (RECORD_VALUES,):
        raise ValueError("Expected one 384-value sparse query record")
    if library.ndim != 2 or library.shape[1] != RECORD_VALUES or library.dtype != np.float32:
        raise ValueError("Expected a float32 matrix of sparse library records")
    if native_scores is not None and (
        native_scores.shape != (len(library),)
        or not np.issubdtype(native_scores.dtype, np.floating)
        or not np.isfinite(native_scores).all()
    ):
        raise ValueError("Expected one finite native similarity per library row")
    query_vector, query_bins = unpack_sparse_peaks(query[None, :])
    if query_root_intensities is not None:
        if (
            query_root_intensities.shape != (FRAGMENT_BINS,)
            or query_root_intensities.dtype != np.float32
            or not np.isfinite(query_root_intensities).all()
            or (query_root_intensities < 0).any()
        ):
            raise ValueError("Expected finite nonnegative float32 root intensities on the nominal mass grid")
        query_bins = query_root_intensities[None, :]
    query_peaks = query_bins[0] / max(float(np.linalg.norm(query_bins, axis=1)[0]), 1e-12)
    scores = np.empty(len(library), dtype=np.float32)
    for first in range(0, len(library), BLOCK_ROWS):
        group = slice(first, first + BLOCK_ROWS)
        vectors, bins = unpack_sparse_peaks(library[group])
        bins /= np.maximum(np.linalg.norm(bins, axis=1, keepdims=True), 1e-12)
        native = vectors @ query_vector[0] if native_scores is None else native_scores[group]
        peak_cosines = np.einsum("ij,j->i", bins, query_peaks)
        scores[group] = 0.5 * (native + peak_cosines)
    return scores
