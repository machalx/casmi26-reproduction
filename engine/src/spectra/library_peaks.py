
from collections.abc import Collection, Iterable

import numpy as np

from src.spectra.batch_peaks import cleaned_peaks
from src.spectra.binning import SpectrumBinner
from src.spectra.datamodels import PeakBatch, PeakCleaningConfig, Spectrum, SpectrumPreprocessingConfig
from src.spectra.peak_cleaning import PeakCleaner


class LibraryPeaks:
    """Library spectra's peaks by file position: spectrum i of the store has the peaks `offsets[i]` to
    `offsets[i + 1]`."""

    def __init__(
        self,
        rows: np.ndarray,
        offsets: np.ndarray,
        precursor_mzs: np.ndarray,
        adduct_codes: np.ndarray,
        adducts: tuple[str, ...],
        mzs: np.ndarray,
        intensities: np.ndarray,
    ):
        # The file positions held, rising, and where each one's peaks start and end.
        self.rows = rows
        self.offsets = offsets
        self.precursor_mzs = precursor_mzs
        # Each spectrum's adduct, as a position in `adducts`.
        self.adduct_codes = adduct_codes
        self.adducts = adducts
        self.mzs = mzs
        self.intensities = intensities

    def __len__(self) -> int:
        return len(self.rows)

    def __contains__(self, row: int) -> bool:
        position = np.searchsorted(self.rows, row)
        return bool(position < len(self.rows) and self.rows[position] == row)

    def spectrum(self, row: int) -> Spectrum:
        """The spectrum at file position `row`. Raises KeyError for a position the store doesn't hold."""
        position = int(np.searchsorted(self.rows, row))
        if position >= len(self.rows) or self.rows[position] != row:
            raise KeyError(f"no library spectrum at file position {row}")
        start, end = self.offsets[position], self.offsets[position + 1]
        return Spectrum(
            spectrum_id=f"train_{row}",
            adduct=self.adducts[self.adduct_codes[position]],
            precursor_mz=float(self.precursor_mzs[position]),
            mzs=self.mzs[start:end].astype(np.float64),
            intensities=self.intensities[start:end].astype(np.float64),
        )


class LibraryPeaksCollector:
    """Collects the peaks of the spectra of `adducts` from batches of the file, as `LibraryPeaks`. The binned index's
    build can hand it each batch's peaks as it bins them (`add_peaks`), so the file is read and its peaks found once
    for both."""

    def __init__(
        self,
        preprocessing_config: SpectrumPreprocessingConfig,
        adducts: Collection[str],
        peak_cleaner: PeakCleaner | None = None,
    ):
        self.preprocessing_config = preprocessing_config
        self.adducts = tuple(sorted(adducts))
        self.peak_cleaner = peak_cleaner
        self._parts: dict[str, list[np.ndarray]] = {
            name: [] for name in ("rows", "counts", "precursor_mzs", "adduct_codes", "mzs", "intensities")
        }

    def add(self, batch: PeakBatch) -> None:
        self.add_peaks(batch, *cleaned_peaks(batch, self.preprocessing_config, self.peak_cleaner))

    def add_peaks(self, batch: PeakBatch, row: np.ndarray, mzs: np.ndarray, intensities: np.ndarray) -> None:
        count = len(batch.peak_counts)
        codes = np.array([self._code(adduct) for adduct in batch.adducts], dtype=np.int16)
        wanted = codes >= 0
        kept = wanted[row]
        row, mzs, intensities = row[kept], mzs[kept], np.sqrt(intensities[kept])
        norms = np.sqrt(np.bincount(row, weights=intensities**2, minlength=count))
        intensities = intensities / np.where(norms > 0, norms, 1.0)[row]
        order = np.lexsort((mzs, row))
        positions = np.flatnonzero(wanted)
        self._parts["rows"].append(batch.first_row + positions)
        self._parts["counts"].append(np.bincount(row, minlength=count)[positions])
        self._parts["precursor_mzs"].append(batch.precursor_mzs[positions])
        self._parts["adduct_codes"].append(codes[positions])
        self._parts["mzs"].append(mzs[order].astype(np.float32))
        self._parts["intensities"].append(intensities[order].astype(np.float32))

    def cleans_like(self, spectrum_binner: SpectrumBinner) -> bool:
        """Whether this collector keeps the peaks `spectrum_binner` bins: the same preprocessing and the same peak
        cleaning."""
        return self.preprocessing_config == spectrum_binner.preprocessing_config and _cleaning(
            self.peak_cleaner
        ) == _cleaning(spectrum_binner.peak_cleaner)

    def collected(self) -> LibraryPeaks:
        """The peaks collected so far. Each kind's parts are let go once joined, so the store is never held twice; the
        collector starts empty again."""

        def joined(name: str, dtype) -> np.ndarray:
            parts, self._parts[name] = self._parts[name], []
            return np.concatenate(parts).astype(dtype, copy=False) if parts else np.zeros(0, dtype=dtype)

        counts = joined("counts", np.int64)
        return LibraryPeaks(
            rows=joined("rows", np.int64),
            offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            precursor_mzs=joined("precursor_mzs", np.float64),
            adduct_codes=joined("adduct_codes", np.int16),
            adducts=self.adducts,
            mzs=joined("mzs", np.float32),
            intensities=joined("intensities", np.float32),
        )

    def _code(self, adduct: str) -> int:
        return self.adducts.index(adduct) if adduct in self.adducts else -1


def build_library_peaks(
    peak_batches: Iterable[PeakBatch],
    preprocessing_config: SpectrumPreprocessingConfig,
    adducts: Collection[str],
    peak_cleaner: PeakCleaner | None = None,
) -> LibraryPeaks:
    """The peaks of the spectra in `peak_batches` whose adduct is one of `adducts`."""
    collector = LibraryPeaksCollector(preprocessing_config, adducts, peak_cleaner)
    for batch in peak_batches:
        collector.add(batch)
    return collector.collected()


def _cleaning(peak_cleaner: PeakCleaner | None) -> PeakCleaningConfig | None:
    return peak_cleaner.config if peak_cleaner is not None else None
