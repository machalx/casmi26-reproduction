
from collections.abc import Collection, Iterable, Sequence

import numpy as np

from src.spectra.acquisition import condition_matrix
from src.spectra.batch_peaks import padded_peaks
from src.spectra.datamodels import BagOfPeaksConfig, PeakArrays, PeakBatch, Spectrum


def training_peak_arrays(
    peak_batches: Iterable[PeakBatch], config: BagOfPeaksConfig, rows: Collection[int] | np.ndarray
) -> PeakArrays:
    """The spectra of `peak_batches` at file positions `rows` whose adduct the network knows, cleaned and padded.

    All 2.2 million training spectra of the ten test adducts take about 2.2 GB.
    """
    wanted = np.zeros(0, dtype=bool)
    kept_rows, mzs, intensities, precursor_mzs, adduct_codes = [], [], [], [], []
    codes = {adduct: code for code, adduct in enumerate(config.adducts)}
    allowed = np.asarray(sorted(rows), dtype=np.int64)
    for batch in peak_batches:
        batch_rows = batch.first_row + np.arange(len(batch.peak_counts))
        batch_codes = np.array([codes.get(adduct, -1) for adduct in batch.adducts])
        wanted = (batch_codes >= 0) & np.isin(batch_rows, allowed, assume_unique=True)
        if not wanted.any():
            continue
        batch_mzs, batch_intensities = padded_peaks(batch, config.preprocessing)
        kept_rows.append(batch_rows[wanted])
        mzs.append(batch_mzs[wanted])
        intensities.append(batch_intensities[wanted])
        precursor_mzs.append(batch.precursor_mzs[wanted].astype(np.float32))
        adduct_codes.append(batch_codes[wanted])
    if not kept_rows:
        return _empty(config)
    return PeakArrays(
        rows=np.concatenate(kept_rows),
        mzs=np.concatenate(mzs),
        intensities=np.concatenate(intensities),
        precursor_mzs=np.concatenate(precursor_mzs),
        adduct_codes=np.concatenate(adduct_codes).astype(np.int64),
    )


def appended_peak_arrays(first: PeakArrays, second: PeakArrays, second_offset: int) -> PeakArrays:
    """`second`'s spectra after `first`'s, its file positions moved by `second_offset` (the first file's length), so
    that a supplement's rows stay apart from the competition's. Both must pad to the same number of peaks."""
    return PeakArrays(
        rows=np.concatenate([first.rows, second.rows + second_offset]),
        mzs=np.concatenate([first.mzs, second.mzs]),
        intensities=np.concatenate([first.intensities, second.intensities]),
        precursor_mzs=np.concatenate([first.precursor_mzs, second.precursor_mzs]),
        adduct_codes=np.concatenate([first.adduct_codes, second.adduct_codes]),
        conditions=None
        if first.conditions is None or second.conditions is None
        else np.concatenate([first.conditions, second.conditions]),
    )


def kept_peak_arrays(arrays: PeakArrays, kept: np.ndarray) -> PeakArrays:
    """The spectra of `arrays` where the mask `kept` holds, in their order (`--leave-out-off-precursor`)."""
    return PeakArrays(
        rows=arrays.rows[kept],
        mzs=arrays.mzs[kept],
        intensities=arrays.intensities[kept],
        precursor_mzs=arrays.precursor_mzs[kept],
        adduct_codes=arrays.adduct_codes[kept],
        conditions=None if arrays.conditions is None else arrays.conditions[kept],
    )


def spectra_without_peaks(arrays: PeakArrays) -> np.ndarray:
    """A mask of the spectra with no valid peak after cleaning (review C10): every intensity is the padding's 0. A
    trainer does not draw them: such a spectrum teaches a network to guess a structure from the precursor and the
    adduct alone. Example: intensities ((0.8, 0.6), (0.0, 0.0)) give (False, True)."""
    return ~(np.asarray(arrays.intensities) > 0).any(axis=1)


def spectrum_peak_arrays(spectra: Sequence[Spectrum], config: BagOfPeaksConfig) -> PeakArrays:
    """`spectra`, each already cleaned by `SpectrumPreprocessor`, as the arrays the network reads. Every spectrum's
    adduct must be one the network knows."""
    if not spectra:
        return _empty(config)
    codes = {adduct: code for code, adduct in enumerate(config.adducts)}
    max_peaks = config.preprocessing.max_peaks
    mzs = np.zeros((len(spectra), max_peaks), dtype=np.float32)
    intensities = np.zeros((len(spectra), max_peaks), dtype=np.float32)
    for position, spectrum in enumerate(spectra):
        peaks = min(len(spectrum.mzs), max_peaks)
        mzs[position, :peaks] = spectrum.mzs[:peaks]
        intensities[position, :peaks] = spectrum.intensities[:peaks]
    return PeakArrays(
        rows=np.arange(len(spectra)),
        mzs=mzs,
        intensities=intensities,
        precursor_mzs=np.array([spectrum.precursor_mz for spectrum in spectra], dtype=np.float32),
        adduct_codes=np.array([codes[spectrum.adduct] for spectrum in spectra], dtype=np.int64),
        conditions=condition_matrix(
            [spectrum.acquisition.collision_energies_ev for spectrum in spectra],
            [spectrum.acquisition.collision_energy_unit_text for spectrum in spectra],
            [spectrum.acquisition.instrument_text for spectrum in spectra],
        ),
    )


def _empty(config: BagOfPeaksConfig) -> PeakArrays:
    max_peaks = config.preprocessing.max_peaks
    return PeakArrays(
        rows=np.zeros(0, dtype=np.int64),
        mzs=np.zeros((0, max_peaks), dtype=np.float32),
        intensities=np.zeros((0, max_peaks), dtype=np.float32),
        precursor_mzs=np.zeros(0, dtype=np.float32),
        adduct_codes=np.zeros(0, dtype=np.int64),
    )
