
import math
from collections.abc import Sequence

import numpy as np

from src.public_stack.adduct_table import PublicAdductTable
from src.public_stack.datamodels import QuerySpectrum, SpectrumView

# The network's number for a mode: +1 positive, -1 negative. A molecule's merged views are made in this order.
MODES = (1.0, -1.0)
POSITIVE = "positive"
MOST_PEAKS = 160
TRAINING_CACHE_PEAKS = 512
# Peaks up to this far above the precursor are kept.
ABOVE_PRECURSOR = 2.0
# The smallest share of the base peak a kept peak has.
INTENSITY_FLOOR = 1e-3
# Peaks closer than this, in Da, are one peak of a merged spectrum.
MERGE_TOLERANCE = 0.005
MOST_MERGED = 8


def canonical_ionization_mode(mode: str | None, adduct: str) -> str:
    """Normalize measured competition and organizer source labels to the reader vocabulary."""
    normalized = (mode or "").strip().lower().removeprefix("esi ")
    expected = {"+": POSITIVE, "-": "negative"}.get(adduct[-1:])
    if normalized not in (POSITIVE, "negative") or normalized != expected:
        raise ValueError(f"Unsupported or contradictory measured polarity: {mode!r}, {adduct!r}")
    return normalized


def _no_peaks() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(0, np.float32), np.zeros(0, np.float32)


def preclean_acquisition(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Make the original single-acquisition cache, with at most 512 linearly normalized peaks."""
    in_range = (mzs > 0) & (mzs <= precursor_mz + ABOVE_PRECURSOR)
    if not in_range.any():
        return _no_peaks()
    masses = mzs[in_range]
    signal = np.asarray(intensities[in_range], np.float64)
    base = signal.max()
    if base <= 0:
        return _no_peaks()
    large = np.flatnonzero(signal >= base * INTENSITY_FLOOR)
    if len(large) > TRAINING_CACHE_PEAKS:
        # The fixed-build cache chooses the highest suffix of an ascending intensity sort.
        large = large[np.argsort(signal[large])[-TRAINING_CACHE_PEAKS:]]
    ordered = large[np.argsort(masses[large])]
    return masses[ordered].astype(np.float32), (signal[ordered] / base).astype(np.float32)


class SpectrumViewReader:
    """Turns a molecule's spectra into the network's views.

    Example: a molecule with two positive spectra and one negative gives three single views and two merged ones,
    the positive first."""

    def __init__(self, adduct_table: PublicAdductTable):
        self.adduct_table = adduct_table

    def single_views(self, spectra: Sequence[QuerySpectrum]) -> list[SpectrumView]:
        """A view a spectrum, in the given order."""
        views = []
        for spectrum in spectra:
            energy, energies = self._energy(spectrum)
            mzs, intensities = self.cleaned_peaks(spectrum.mzs, spectrum.intensities, spectrum.precursor_mz)
            known = not math.isnan(energy)
            views.append(
                SpectrumView(
                    mzs=mzs,
                    intensities=intensities,
                    precursor_mz=float(spectrum.precursor_mz),
                    adduct_index=self.adduct_table.index(spectrum.adduct),
                    energy=energy if known else 0.0,
                    energy_known=1.0 if known else 0.0,
                    merged_count=min(energies, MOST_MERGED),
                    mode=self._mode(spectrum),
                )
            )
        return views

    def merged_views(self, spectra: Sequence[QuerySpectrum]) -> list[SpectrumView]:
        """A view a mode that has a spectrum: the positive spectra merged, then the negative ones."""
        views = []
        for mode in MODES:
            group = [spectrum for spectrum in spectra if self._mode(spectrum) == mode]
            if not group:
                continue
            precursor_mz = float(np.median([float(spectrum.precursor_mz) for spectrum in group]))
            merged_mzs, merged_intensities = self.merged_peaks(group)
            mzs, intensities = self.cleaned_peaks(merged_mzs, merged_intensities, precursor_mz)
            energies = [self._energy(spectrum) for spectrum in group]
            known = [energy for energy, _ in energies if not math.isnan(energy)]
            adducts = [spectrum.adduct for spectrum in group]
            views.append(
                SpectrumView(
                    mzs=mzs,
                    intensities=intensities,
                    precursor_mz=precursor_mz,
                    # `max` gives the first of the adducts that share the largest count.
                    adduct_index=self.adduct_table.index(max(adducts, key=adducts.count)),
                    energy=float(np.mean(known)) if known else 0.0,
                    energy_known=1.0 if known else 0.0,
                    merged_count=min(sum(max(1, count) for _, count in energies), MOST_MERGED),
                    mode=mode,
                )
            )
        return views

    def cleaned_peaks(
        self, mzs: np.ndarray, intensities: np.ndarray, precursor_mz: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The peaks the network reads of one peak list, by m/z, float32: the m/z and the square roots of the
        intensities' shares of the base peak. Two empty arrays when no peak is left."""
        mzs = np.asarray(mzs, np.float64)
        intensities = np.asarray(intensities, np.float64)
        if len(mzs) == 0:
            return _no_peaks()
        in_range = (mzs <= precursor_mz + ABOVE_PRECURSOR) & (mzs > 0)
        mzs, intensities = mzs[in_range], intensities[in_range]
        if len(mzs) == 0 or intensities.max() <= 0:
            return _no_peaks()
        intensities = intensities / intensities.max()
        strong = intensities >= INTENSITY_FLOOR
        mzs, intensities = mzs[strong], intensities[strong]
        if len(mzs) > MOST_PEAKS:
            # numpy's default sort, as theirs: not stable, see the module's note.
            most_intense = np.argsort(-intensities)[:MOST_PEAKS]
            mzs, intensities = mzs[most_intense], intensities[most_intense]
        by_mz = np.argsort(mzs)
        return mzs[by_mz].astype(np.float32), np.sqrt(intensities[by_mz]).astype(np.float32)

    def merged_peaks(self, spectra: Sequence[QuerySpectrum]) -> tuple[np.ndarray, np.ndarray]:
        """The peaks of several spectra as one list by m/z, float32, the intensities as shares of each spectrum's
        own base peak. A spectrum without a peak, or whose largest intensity is 0 or below, adds nothing.

        Example: the peaks (100.000, 1.0) of one spectrum and (100.003, 0.4), (150.0, 1.0) of another merge to
        (100.000, 1.0), (150.0, 1.0): the two near 100 are 0.003 Da apart and the more intense stays."""
        all_mzs, all_intensities = [], []
        for spectrum in spectra:
            mzs = np.asarray(spectrum.mzs, np.float64)
            intensities = np.asarray(spectrum.intensities, np.float64)
            if len(mzs) == 0 or intensities.max() <= 0:
                continue
            all_mzs.append(mzs)
            all_intensities.append(intensities / intensities.max())
        if not all_mzs:
            return _no_peaks()
        mzs = np.concatenate(all_mzs)
        intensities = np.concatenate(all_intensities)
        by_mz = np.argsort(mzs)
        mzs, intensities = mzs[by_mz], intensities[by_mz]
        kept = np.ones(len(mzs), bool)
        last = 0
        for peak in range(1, len(mzs)):
            if mzs[peak] - mzs[last] < MERGE_TOLERANCE:
                if intensities[peak] >= intensities[last]:
                    kept[last] = False
                    last = peak
                else:
                    kept[peak] = False
            else:
                last = peak
        return mzs[kept].astype(np.float32), intensities[kept].astype(np.float32)

    def _energy(self, spectrum: QuerySpectrum) -> tuple[float, int]:
        """The spectrum's mean collision energy (nan when it has no list, an empty one, or a missing entry in it) and
        the number of its energies, 1 without a list or with an empty one."""
        energies = np.asarray(spectrum.collision_energies or (), dtype=np.float64)
        if not len(energies):
            return math.nan, 1
        return float(energies.mean()), len(energies)

    def _mode(self, spectrum: QuerySpectrum) -> float:
        return 1.0 if spectrum.ionization_mode == POSITIVE else -1.0
