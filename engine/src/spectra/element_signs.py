
from collections.abc import Sequence

import numpy as np

from src.spectra.datamodels import ElementSignConfig, ElementSigns, Spectrum


class ElementSignReader:
    """Reads the signs of `ElementSignConfig` from a molecule's spectra."""

    def __init__(self, config: ElementSignConfig):
        self.config = config

    def signs(self, spectra: Sequence[Spectrum]) -> ElementSigns:
        """What any of `spectra` shows."""
        return ElementSigns(
            chlorine_or_bromine=any(
                self.shows_isotope_partner(spectrum)
                for spectrum in spectra
                if spectrum.adduct in self.config.partner_adducts
            ),
            bromine=any(
                self.shows_bromide(spectrum) for spectrum in spectra if spectrum.adduct in self.config.bromide_adducts
            ),
        )

    def shows_isotope_partner(self, spectrum: Spectrum) -> bool:
        """Whether the precursor peak is seen and has a partner `partner_shift` above it of `partner_share` of its
        height or more."""
        mzs, intensities = _finite_peaks(spectrum)
        if not len(mzs):
            return False
        precursor = self._strongest_near(mzs, intensities, spectrum.precursor_mz)
        if precursor is None or intensities[precursor] < self.config.precursor_share * intensities.max():
            return False
        # The partner is looked for above the precursor peak as measured, not above the precursor's stated m/z.
        partner = self._strongest_near(mzs, intensities, mzs[precursor] + self.config.partner_shift)
        return partner is not None and intensities[partner] >= self.config.partner_share * intensities[precursor]

    def shows_bromide(self, spectrum: Spectrum) -> bool:
        """Whether a peak within `bromide_tolerance` of the bromide ion is `bromide_share` of the largest peak or
        more."""
        mzs, intensities = _finite_peaks(spectrum)
        if not len(mzs):
            return False
        near = np.abs(mzs - self.config.bromide_mz) <= self.config.bromide_tolerance
        return bool(near.any()) and intensities[near].max() >= self.config.bromide_share * intensities.max()

    def _strongest_near(self, mzs: np.ndarray, intensities: np.ndarray, mz: float) -> int | None:
        """The position of the strongest peak within the tolerance of `mz`; None when there is none."""
        tolerance = max(self.config.tolerance, self.config.tolerance_ppm * 1e-6 * mz)
        near = np.flatnonzero(np.abs(mzs - mz) <= tolerance)
        return int(near[np.argmax(intensities[near])]) if len(near) else None


def _finite_peaks(spectrum: Spectrum) -> tuple[np.ndarray, np.ndarray]:
    """The spectrum's peaks with a finite, positive m/z and intensity."""
    mzs = np.asarray(spectrum.mzs, dtype=np.float64)
    intensities = np.asarray(spectrum.intensities, dtype=np.float64)
    keep = np.isfinite(mzs) & np.isfinite(intensities) & (mzs > 0) & (intensities > 0)
    return mzs[keep], intensities[keep]
