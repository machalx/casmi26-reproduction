from collections.abc import Sequence

from src.candidates.datamodels import ReferenceTag
from src.spectra.datamodels import Spectrum


class SpectralLibrary:

    def __init__(self):
        self._spectra: dict[str, dict[str, list[Spectrum]]] = {}
        self._tags: dict[str, dict[str, list[ReferenceTag | None]]] = {}
        self.spectrum_count = 0

    def add(self, structure_key: str, spectrum: Spectrum, tag: ReferenceTag | None = None) -> None:
        self._spectra.setdefault(structure_key, {}).setdefault(spectrum.adduct, []).append(spectrum)
        self._tags.setdefault(structure_key, {}).setdefault(spectrum.adduct, []).append(tag)
        self.spectrum_count += 1

    def spectra(self, structure_key: str, adduct: str) -> Sequence[Spectrum]:
        """The reference spectra of the structure `structure_key` measured as `adduct`; empty when there are none."""
        return self._spectra.get(structure_key, {}).get(adduct, ())

    def tags(self, structure_key: str, adduct: str) -> Sequence[ReferenceTag | None]:
        """The tags of `spectra(structure_key, adduct)`, in the same order; None for a spectrum added without one."""
        return self._tags.get(structure_key, {}).get(adduct, ())

    @property
    def structure_count(self) -> int:
        return len(self._spectra)
