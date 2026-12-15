
import math
from collections.abc import Sequence

import numpy as np

from src.candidates.datamodels import FragmentExplanationConfig
from src.chem.structure_fragments import CHARGE_CARRIER, fragment_ions, structure_fragments
from src.spectra.datamodels import Spectrum
from src.towers.base import BaseStructureScorer


class FragmentExplanationScorer(BaseStructureScorer):
    """Scores a structure by the share of the spectra's intensity that its fragments explain."""

    def __init__(self, config: FragmentExplanationConfig):
        self.config = config

    def explained(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray | None:
        """For each of `structures` the explained share of the intensity, from 0 to 1, the mean over the spectra that
        can vote: the ones with peaks and an adduct that has a charge carrier. None when no spectrum can vote. A
        structure RDKit can't read explains nothing."""
        voting = voting_spectra(spectra)
        if not voting:
            return None
        return np.array([self._explained_by(structure, voting) for structure in structures], dtype=np.float64)

    def explained_of_fragments(
        self, spectra: Sequence[Spectrum], fragment_sets: Sequence[tuple[np.ndarray, np.ndarray] | None]
    ) -> np.ndarray | None:
        voting = voting_spectra(spectra)
        if not voting:
            return None
        return np.array(
            [0.0 if found is None else self._explained_by_fragments(*found, voting) for found in fragment_sets],
            dtype=np.float64,
        )

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        explained = self.explained(spectra, structures)
        return np.zeros(len(structures)) if explained is None else explained

    def _explained_by(self, structure: str, spectra: Sequence[Spectrum]) -> float:
        fragments = structure_fragments(structure, self.config.bonds)
        if fragments is None:
            return 0.0
        return self._explained_by_fragments(*fragments, spectra)

    def _explained_by_fragments(self, masses: np.ndarray, costs: np.ndarray, spectra: Sequence[Spectrum]) -> float:
        ions_by_adduct: dict[str, list[np.ndarray]] = {}
        shares = []
        for spectrum in spectra:
            if spectrum.adduct not in ions_by_adduct:
                ions_by_adduct[spectrum.adduct] = fragment_ions(masses, costs, spectrum.adduct, self.config.hydrogens)
            shares.append(self._explained_share(spectrum, ions_by_adduct[spectrum.adduct]))
        return float(np.mean(shares))

    def _explained_share(self, spectrum: Spectrum, ions_by_cost: list[np.ndarray]) -> float:
        mzs = np.asarray(spectrum.mzs, dtype=np.float64)
        intensities = np.asarray(spectrum.intensities, dtype=np.float64)
        tolerance = np.maximum(mzs * self.config.tolerance_ppm * 1e-6, self.config.tolerance_floor)
        explained = np.zeros(len(mzs))
        for cost, ions in enumerate(ions_by_cost):
            if not len(ions):
                continue
            # The whole structure and a fragment of one bond count in full; each bond more takes `bond_penalty` off.
            weight = math.exp(-self.config.bond_penalty * max(cost - 1, 0))
            first = np.searchsorted(ions, mzs - tolerance, side="left")
            last = np.searchsorted(ions, mzs + tolerance, side="right")
            explained = np.where(last > first, np.maximum(explained, weight), explained)
        return float((explained * intensities).sum() / intensities.sum())


def voting_spectra(spectra: Sequence[Spectrum]) -> list[Spectrum]:
    """The spectra that can vote: with peaks, some intensity and an adduct that has a charge carrier."""
    return [
        spectrum
        for spectrum in spectra
        if spectrum.adduct in CHARGE_CARRIER and len(spectrum.mzs) and float(np.sum(spectrum.intensities)) > 0.0
    ]
