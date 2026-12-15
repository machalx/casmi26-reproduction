
from collections.abc import Sequence

import numpy as np

from src.candidates.base import BaseCandidateGenerator
from src.candidates.datamodels import Candidate, MassEvidence, ScanScore, SpectralLibraryGeneratorConfig
from src.candidates.mass_evidence import mass_errors_ppm
from src.candidates.mass_match import mass_matched_positions
from src.candidates.spectral_library import SpectralLibrary
from src.candidates.structure_index import StructureIndex
from src.spectra.base import BaseSpectrumSimilarity
from src.spectra.datamodels import Spectrum
from src.spectra.peak_cleaning import PeakCleaner


class SpectralLibraryCandidateGenerator(BaseCandidateGenerator):
    """Proposes library structures that match the molecule's mass, best spectral match first."""

    def __init__(
        self,
        spectral_library: SpectralLibrary,
        structure_index: StructureIndex,
        spectrum_similarity: BaseSpectrumSimilarity,
        config: SpectralLibraryGeneratorConfig,
        peak_cleaner: PeakCleaner | None = None,
    ):
        self.spectral_library = spectral_library
        self.structure_index = structure_index
        self.spectrum_similarity = spectrum_similarity
        self.config = config
        # Without one, the molecule's spectra are compared as the preprocessor left them.
        self.peak_cleaner = peak_cleaner

    def generate(self, evidence: MassEvidence, *, mass_readings: MassEvidence | None = None) -> list[Candidate]:
        if not evidence.spectra:
            return []
        compared_spectra = (
            evidence.spectra
            if self.peak_cleaner is None
            else tuple(self.peak_cleaner.clean(spectrum) for spectrum in evidence.spectra)
        )
        pool = [
            Candidate(
                structure_key=self.structure_index.keys[position],
                smiles=self.structure_index.smiles[position],
                score=self._score(compared_spectra, self.structure_index.keys[position]),
                mass_error_ppm=mass_error,
            )
            for position, mass_error in mass_matched_positions(
                self.structure_index,
                mass_readings or evidence,
                self.config.search_tolerance_ppm,
                self.config.mass_tolerance_ppm,
            )
        ]
        pool.sort(key=lambda candidate: (-candidate.score, abs(candidate.mass_error_ppm), candidate.smiles))
        return pool + self._padding(evidence, pool)

    def library_score(self, evidence: MassEvidence, structure_key: str) -> float | None:
        if not evidence.spectra:
            return None
        compared_spectra = (
            evidence.spectra
            if self.peak_cleaner is None
            else tuple(self.peak_cleaner.clean(spectrum) for spectrum in evidence.spectra)
        )
        return self._score(compared_spectra, structure_key) or None

    def scan_scores(self, evidence: MassEvidence, structure_key: str) -> list[ScanScore]:
        """Each of the molecule's spectra against the structure `structure_key`, in the evidence's order: the
        spectrum's adduct, whether the structure has a reference of that adduct or of its stand-in, and the best
        similarity `_spectrum_score` gives (0 without one). The library score is their similarities' mean."""
        compared_spectra = (
            evidence.spectra
            if self.peak_cleaner is None
            else tuple(self.peak_cleaner.clean(spectrum) for spectrum in evidence.spectra)
        )
        return [
            ScanScore(
                spectrum_id=spectrum.spectrum_id,
                adduct=spectrum.adduct,
                has_reference=bool(self._compared_references(spectrum, structure_key)[0]),
                similarity=self._spectrum_score(spectrum, structure_key),
            )
            for spectrum in compared_spectra
        ]

    def _score(self, spectra: Sequence[Spectrum], structure_key: str) -> float:
        return float(np.mean([self._spectrum_score(spectrum, structure_key) for spectrum in spectra]))

    def _compared_references(self, spectrum: Spectrum, structure_key: str) -> tuple[Sequence[Spectrum], float]:
        references = self.spectral_library.spectra(structure_key, spectrum.adduct)
        if references:
            return references, 1.0
        related_adducts = self.config.related_adducts
        stand_in = related_adducts.stand_in(spectrum.adduct) if related_adducts is not None else None
        if stand_in is None:
            return (), 0.0
        related_adduct, discount = stand_in
        return self.spectral_library.spectra(structure_key, related_adduct), discount

    def _spectrum_score(self, spectrum: Spectrum, structure_key: str) -> float:
        """The best similarity of `spectrum` to the structure's references of its adduct, when it has any."""
        references, discount = self._compared_references(spectrum, structure_key)
        if not references:
            return 0.0
        return discount * self._best_similarity(spectrum, references)

    def _best_similarity(self, spectrum: Spectrum, references: Sequence[Spectrum]) -> float:
        """The best similarity of `spectrum` to any of `references`; 0 when there are none."""
        return max((self.spectrum_similarity.score(spectrum, reference) for reference in references), default=0.0)

    def _padding(self, evidence: MassEvidence, pool: list[Candidate]) -> list[Candidate]:
        """The structures nearest in mass, outside the pool, until there are `min_candidates`: a wrong guess costs only
        its slot, and no molecule is left without a candidate."""
        missing = self.config.min_candidates - len(pool)
        if missing <= 0:
            return []
        pooled = {candidate.structure_key for candidate in pool}
        padding = []
        for position in self.structure_index.nearest(evidence.neutral_mass, self.config.min_candidates + len(pool)):
            structure_key = self.structure_index.keys[position]
            if structure_key in pooled:
                continue
            mass_errors = mass_errors_ppm(evidence, self.structure_index.masses[position])
            padding.append(
                Candidate(
                    structure_key=structure_key,
                    smiles=self.structure_index.smiles[position],
                    score=0.0,
                    mass_error_ppm=float(np.median(mass_errors)),
                    in_pool=False,
                )
            )
        return padding[:missing]
