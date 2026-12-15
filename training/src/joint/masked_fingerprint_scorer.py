
from collections.abc import Sequence

import numpy as np

from src.chem.fingerprint import StructureFingerprinter
from src.fingerprint.masked.reading import MaskedCandidateScorer, MaskedScorePart, part_scores
from src.spectra.datamodels import Spectrum
from src.towers.base import BaseStructureScorer


class MaskedFingerprintScorer(BaseStructureScorer):
    """Scores a structure by a part of the masked network's reading 2."""

    def __init__(
        self,
        structure_fingerprinter: StructureFingerprinter,
        candidate_scorer: MaskedCandidateScorer,
        adducts: Sequence[str],
        part: MaskedScorePart = MaskedScorePart.SCORE,
    ):
        """`adducts`: the adducts the network reads; a spectrum of another is left out."""
        self.structure_fingerprinter = structure_fingerprinter
        self.candidate_scorer = candidate_scorer
        self.adducts = frozenset(adducts)
        self.part = part

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        """NaN for every structure when no spectrum is of the network's adducts."""
        readable = [spectrum for spectrum in spectra if spectrum.adduct in self.adducts]
        if not readable:
            return np.full(len(structures), np.nan)
        if not structures:
            return np.zeros(0)
        bits = self.structure_fingerprinter.bits(list(structures)).astype(bool)
        return part_scores(self.part, *self.candidate_scorer.parts(readable, bits))
