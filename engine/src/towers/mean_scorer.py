from collections.abc import Sequence

import numpy as np

from src.spectra.datamodels import Spectrum
from src.towers.base import BaseStructureScorer


class MeanStructureScorer(BaseStructureScorer):

    def __init__(self, structure_scorers: Sequence[BaseStructureScorer]):
        if not structure_scorers:
            raise ValueError("a mean needs at least one structure scorer")
        self.structure_scorers = structure_scorers

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        return np.mean([scorer.scores(spectra, structures) for scorer in self.structure_scorers], axis=0)
