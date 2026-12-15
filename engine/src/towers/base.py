from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from src.spectra.datamodels import Spectrum


class BaseStructureScorer(ABC):

    # True for a scorer that reads a molecule's spectra as measured, not preprocessed: a stage that has both hands it
    # the measured ones (`NativeSeparationScorer`, whose network was trained on raw peaks).
    reads_measured: bool = False

    @abstractmethod
    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        """One number for each of `structures` (SMILES): how well it explains `spectra`, one molecule's spectra from
        `SpectrumPreprocessor`. Higher is better; zeros without spectra."""
