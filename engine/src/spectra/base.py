from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn

from src.spectra.datamodels import Spectrum, SpectrumHits


class BaseSpectrumSimilarity(ABC):
    """How alike two preprocessed spectra are: 0 when nothing matches, 1 for the same peaks."""

    @abstractmethod
    def score(self, query: Spectrum, reference: Spectrum) -> float:
        """The similarity of `query` to `reference`, both from `SpectrumPreprocessor`."""


class BaseHitSimilarity(ABC):

    @abstractmethod
    def similarities(self, query: Spectrum, rows: np.ndarray) -> np.ndarray:
        """The similarity of `query` (from `SpectrumPreprocessor`) to the library spectrum at each of `rows`, as
        float32 in their order."""


class BaseSpectrumIndex(ABC):

    @abstractmethod
    def search(self, query: Spectrum, count: int) -> SpectrumHits:
        """The `count` library spectra most like `query` (from `SpectrumPreprocessor`), best first; fewer when fewer
        resemble it at all."""

    @abstractmethod
    def restricted_to(self, rows: np.ndarray) -> "BaseSpectrumIndex":
        """The same index, searching only the library spectra at `rows`: the library a validation protocol allows."""


class BaseSpectrumReader(nn.Module, ABC):

    @abstractmethod
    def read(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        added: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One hidden vector for each spectrum."""
