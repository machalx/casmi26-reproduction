from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable, Sequence

import numpy as np

from src.encoder.datamodels import LibraryEmbeddings
from src.spectra.datamodels import PeakBatch, Spectrum


class BaseSpectrumEncoder(ABC):

    embedding_size: int

    @abstractmethod
    def embed(self, spectra: Sequence[Spectrum]) -> np.ndarray:
        """One row for each of `spectra` (from `SpectrumPreprocessor`): its embedding. Every adduct must be one the
        encoder reads."""

    @abstractmethod
    def embed_library(self, peak_batches: Iterable[PeakBatch], adducts: Collection[str]) -> LibraryEmbeddings:
        """The embeddings of the raw spectra in `peak_batches` whose adduct is one of `adducts` and one the encoder
        reads."""
