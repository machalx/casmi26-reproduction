from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence

import torch

from src.decoder.datamodels import (
    AnalogBatch,
    CatalogAnalogOverride,
    FormulaHypothesis,
    StructureLogProbabilities,
    WrittenStructure,
)
from src.spectra.datamodels import Spectrum


class BaseStructureJudge(ABC):

    @abstractmethod
    def log_probabilities(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> StructureLogProbabilities:
        """The log-probability of each of `structures` (SMILES) given `spectra`, one molecule's spectra from
        `SpectrumPreprocessor`, and given its formula alone. None for both without spectra."""


class BaseStructureWriter(ABC):

    @abstractmethod
    def written(self, spectra: Sequence[Spectrum], formula: FormulaHypothesis) -> list[WrittenStructure]:
        """The structures of `formula` written for `spectra`, one molecule's spectra from `SpectrumPreprocessor`:
        one a canonical SMILES with the best log-probability it was written with, the most probable first. Empty
        without spectra."""

    def written_for_hypotheses(
        self, spectra: Sequence[Spectrum], hypotheses: Sequence[FormulaHypothesis]
    ) -> list[list[WrittenStructure]]:
        """`written` for each of `hypotheses`, in their order. A writer that can read the spectra once for all of
        them does so here."""
        return [self.written(spectra, formula) for formula in hypotheses]


class BaseAnalogRetriever(ABC):
    """Retrieves top-k training analog structures for query spectra while respecting split and tautomer exclusions."""

    @abstractmethod
    def retrieve(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        *,
        excluded_connectivity_keys: Sequence[str | None] | None = None,
        excluded_structure_keys: Sequence[str | None] | None = None,
        query_vectors: torch.Tensor | None = None,
        min_similarity: float | None = None,
        catalog_override: CatalogAnalogOverride | None = None,
        include_connectivity_keys: bool = False,
    ) -> AnalogBatch:
        """Retrieve up to `top_k` distinct-connectivity analog structures per query row."""

    @abstractmethod
    def restricted_to(
        self,
        *,
        excluded_structure_keys: Collection[str] = (),
        excluded_connectivity_keys: Collection[str] = (),
    ) -> "BaseAnalogRetriever":
        """Return a view of this retriever that also masks out the named structures and connectivity keys."""
