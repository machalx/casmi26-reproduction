
from abc import ABC, abstractmethod
from collections.abc import Sequence

from src.forward.datamodels import GeneratedSpectrum, SpectrumCondition


class BaseSpectrumPredictor(ABC):
    """Predicts the spectra of structures under conditions."""

    @abstractmethod
    def generated(
        self, structures: Sequence[str], conditions: Sequence[SpectrumCondition]
    ) -> list[list[GeneratedSpectrum | None]]:
        """For each of `structures` (SMILES), its generated spectrum under each of `conditions`; None for a structure
        RDKit can't read, too large, or a condition the predictor does not support."""

    @abstractmethod
    def supports(self, condition: SpectrumCondition) -> bool:
        """Whether a spectrum under `condition` can vote."""
