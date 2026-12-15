from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
import torch

from src.spectra.datamodels import Spectrum


class BaseFingerprintPredictor(ABC):

    # The fingerprint predicted: Morgan of this radius and size, so candidates are fingerprinted the same way.
    fingerprint_radius: int
    fingerprint_size: int

    reads_formula: bool = False

    @abstractmethod
    def predict(self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None) -> np.ndarray:
        """One row for each of `spectra` (from `SpectrumPreprocessor`): the probability of each fingerprint bit."""


class BaseMeasurementReader(ABC):

    fingerprint_radius: int
    fingerprint_size: int

    @abstractmethod
    def read(self, spectra: Sequence[Spectrum]) -> np.ndarray:
        """The probability of each bit (`fingerprint_size`,) for one measurement's `spectra`, cleaned by
        `SpectrumPreprocessor`; zeros without a spectrum."""

    @abstractmethod
    def read_slots(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        """The readings of many measurements (measurements, bits), each from its present slots: `mzs` and
        `intensities` (measurements, slots, peaks) as the bag-of-peaks arrays hold a cleaned spectrum,
        `precursor_mzs`, `adduct_codes` and `present` (measurements, slots). A measurement without a present slot
        reads zeros."""
