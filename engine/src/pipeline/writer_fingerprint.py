"""Use spectrum-predicted fingerprint scores to order finished writer candidates."""

import logging
from collections.abc import Sequence

import numpy as np

from src.candidates.datamodels import MassEvidence
from src.public_stack.datamodels import QuerySpectrum
from src.public_stack.fitted_bit_selection import pack_structures
from src.public_stack.rte_fingerprint_scorer import score_selected_bits
from src.public_stack.spectral_residual_model import SpectralResidualModel
from src.spectra.datamodels import Spectrum

logger = logging.getLogger(__name__)


def writer_query_spectra(molecule_id: str, spectra: Sequence[Spectrum]) -> list[QuerySpectrum]:
    """Keep their measured peaks and energies for the residual model's own cleaning and rounding."""
    return [
        QuerySpectrum(
            molecule_id=molecule_id,
            precursor_mz=spectrum.precursor_mz,
            adduct=spectrum.adduct,
            mzs=spectrum.mzs.astype(np.float32, copy=False),
            intensities=spectrum.intensities.astype(np.float32, copy=False),
            ionization_mode="positive" if spectrum.adduct.endswith("+") else "negative",
            collision_energies=spectrum.acquisition.collision_energies_ev or None,
        )
        for spectrum in spectra
    ]


def score_written_fingerprints(structures: Sequence[str], positions: np.ndarray, logits: np.ndarray) -> np.ndarray:
    return score_selected_bits(structures, positions, logits, pack_structures)


class WrittenFingerprintScorer:
    """Score only the writer's finished structures with the released spectrum reader."""

    def __init__(self, model: SpectralResidualModel):
        self.model = model

    def __call__(self, evidence: MassEvidence, structures: Sequence[str]) -> np.ndarray | None:
        logits = self.model.predict(writer_query_spectra(evidence.molecule_id, evidence.measured_spectra))
        if logits is None:
            return None
        try:
            return score_written_fingerprints(structures, self.model.positions, logits)
        except ValueError:
            logger.warning("Could not fingerprint the writer's structures for %s", evidence.molecule_id, exc_info=True)
            return None
