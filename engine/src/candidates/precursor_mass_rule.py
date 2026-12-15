import numpy as np

from src.candidates.base import BaseCandidateRule
from src.candidates.datamodels import MassEvidence
from src.candidates.mass_evidence import mass_errors_ppm
from src.chem.mass import exact_mass


class PrecursorMassRule(BaseCandidateRule):

    name = "H2 the precursor mass agrees"

    def __init__(self, tolerance_ppm: float):
        self.tolerance_ppm = tolerance_ppm

    def rejects(self, smiles: str, evidence: MassEvidence) -> bool:
        structure_mass = exact_mass(smiles)
        if structure_mass is None:
            return True
        if not evidence.spectra:
            return False
        return bool(np.median(np.abs(mass_errors_ppm(evidence, structure_mass))) > self.tolerance_ppm)
