from functools import lru_cache

from src.candidates.base import BaseCandidateRule
from src.candidates.datamodels import MassEvidence
from src.chem.element_counts import element_counts


class AdductAtomsRule(BaseCandidateRule):

    name = "H11 the adduct's atoms exist"

    def __init__(self, cache_size: int | None = 1_000_000):
        # Candidate pools repeat structures across molecules and protocols.
        self._element_counts = lru_cache(maxsize=cache_size)(element_counts)

    def rejects(self, smiles: str, evidence: MassEvidence) -> bool:
        counts = self._element_counts(smiles)
        if counts is None:
            return True
        return any(
            counts.get(element, 0) + change < 0
            for adduct in evidence.adducts
            for element, change in adduct.atom_change.items()
        )
