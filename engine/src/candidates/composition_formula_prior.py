
from collections import Counter
from collections.abc import Iterable

import numpy as np

from src.candidates.base import BaseFormulaPrior
from src.chem.formula import heteroatom_pattern, smiles_heteroatom_pattern


class CompositionFormulaPrior(BaseFormulaPrior):
    """Counts known structures by the heteroatom pattern of each formula."""

    def __init__(self, pattern_counts: Counter[tuple[int, ...]]):
        self.pattern_counts = pattern_counts

    @classmethod
    def of_structures(cls, smiles: Iterable[str]) -> "CompositionFormulaPrior":
        """The prior of the structures `smiles`; a structure with an element outside the ten counts for nothing."""
        return cls(Counter(pattern for pattern in map(smiles_heteroatom_pattern, smiles) if pattern is not None))

    def structure_counts(self, formulas: np.ndarray) -> np.ndarray:
        return np.array(
            [self.pattern_counts.get(heteroatom_pattern(formula), 0) for formula in formulas], dtype=np.int64
        )
