from enum import StrEnum

import numpy as np
from pydantic import ConfigDict, Field

from src.common.datamodels import FrozenModel


class FormulaRule(StrEnum):

    # The rings and double bonds, C - (H + halogens)/2 + (N + P)/2 + 1, are a whole number. C2H6O: 0.
    WHOLE_RINGS = "whole rings and double bonds"
    # ... and none below zero: no more hydrogens than an open chain of the heavy atoms holds. C2H8O: -1.
    NO_NEGATIVE_RINGS = "no rings below zero"
    # An odd nominal mass has an odd number of nitrogens. For these valences it is the first rule again (R5).
    NITROGEN_PARITY = "nitrogen parity"


class FormulaEnumerationConfig(FrozenModel):

    # The most atoms of each element beside carbon and hydrogen, which the mass bounds. A natural product or a drug

    limits: dict[str, int] = Field(
        default_factory=lambda: {"N": 8, "O": 16, "P": 2, "S": 3, "F": 3, "Cl": 2, "Br": 1, "I": 1}
    )
    # A formula without carbon is not an organic molecule.
    min_carbons: int = Field(default=1, ge=0)

    tolerance_ppm: float = Field(default=5.0, gt=0.0)
    # The window when the first holds no formula.
    widened_tolerance_ppm: float = Field(default=10.0, gt=0.0)
    # A tuple, not a set: the settings' fingerprint is taken of their JSON, and a set's order changes between runs.
    rules: tuple[FormulaRule, ...] = tuple(FormulaRule)


class FragmentSet(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The structure's heavy atoms, in RDKit's order, and its hydrogens.
    atom_count: int
    hydrogen_count: int
    # The neutral mass of the whole structure with its hydrogens.
    whole_mass: float
    # Fragment i holds atom j when `members[i, j]`.
    members: np.ndarray
    # The bonds (RDKit's bond indices) between fragment i and the rest, -1 after the last: two columns, or `max_bonds`.
    cut_bonds: np.ndarray
    # The hydrogens on each fragment's own atoms, and its neutral mass with them.
    hydrogens: np.ndarray
    masses: np.ndarray

    @property
    def fragment_count(self) -> int:
        return len(self.masses)

    @property
    def bonds_broken(self) -> np.ndarray:
        """How many bonds cut each fragment out: 1 or 2."""
        return (self.cut_bonds >= 0).sum(axis=1)
