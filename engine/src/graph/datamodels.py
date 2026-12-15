
import numpy as np
from pydantic import ConfigDict, Field

from src.common.datamodels import FrozenModel


class StructureGraph(FrozenModel):
    """A structure's heavy atoms as integer features, its bonds, and every pair's shortest-path distance."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # One row an atom: element, formal charge, aromatic, hydrogens, heavy neighbours, in a ring (`ATOM_FEATURE_SIZES`).
    atom_features: np.ndarray
    # One row a bond: its two atoms, its kind (`bond_code`) and whether it lies in a ring.
    bond_atoms: np.ndarray
    bond_codes: np.ndarray
    bond_rings: np.ndarray
    distances: np.ndarray

    @property
    def atom_count(self) -> int:
        return len(self.atom_features)


class GraphEncoderConfig(FrozenModel):
    """The graph encoder: a transformer over a structure's heavy atoms and one graph token, its attention biased by
    each pair's path distance and, between neighbours, by their bond (Graphormer's way)."""

    width: int = Field(default=256, gt=0)
    layers: int = Field(default=6, ge=1)
    heads: int = Field(default=8, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    # Attention limited to atoms within this many bonds (the control for the locality assumption); None is no limit.
    within_bonds: int | None = Field(default=None, ge=1)
