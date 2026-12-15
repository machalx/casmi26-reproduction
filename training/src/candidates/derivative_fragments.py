
from collections.abc import Sequence

import numpy as np

from src.chem.structure_fragments import structure_fragments

# Daltons a stored mass unit is.
MASS_UNIT = 1e-5
# The count of a structure RDKit can't read.
UNREADABLE = -1


def sparse_fragments(
    smiles: Sequence[str], max_bonds: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For `smiles`: each structure's count of distinct fragment masses (int32, `UNREADABLE` for one RDKit can't
    read), the offsets of its fragments in the flat arrays (int64, from 0, one more than the structures), the flat
    masses (uint32, in `MASS_UNIT`s, increasing within a structure) and their costs (uint8, the fewest bonds)."""
    counts = np.zeros(len(smiles), dtype=np.int32)
    masses: list[np.ndarray] = []
    costs: list[np.ndarray] = []
    for row, text in enumerate(smiles):
        found = structure_fragments(text, max_bonds)
        if found is None:
            counts[row] = UNREADABLE
            continue
        fragment_masses, fragment_costs = found
        kept = fragment_costs > 0
        counts[row] = int(kept.sum())
        masses.append(np.rint(fragment_masses[kept] / MASS_UNIT).astype(np.uint32))
        costs.append(fragment_costs[kept].astype(np.uint8))
    offsets = np.zeros(len(smiles) + 1, dtype=np.int64)
    np.cumsum(np.maximum(counts, 0), out=offsets[1:])
    flat_masses = np.concatenate(masses) if masses else np.zeros(0, dtype=np.uint32)
    flat_costs = np.concatenate(costs) if costs else np.zeros(0, dtype=np.uint8)
    return counts, offsets, flat_masses, flat_costs
