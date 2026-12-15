
from collections.abc import Sequence

import numpy as np


class StructureIndex:
    """Structures, each a key, a SMILES and an exact mass, looked up by mass.

    Example: with ethanol (`CCO`, 46.041865 Da) and dimethyl ether (`COC`, the same mass) in the index, `within(46.0419,
    10)` returns both.
    """

    def __init__(self, keys: Sequence[str], smiles: Sequence[str], masses: Sequence[float] | np.ndarray):
        if not len(keys) == len(smiles) == len(masses):
            raise ValueError(f"{len(keys)} keys, {len(smiles)} SMILES and {len(masses)} masses")
        order = np.argsort(np.asarray(masses, dtype=np.float64), kind="stable")
        self.keys = np.asarray(keys, dtype=object)[order]
        self.smiles = np.asarray(smiles, dtype=object)[order]
        self.masses = np.asarray(masses, dtype=np.float64)[order]

    def __len__(self) -> int:
        return len(self.masses)

    def within(self, mass: float, tolerance_ppm: float) -> np.ndarray:
        """The positions of the structures within `tolerance_ppm` of `mass`, by increasing mass."""
        margin = mass * tolerance_ppm * 1e-6
        first = np.searchsorted(self.masses, mass - margin, side="left")
        last = np.searchsorted(self.masses, mass + margin, side="right")
        return np.arange(first, last)

    def nearest(self, mass: float, count: int) -> np.ndarray:
        """The positions of the `count` structures nearest to `mass`, nearest first."""
        center = int(np.searchsorted(self.masses, mass))
        window = np.arange(max(center - count, 0), min(center + count, len(self.masses)))
        distances = np.abs(self.masses[window] - mass)
        return window[np.argsort(distances, kind="stable")][:count]
