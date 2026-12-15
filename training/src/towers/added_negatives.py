
import numpy as np
import torch


class AddedNegativeSampler:
    """Draws a quota of wrong structures among the added catalog's structures of each true structure's mass."""

    def __init__(
        self,
        added_rows: np.ndarray,
        structure_masses: np.ndarray,
        true_rows: np.ndarray,
        tolerance_ppm: float,
        quota: int,
        device: torch.device,
    ):
        rows = np.asarray(added_rows, dtype=np.int64)
        rows = rows[np.argsort(structure_masses[rows], kind="stable")]
        masses = structure_masses[rows]
        margins = structure_masses[true_rows] * tolerance_ppm * 1e-6
        first = np.searchsorted(masses, structure_masses[true_rows] - margins, side="left")
        # How many added structures share each true structure's mass.
        self.counts = np.searchsorted(masses, structure_masses[true_rows] + margins, side="right") - first
        self.quota = quota
        self._rows = torch.as_tensor(np.concatenate([rows, np.zeros(1, dtype=np.int64)]), device=device)
        self._first = torch.as_tensor(first, device=device)
        self._counts = torch.as_tensor(self.counts, device=device)

    def mix(
        self, drawn: torch.Tensor, wrong_rows: torch.Tensor, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`wrong_rows` (a row a spectrum) with its last `quota` slots drawn from the added structures of the drawn
        structure's mass, where it has any, and the number of slots so drawn."""
        size = len(drawn)
        counts = self._counts[drawn][:, None]
        chance = torch.rand((size, self.quota), device=wrong_rows.device, generator=generator)
        picked = self._rows[self._first[drawn][:, None] + (chance * counts).long()]
        has_added = (counts > 0).expand(size, self.quota)
        mixed = wrong_rows.clone()
        mixed[:, -self.quota :] = torch.where(has_added, picked, wrong_rows[:, -self.quota :])
        return mixed, has_added.sum()
