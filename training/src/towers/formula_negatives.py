"""Draw a quota of same-formula structures from the permitted training candidate database."""

from collections.abc import Sequence
from functools import cache

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.chem.connectivity_key import ConnectivityKeyer


class FormulaNegativePool:
    """One deduplicated list of eligible candidates per measured training structure."""

    def __init__(
        self,
        smiles: Sequence[str],
        eligible: np.ndarray,
        shown: np.ndarray,
        true_rows: np.ndarray,
        tuning_rows: np.ndarray,
        first: np.ndarray,
        last: np.ndarray,
        seed: int,
    ):
        @cache
        def formula(row: int) -> str | None:
            mol = Chem.MolFromSmiles(smiles[row])
            return CalcMolFormula(mol) if mol is not None else None

        keyer = ConnectivityKeyer()
        excluded = {keyer.key(smiles[row]) for row in tuning_rows} | {None}
        known_keys: dict[int, str] = {}
        candidates_by_mass = {}
        rng = np.random.default_rng(seed)
        pools = []
        for row, low, high in zip(true_rows, first, last, strict=True):
            own_formula = formula(int(row))
            own_key = keyer.key(smiles[row])
            if own_formula is None or own_key is None:
                pools.append(np.empty(0, dtype=np.int64))
                continue
            # Rows of the same formula should already be in the same mass window. The explicit window also
            # preserves the training task when a source has rounded or inconsistent exact masses.
            lookup = (own_formula, low, high)
            if lookup not in candidates_by_mass:
                matching = shown[low:high]
                same_formula = []
                for candidate in matching[eligible[matching]]:
                    if formula(int(candidate)) == own_formula:
                        key = keyer.key(smiles[candidate])
                        if key not in excluded:
                            same_formula.append((candidate, key))
                            known_keys[int(candidate)] = key
                candidates_by_mass[lookup] = same_formula
            unique = {}
            for candidate, key in candidates_by_mass[lookup]:
                if key != own_key:
                    unique.setdefault(key, candidate)
            pools.append(rng.permutation(np.fromiter(unique.values(), dtype=np.int64)))
            known_keys[int(row)] = own_key
        self.counts = np.array([len(pool) for pool in pools], dtype=np.int64)
        self.starts = np.cumsum(self.counts) - self.counts
        self.rows = np.concatenate([*pools, np.zeros(1, dtype=np.int64)])
        self.identities = np.arange(len(smiles))
        codes = {}
        for row, key in known_keys.items():
            self.identities[row] = codes.setdefault(key, row)

    def sampler(self, device: torch.device, quota: int) -> "FormulaNegativeSampler":
        return FormulaNegativeSampler(self.rows, self.starts, self.counts, self.identities, device, quota)


class FormulaNegativeSampler:
    def __init__(self, rows, starts, counts, identities, device: torch.device, quota: int):
        self.rows, self.starts, self.counts, self.identities = (
            torch.as_tensor(values, device=device) for values in (rows, starts, counts, identities)
        )
        self.slots = torch.arange(quota, device=device)[None, :]

    def mix(self, drawn, true_rows, ordinary_rows, chance):
        """Replace up to the quota, keeping ordinary draws where same-formula candidates run out."""
        counts = self.counts[drawn, None]
        offset = (chance[:, :1] * counts).long()
        positions = self.starts[drawn, None] + (offset + self.slots) % counts.clamp_min(1)
        chosen = self.rows[positions]
        valid = self.slots < counts
        fallback = torch.cat(
            [
                torch.where(valid, true_rows[:, None], ordinary_rows[:, : self.slots.numel()]),
                ordinary_rows[:, self.slots.numel() :],
            ],
            dim=1,
        )
        same = self.identities[fallback][:, None, :] == self.identities[chosen][:, :, None]
        duplicates = (same & valid[:, :, None]).any(dim=1)
        fallback = torch.where(duplicates, true_rows[:, None], fallback)
        fallback[:, : self.slots.numel()] = torch.where(valid, chosen, fallback[:, : self.slots.numel()])
        return fallback, valid.sum()
