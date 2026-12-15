
from collections.abc import Sequence

import numpy as np
import torch
from torch.nn import functional

# A structure without a formula is in no formula group.
NO_FORMULA = -1


def separation_scores(separation_logits: torch.Tensor, candidate_bits: torch.Tensor) -> torch.Tensor:
    """Each candidate's separation score: the sum of its reading's separation logits over its set bits.
    `separation_logits` (readings, bits); `candidate_bits` (readings, candidates, bits) of 0 and 1. Returns (readings,
    candidates)."""
    return torch.einsum("rb,rcb->rc", separation_logits, candidate_bits.to(separation_logits.dtype))


def separation_scores_of_one(separation_logits: np.ndarray, candidate_bits: np.ndarray) -> np.ndarray:
    """`separation_scores` for one reading: `separation_logits` (bits,), `candidate_bits` (candidates, bits)."""
    return candidate_bits.astype(np.float64) @ np.asarray(separation_logits, dtype=np.float64)


def separation_loss(
    separation_logits: torch.Tensor,
    true_bits: torch.Tensor,
    true_keys: torch.Tensor,
    rival_bits: torch.Tensor,
    rival_kept: torch.Tensor,
) -> torch.Tensor:
    """The mean over a step's spectra of minus the log of the true structure's softmax share among its candidates.

    Spectrum i (`separation_logits[i]`, its structure's bits `true_bits[i]` and connectivity key code `true_keys[i]`)
    has as candidates its true structure, its training isomers (`rival_bits[i]`, those of `rival_kept[i]`) and the other
    true structures of the step, but for those of its own connectivity key (the same structure drawn twice, or a
    tautomer)."""
    count = len(separation_logits)
    in_step = separation_logits @ true_bits.to(separation_logits.dtype).T
    own_key = true_keys[:, None] == true_keys[None, :]
    itself = torch.eye(count, dtype=torch.bool, device=separation_logits.device)
    in_step = in_step.masked_fill(own_key & ~itself, float("-inf"))
    close = separation_scores(separation_logits, rival_bits).masked_fill(~rival_kept, float("-inf"))
    candidates = torch.cat([in_step, close], dim=1)
    return functional.cross_entropy(candidates, torch.arange(count, device=separation_logits.device))


class SameFormulaRivals:
    """For each structure, its training isomers: the training structures of its formula with another connectivity key. A
    table built once from the trainer's structures (a code a structure, its place in the trainer's fingerprints).

    Example: structures 0 (C3H8O, key A), 1 (C3H8O, key B), 2 (C3H8O, key A, a tautomer of 0) and 3 (C2H6O), all
    training structures: 0's rival is 1; 1's are 0 and 2; 2's is 1; 3 has none."""

    def __init__(
        self,
        formulas: Sequence[str | None],
        connectivity_keys: Sequence[str | None],
        training_structures: np.ndarray,
        device: torch.device,
    ):
        """`formulas` and `connectivity_keys`: one a structure, None where unknown (a structure without a formula has
        no rival; one without a key is a key of its own). `training_structures`: the codes of the structures that may
        be drawn as rivals: the trainer's training structures, never a tuning or left-out one."""
        if len(formulas) != len(connectivity_keys):
            raise ValueError("a formula and a connectivity key for each structure")
        self.formula_codes = _codes(formulas, unknown_apart=False)
        self.key_codes = _codes(connectivity_keys, unknown_apart=True)
        training = np.unique(np.asarray(training_structures, dtype=np.int64))
        training = training[self.formula_codes[training] != NO_FORMULA]
        # The training structures grouped by formula: group f is `members[starts[f] : starts[f] + counts[f]]`.
        self.members = training[np.argsort(self.formula_codes[training], kind="stable")]
        formula_count = max(1, int(self.formula_codes.max(initial=NO_FORMULA)) + 1)
        self.counts = np.bincount(self.formula_codes[self.members], minlength=formula_count).astype(np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.counts)[:-1]]).astype(np.int64)
        self.device = device
        self._formula_codes_t = torch.as_tensor(self.formula_codes, device=device)
        self._key_codes_t = torch.as_tensor(self.key_codes, device=device)
        self._members_t = torch.as_tensor(self.members, device=device)
        self._counts_t = torch.as_tensor(self.counts, device=device)
        self._starts_t = torch.as_tensor(self.starts, device=device)

    def rivals_of(self, structure: int) -> np.ndarray:
        """Every training isomer of `structure` (codes)."""
        formula = self.formula_codes[structure]
        if formula == NO_FORMULA:
            return np.zeros(0, dtype=np.int64)
        group = self.members[self.starts[formula] : self.starts[formula] + self.counts[formula]]
        return group[self.key_codes[group] != self.key_codes[structure]]

    def structures_with_rivals(self, structures: np.ndarray) -> int:
        """How many of `structures` (distinct codes) have a training isomer."""
        return sum(len(self.rivals_of(int(structure))) > 0 for structure in np.unique(structures))

    def keys_of(self, structures: torch.Tensor) -> torch.Tensor:
        """The connectivity key codes of `structures` (codes on the device)."""
        return self._key_codes_t[structures]

    def draw(
        self, structures: torch.Tensor, count: int, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Up to `count` training isomers of each of `structures` (codes on the device), and which of them are kept.

        A formula group of at most `count` training structures gives all of them; a larger one, `count` draws with
        replacement, each kept once. A drawn structure of the true structure's own key (itself or a tautomer) is not
        kept."""
        rows = len(structures)
        formulas = self._formula_codes_t[structures]
        known = formulas != NO_FORMULA
        sizes = torch.where(known, self._counts_t[formulas.clamp_min(0)], 0)
        starts = self._starts_t[formulas.clamp_min(0)]
        drawn = (torch.rand((rows, count), device=self.device, generator=generator) * sizes[:, None]).long()
        every = torch.arange(count, device=self.device).expand(rows, count)
        places = torch.where(sizes[:, None] <= count, every, drawn)
        kept = places < sizes[:, None]
        if len(self.members) == 0:
            return torch.zeros((rows, count), dtype=torch.long, device=self.device), torch.zeros_like(kept)
        rivals = self._members_t[(starts[:, None] + places).clamp(0, len(self.members) - 1)]
        kept &= self._key_codes_t[rivals] != self._key_codes_t[structures][:, None]
        ordered, order = places.sort(dim=1)
        repeated = torch.zeros_like(kept)
        repeated[:, 1:] = ordered[:, 1:] == ordered[:, :-1]
        kept &= ~torch.zeros_like(kept).scatter(1, order, repeated)
        return rivals, kept


def _codes(values: Sequence[str | None], unknown_apart: bool) -> np.ndarray:
    """A code for each distinct value. An unknown value (None or empty) is `NO_FORMULA`, or with `unknown_apart` a
    code of its own, shared with no other."""
    found = np.full(len(values), NO_FORMULA, dtype=np.int64)
    code_of: dict[str, int] = {}
    for position, value in enumerate(values):
        if value:
            found[position] = code_of.setdefault(value, len(code_of))
    if unknown_apart:
        unknown = np.flatnonzero(found == NO_FORMULA)
        found[unknown] = len(code_of) + np.arange(len(unknown))
    return found
