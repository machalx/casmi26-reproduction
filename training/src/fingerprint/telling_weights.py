
from collections.abc import Sequence

import numpy as np
import torch

from src.fingerprint.repository.formula_bit_share_repository import FormulaBitShares

# A structure whose formula the table does not hold has no share row.
NO_SHARE_ROW = -1


def telling_weights(true_bits: torch.Tensor, shares: torch.Tensor, known: torch.Tensor, alpha: float) -> torch.Tensor:
    """Each element's weight, `1 + alpha * |true_bits - shares|`, and 1 on every bit of a row not `known`.
    `true_bits` and `shares` (examples, bits); `known` (examples,) bool."""
    weights = 1.0 + alpha * (true_bits.float() - shares.float()).abs()
    return torch.where(known[:, None], weights, torch.ones_like(weights))


def weighted_mean(elements: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The mean of `elements` weighted by `weights`: sum(weights * elements) / sum(weights), which is the mean of
    `weights / mean(weights) * elements`. Equal weights give the plain mean."""
    return (weights * elements).sum() / weights.sum()


class FormulaShareRows:
    """Each of a trainer's structures' formula bit shares on the device: a dense float16 matrix of the shares of the
    formulas the structures have and the table holds (one row a formula), and for each structure code its row
    (`NO_SHARE_ROW` for none).

    Example: structures 0 and 2 of C3H8O and 1 of C9H9N, the table holding only C3H8O: one row; codes 0 and 2 map to
    row 0 and code 1 to none."""

    def __init__(
        self,
        formula_bit_shares: FormulaBitShares,
        structure_formulas: Sequence[str | None],
        fingerprint_size: int,
        device: torch.device,
    ):
        """`structure_formulas`: one a structure code, None where unknown. `fingerprint_size`: the trainer's bits a
        structure; a table that lists a bit at or past it is refused."""
        if len(formula_bit_shares.bits) and int(np.max(formula_bit_shares.bits)) >= fingerprint_size:
            raise ValueError(f"the formula bit shares list bits past the network's {fingerprint_size}")
        row_of: dict[str, int] = {}
        found_rows: list[np.ndarray] = []
        codes = np.full(len(structure_formulas), NO_SHARE_ROW, dtype=np.int64)
        for code, formula in enumerate(structure_formulas):
            if not formula:
                continue
            if formula not in row_of:
                shares = formula_bit_shares.shares(formula, fingerprint_size)
                if shares is None:
                    continue
                row_of[formula] = len(found_rows)
                found_rows.append(shares.astype(np.float16))
            codes[code] = row_of[formula]
        matrix = np.stack(found_rows) if found_rows else np.zeros((1, fingerprint_size), dtype=np.float16)
        self.formulas = len(found_rows)
        self.structures_with_shares = int((codes != NO_SHARE_ROW).sum())
        self.matrix_bytes = matrix.nbytes
        self._shares_t = torch.as_tensor(matrix, device=device)
        self._rows_t = torch.as_tensor(codes, device=device)

    def __len__(self) -> int:
        """The structure codes it covers."""
        return len(self._rows_t)

    def shares_of(self, structures: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The shares (rows, bits) as float32 of `structures` (codes on the device), and which have them; the shares
        of a structure without are 0."""
        rows = self._rows_t[structures]
        known = rows != NO_SHARE_ROW
        shares = self._shares_t[rows.clamp_min(0)].float() * known[:, None]
        return shares, known

    def weights(self, structures: torch.Tensor, true_bits: torch.Tensor, alpha: float) -> torch.Tensor:
        """`telling_weights` of `structures` (codes on the device) with their true bits."""
        shares, known = self.shares_of(structures)
        return telling_weights(true_bits, shares, known, alpha)
