
import numpy as np

from src.common.datamodels import FrozenModel
from src.fingerprint.repository.formula_bit_share_repository import FormulaBitShares

# Half a row on each side: a bit no row of a formula has reads 0.5 / (rows + 1).
SMOOTHING = 0.5


class OwnRows(FrozenModel):
    """A training molecule's own structure in the table: its formula, its rows there and its set bits."""

    formula: str
    rows: int
    bits: tuple[int, ...]


def bit_log_likelihoods(
    reading: np.ndarray, shares: FormulaBitShares, formulas: list[str], own: OwnRows | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Each formula's fit to `reading` (the mean log-likelihood over the bits) and its rows in the table, the own
    structure's rows taken out of its formula; NaN and 0 for a formula the table does not hold (or holds only as the
    own structure)."""
    q = np.clip(np.asarray(reading, dtype=np.float64), 0.0, 1.0)
    size = len(q)
    total = float(q.sum())
    fits = np.full(len(formulas), np.nan)
    rows_of = np.zeros(len(formulas), dtype=np.int64)
    for place, formula in enumerate(formulas):
        position = shares.position.get(formula)
        if position is None:
            continue
        start, end = int(shares.offsets[position]), int(shares.offsets[position + 1])
        bits = np.asarray(shares.bits[start:end], dtype=np.int64)
        counts = np.asarray(shares.counts[start:end], dtype=np.float64)
        rows = int(shares.rows[position])
        if own is not None and own.formula == formula and own.rows > 0:
            rows -= own.rows
            counts = np.maximum(counts - own.rows * np.isin(bits, own.bits), 0.0)
        if rows <= 0:
            continue
        rows_of[place] = rows
        base = SMOOTHING / (rows + 2 * SMOOTHING)
        shares_of_bits = (counts + SMOOTHING) / (rows + 2 * SMOOTHING)
        listed = q[bits]
        everywhere = total * np.log(base) + (size - total) * np.log1p(-base)
        listed_change = listed * (np.log(shares_of_bits) - np.log(base))
        listed_change += (1 - listed) * (np.log1p(-shares_of_bits) - np.log1p(-base))
        fits[place] = (everywhere + float(listed_change.sum())) / size
    return fits, rows_of
