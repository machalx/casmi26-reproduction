
import itertools
import math
from collections.abc import Mapping, Sequence

import numpy as np

from src.common.datamodels import FrozenModel

# The probability of a candidate's formula that the ranker did not list (outside its window, a charged form): a
# formula its trees never weighed is taken as unlikely, not impossible.
MISSING_PROBABILITY = 1e-4
# The calibration table's bins of the first formula's probability.
CALIBRATION_EDGES = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)


def formula_first[Item](
    ordered: Sequence[Item],
    formulas: Sequence[str | None],
    kept: frozenset[str],
    drop_others: bool = False,
) -> list[Item]:
    """`ordered` with the items whose formula is in `kept` first, each part in its own order; with `drop_others`, the
    first part alone. `formulas[i]` is the formula of `ordered[i]` (None: unreadable, never kept).

    Example: A, B, C of C15H10O7, C16H12O6, C15H10O7 with {C15H10O7} kept give A, C, B; dropping the others, A, C."""
    if len(ordered) != len(formulas):
        raise ValueError(f"{len(ordered)} items for {len(formulas)} formulas")
    first = [item for item, formula in zip(ordered, formulas, strict=True) if formula is not None and formula in kept]
    if drop_others:
        return first
    rest = [item for item, formula in zip(ordered, formulas, strict=True) if formula is None or formula not in kept]
    return first + rest


def credible_formulas(ranked: Sequence[tuple[str, float]], mass: float) -> frozenset[str]:
    """The ranker's fewest first formulas whose probabilities sum to at least `mass`: one formula when the ranker is
    sure, several when it is not. A probability that is not a number ends the set (nothing was ranked).

    Example: (A 0.93, B 0.05, C 0.02) at 0.9 gives {A}; at 0.97, {A, B}; at 0.99, {A, B, C}."""
    kept: set[str] = set()
    total = 0.0
    for formula, probability in ranked:
        if not math.isfinite(probability):
            break
        kept.add(formula)
        total += probability
        if total >= mass - 1e-12:
            break
    return frozenset(kept)


def soft_scores(
    scores: Sequence[float],
    formulas: Sequence[str | None],
    probability_of: Mapping[str, float],
    scale: float,
    weight: float,
) -> list[float]:
    """Each selector score plus `weight` times the log of its formula's probability, over the selector's `scale`
    (which turns its units into a log-probability). A guard-led score (over 1,000) keeps its lead over the rest.

    Example: scores 0.5 and 0.4 at a scale of 10, formulas of probability 0.2 and 0.8, weight 1: 0.5 + ln 0.2 / 10
    = 0.339 and 0.4 + ln 0.8 / 10 = 0.378, so the second leads."""
    found = []
    for score, formula in zip(scores, formulas, strict=True):
        probability = probability_of.get(formula, MISSING_PROBABILITY) if formula is not None else MISSING_PROBABILITY
        found.append(float(score) + weight * math.log(max(probability, MISSING_PROBABILITY)) / scale)
    return found


class CalibrationBin(FrozenModel):
    """The molecules whose first formula's probability lies in [low, high), and how often it is the true one."""

    low: float
    high: float
    molecules: int
    mean_probability: float
    right: float


class Calibration(FrozenModel):
    """A ranker's first formula against its probability: the bins, the expected calibration error (the bins'
    |probability - right| weighed by their molecules) and the Brier score."""

    molecules: int
    bins: tuple[CalibrationBin, ...]
    expected_error: float
    brier: float


def calibration(
    probabilities: Sequence[float], right: Sequence[bool], edges: Sequence[float] = CALIBRATION_EDGES
) -> Calibration:
    """The calibration of first formulas with `probabilities`, `right[i]` whether the i-th is the true formula; a
    probability that is not a number is left out. The last bin holds its upper edge.

    Example: probabilities 0.95, 0.95, 0.6, 0.6, right, right, right, wrong: the bin [0.95, 0.99) is right 1.0 at
    0.95, [0.5, 0.7) 0.5 at 0.6; the expected error (2 x 0.05 + 2 x 0.1) / 4 = 0.075."""
    values = np.asarray(probabilities, dtype=float)
    hits = np.asarray(right, dtype=bool)
    readable = np.isfinite(values)
    values, hits = values[readable], hits[readable]
    bins = []
    expected = 0.0
    for position, (low, high) in enumerate(itertools.pairwise(edges)):
        last = position == len(edges) - 2
        inside = (values >= low) & ((values <= high) if last else (values < high))
        if not inside.any():
            continue
        mean_probability, share_right = float(values[inside].mean()), float(hits[inside].mean())
        bins.append(
            CalibrationBin(
                low=low, high=high, molecules=int(inside.sum()), mean_probability=mean_probability, right=share_right
            )
        )
        expected += inside.sum() / len(values) * abs(mean_probability - share_right)
    brier = float(np.mean((values - hits) ** 2)) if len(values) else math.nan
    return Calibration(
        molecules=len(values),
        bins=tuple(bins),
        expected_error=float(expected) if len(values) else math.nan,
        brier=brier,
    )
