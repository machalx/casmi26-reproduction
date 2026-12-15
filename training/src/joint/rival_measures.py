
from collections import defaultdict
from collections.abc import Sequence

import numpy as np


def separating_bit_rate(prediction: np.ndarray, true_bits: np.ndarray, rival_bits: np.ndarray) -> float | None:
    """The mean over `rival_bits`' rows (booleans) of the separating-bit rate of `prediction`; None when no rival
    differs from the true structure both ways."""
    rates = []
    for bits in rival_bits:
        only_true, only_rival = prediction[true_bits & ~bits], prediction[bits & ~true_bits]
        if not len(only_true) or not len(only_rival):
            continue
        a, b = only_true[:, None], only_rival[None, :]
        rates.append(float(((a > b) + 0.5 * (a == b)).mean()))
    return float(np.mean(rates)) if rates else None


def window_place(true_score: float, other_scores: np.ndarray) -> float:
    """The true structure's place among the window's other structures, a tie a half."""
    return 1.0 + float((other_scores > true_score).sum()) + 0.5 * float((other_scores == true_score).sum())


def swap_pairs(keys: Sequence[str], formulas: Sequence[str | None], adducts: Sequence[frozenset[str]]) -> list:
    """The pairs (i, j), i < j, of structures of one formula and different connectivity keys that share an adduct."""
    by_formula: dict[str, list[int]] = defaultdict(list)
    for position, formula in enumerate(formulas):
        if formula is not None:
            by_formula[formula].append(position)
    pairs = []
    for members in by_formula.values():
        for place, i in enumerate(members):
            for j in members[place + 1 :]:
                if keys[i] != keys[j] and adducts[i] & adducts[j]:
                    pairs.append((i, j))
    return pairs


def swap_holds(a_by_a: float, b_by_a: float, b_by_b: float, a_by_b: float) -> bool:
    """Whether a pair counts: A's spectrum puts A above B and B's spectrum puts B above A."""
    return a_by_a > b_by_a and b_by_b > a_by_b
