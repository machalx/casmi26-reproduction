
from collections import Counter
from collections.abc import Mapping

import numpy as np

from src.chem.formula import FORMULA_ELEMENTS, PATTERN_ELEMENTS, heteroatom_pattern

_PATTERN_COLUMNS = [FORMULA_ELEMENTS.index(symbol) for symbol in PATTERN_ELEMENTS]
# A pattern as one number, each count a digit of this base (no corpus structure has 128 atoms of one heteroatom).
_BASE = 128
_PLACES = _BASE ** np.arange(len(PATTERN_ELEMENTS), dtype=np.int64)


def _pattern_numbers(formulas: np.ndarray) -> np.ndarray:
    rows = np.asarray(formulas, dtype=np.int64).reshape(-1, len(FORMULA_ELEMENTS))
    return np.minimum(rows[:, _PATTERN_COLUMNS], _BASE - 1) @ _PLACES


class HeteroatomPatternCounts:
    """The structures of each heteroatom pattern, read from a corpus' formula counts; with `own_formula`, one structure
    of that formula's pattern taken off (the training molecule's own, as `LeaveOneOutFormulaPrior` does)."""

    def __init__(self, pattern_counts: Mapping[tuple[int, ...], int], own_formula: np.ndarray | None = None):
        self.pattern_counts = dict(pattern_counts)
        vectors = np.zeros((len(self.pattern_counts), len(FORMULA_ELEMENTS)), dtype=np.int64)
        if self.pattern_counts:
            vectors[:, _PATTERN_COLUMNS] = np.array(list(self.pattern_counts), dtype=np.int64)
        numbers = _pattern_numbers(vectors)
        order = np.argsort(numbers)
        self._numbers = numbers[order]
        self._counts = np.array(list(self.pattern_counts.values()), dtype=np.int64)[order]
        self.own_formula = own_formula
        self._own_number = None if own_formula is None else int(_pattern_numbers(own_formula)[0])

    @classmethod
    def of_formula_counts(cls, formula_counts: Mapping[tuple[int, ...], int]) -> "HeteroatomPatternCounts":
        """From a corpus' structures by formula vector (`CorpusFormulaPrior.counts`)."""
        patterns: Counter[tuple[int, ...]] = Counter()
        for vector, count in formula_counts.items():
            patterns[heteroatom_pattern(np.asarray(vector))] += int(count)
        return cls(patterns)

    def without(self, own_formula: np.ndarray | None) -> "HeteroatomPatternCounts":
        """The same counts with one structure of `own_formula`'s pattern taken off."""
        return HeteroatomPatternCounts(self.pattern_counts, own_formula)

    def counts(self, formulas: np.ndarray) -> np.ndarray:
        """The structures of each formula's pattern (formula vectors, one a row)."""
        numbers = _pattern_numbers(formulas)
        found = np.zeros(len(numbers), dtype=np.int64)
        if len(self._numbers):
            places = np.minimum(np.searchsorted(self._numbers, numbers), len(self._numbers) - 1)
            hit = self._numbers[places] == numbers
            found[hit] = self._counts[places[hit]]
        if self._own_number is not None:
            found -= (numbers == self._own_number).astype(np.int64)
        return np.maximum(found, 0)
