
import numpy as np
import pandas as pd

from src.candidates.base import BaseFormulaPrior
from src.chem.formula import FORMULA_ELEMENTS
from src.decoder.structure_tokens import BUDGET_ELEMENTS

# The table's columns: the formula's atoms in `FORMULA_ELEMENTS`' order, then how many structures have it.
STRUCTURE_COUNT = "structures"
FORMULA_COUNT_COLUMNS = (*FORMULA_ELEMENTS, STRUCTURE_COUNT)


def formula_count_table(heavy_atoms: np.ndarray, hydrogens: np.ndarray) -> pd.DataFrame:
    """The formulas of a corpus' structures with how many have each. `heavy_atoms` has a row a structure, its atoms
    in `BUDGET_ELEMENTS`' order and any other element in a last column, as the corpus stores them; `hydrogens` a
    structure's hydrogens. A structure with another element is left out: no listed formula has one.

    Example: three structures C2H6O, C2H6O and C3H8 give C2H6O with 2 and C3H8 with 1."""
    heavy_atoms = np.asarray(heavy_atoms, dtype=np.int64).reshape(-1, len(BUDGET_ELEMENTS) + 1)
    hydrogens = np.asarray(hydrogens, dtype=np.int64)
    plain = heavy_atoms[:, -1] == 0
    vectors = np.zeros((int(plain.sum()), len(FORMULA_ELEMENTS)), dtype=np.int64)
    for column, symbol in enumerate(BUDGET_ELEMENTS):
        vectors[:, FORMULA_ELEMENTS.index(symbol)] = heavy_atoms[plain, column]
    vectors[:, FORMULA_ELEMENTS.index("H")] = hydrogens[plain]
    if not len(vectors):
        return pd.DataFrame(columns=list(FORMULA_COUNT_COLUMNS), dtype=np.int64)
    formulas, counts = np.unique(vectors, axis=0, return_counts=True)
    table = pd.DataFrame(formulas, columns=list(FORMULA_ELEMENTS))
    table[STRUCTURE_COUNT] = counts.astype(np.int64)
    return table


class CorpusFormulaPrior(BaseFormulaPrior):
    """How many structures of a corpus have a formula: the table `formula_count_table` makes, by formula."""

    def __init__(self, formula_counts: pd.DataFrame):
        self.counts = {
            tuple(int(count) for count in row[:-1]): int(row[-1])
            for row in formula_counts[list(FORMULA_COUNT_COLUMNS)].to_numpy(dtype=np.int64)
        }

    def structure_counts(self, formulas: np.ndarray) -> np.ndarray:
        rows = np.asarray(formulas, dtype=np.int64).reshape(-1, len(FORMULA_ELEMENTS))
        return np.array([self.counts.get(tuple(int(count) for count in row), 0) for row in rows], dtype=np.int64)
