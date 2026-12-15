
import re
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.scorer_identity import skeleton

STRUCTURE_KEY = "inchikey14"
SMILES = "normalized_smiles"
FORMULA = "formula"
# A formula's hydrogens (H, not Hg, He, Hf, Ho, Hs) and its trailing charge.
_HYDROGENS = re.compile(r"H(?![a-z])\d*")
_CHARGE = re.compile(r"[+-]\d*$")

Mapper = Callable[[Callable, Iterable], list]
_connectivity_keyer: ConnectivityKeyer | None = None


def heavy_atom_formula(formula: str) -> str:
    """`formula` (Hill order, as `CalcMolFormula` writes it) without its hydrogens and its charge.

    Example: `C15H11O7+` and `C15H10O7` both give `C15O7`; `C2H6Hg` gives `C2Hg`."""
    return _HYDROGENS.sub("", _CHARGE.sub("", formula))


def connectivity_key(smiles: str) -> str | None:
    """The metric's connectivity key of `smiles` (`ConnectivityKeyer`), None when it has none. A function of the
    module, so that a pool of processes can map it: each process makes its own keyer once."""
    global _connectivity_keyer
    if _connectivity_keyer is None:
        _connectivity_keyer = ConnectivityKeyer(cache_size=0)
    try:
        return _connectivity_keyer.key(smiles)
    except Exception:  # a structure without a key is matched by its structure key alone
        return None


def _formula(smiles: str) -> str:
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(molecule) if molecule is not None else ""


class HeldOutRows:
    """Finds the rows of a table (structure key, SMILES, formula) that are held-out structures or their tautomers."""

    def __init__(self, held_out: pd.DataFrame, mapper: Mapper | None = None):
        """`held_out`: the structures (key and SMILES) no development network may read. `mapper` maps a function of
        this module over a list, as `Pool.map` does (the built-in `map` when None)."""
        self.mapper = mapper or (lambda function, items: list(map(function, items)))
        smiles = held_out[SMILES].astype(str).tolist()
        self.keys = set(held_out[STRUCTURE_KEY].astype(str))
        self.connectivity_keys = {key for key in self.mapper(connectivity_key, smiles) if key}
        self.heavy_atoms = {heavy_atom_formula(formula) for formula in self.mapper(_formula, smiles) if formula}
        self.skeletons = set(self.mapper(skeleton, smiles)) - {""}

    def rows(self, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """For each row of `table`: whether its structure key is a held-out structure's, and whether (its key not
        one) its connectivity key is one's."""
        by_key = table[STRUCTURE_KEY].astype(str).isin(self.keys).to_numpy()
        formulas = table[FORMULA].astype(str).map(heavy_atom_formula)
        candidates = np.flatnonzero(formulas.isin(self.heavy_atoms).to_numpy() & ~by_key)
        by_connectivity = np.zeros(len(table), dtype=bool)
        if not len(candidates):
            return by_key, by_connectivity
        smiles = table[SMILES].astype(str).to_numpy()
        skeletons = np.asarray(self.mapper(skeleton, smiles[candidates].tolist()), dtype=object)
        keyed = candidates[pd.Series(skeletons).isin(self.skeletons).to_numpy()]
        if len(keyed):
            keys = self.mapper(connectivity_key, smiles[keyed].tolist())
            by_connectivity[keyed] = [key in self.connectivity_keys for key in keys]
        return by_key, by_connectivity
