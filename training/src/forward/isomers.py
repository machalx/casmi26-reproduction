
import multiprocessing
from collections.abc import Sequence

import numpy as np

from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.formula import smiles_formula
from src.chem.structure_edit import STRUCTURE_EDITS, StructureEditor

# An edit and the edit that undoes it elsewhere: the formula is kept.
EDIT_PAIRS = (
    ("remove a hydroxyl", "add a hydroxyl"),
    ("remove a methyl", "add a methyl to an oxygen or a nitrogen"),
    ("remove a methyl", "add a methyl to a ring carbon"),
    ("remove a hexose", "add a hexose"),
    ("remove a deoxyhexose", "add a deoxyhexose"),
    ("remove a pentose", "add a pentose"),
    ("reduce a carbonyl to an alcohol", "oxidize an alcohol to a carbonyl"),
)
# Intermediate structures of the first edit carried to the second.
INTERMEDIATES = 3


def formulas(smiles: Sequence[str], workers: int) -> list[str | None]:
    """The formula of each SMILES, on `workers` processes."""
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        return pool.map(smiles_formula, smiles, chunksize=512)


class EditSiblings:
    """The structures one edit and its undoing elsewhere make of a structure."""

    def __init__(self, editor: StructureEditor, connectivity_keyer: ConnectivityKeyer, count: int, seed: int):
        self.editor = editor
        self.connectivity_keyer = connectivity_keyer
        self.count = count
        self.seed = seed
        self.edits = {edit.name: edit for edit in STRUCTURE_EDITS}

    def siblings(self, smiles: str) -> list[tuple[str, str]]:
        """Up to `count` (key, SMILES) of other structures of `smiles`'s formula, drawn."""
        rng = np.random.default_rng([self.seed, len(smiles), sum(map(ord, smiles[:64]))])
        formula = smiles_formula(smiles)
        found: dict[str, str] = {}
        for first, second in EDIT_PAIRS:
            middles = list(self.editor.products(smiles, self.edits[first]).values())
            for middle in middles[:INTERMEDIATES]:
                found.update(self.editor.products(middle, self.edits[second]))
        own = self.connectivity_keyer.key(smiles)
        candidates = [
            (key, sibling) for key, sibling in found.items() if key != own and smiles_formula(sibling) == formula
        ]
        if len(candidates) > self.count:
            candidates = [candidates[i] for i in sorted(rng.choice(len(candidates), size=self.count, replace=False))]
        return candidates


_SIBLINGS: dict = {}


def _siblings_of(smiles: str) -> list[tuple[str, str]]:
    try:
        return _SIBLINGS["maker"].siblings(smiles)
    except Exception:
        return []


def edit_siblings(smiles: Sequence[str], maker: EditSiblings, workers: int) -> list[list[tuple[str, str]]]:
    """Each structure's edit siblings, on `workers` processes."""
    _SIBLINGS["maker"] = maker
    try:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            return pool.map(_siblings_of, smiles, chunksize=64)
    finally:
        _SIBLINGS.clear()
