
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from src.chem.structure_edit import StructureEdit, StructureEditor, without_stereochemistry
from src.round_trip_encoder.datamodels import HeldSet
from src.round_trip_encoder.repository.held_rows_repository import AS_PRODUCT, BY_CONNECTIVITY_KEY, BY_STRUCTURE_KEY

# The columns of a held set's table of structures (`HeldSet.structures`).
HELD_SET_COLUMNS = ("inchikey14", "smiles", "connectivity_key", "formula", "kind")


def one_move_product_keys(smiles: str, editor: StructureEditor, edits: Iterable[StructureEdit]) -> set[str]:
    """The `inchikey14` of every structure one of `edits` makes of `smiles` (its stereochemistry removed first, as the
    derivative source edits a parent); none for a structure RDKit can't read or an edit that fails."""
    found: set[str] = set()
    flat = without_stereochemistry(smiles)
    for edit in edits:
        try:
            found.update(editor.products(flat, edit))
        except Exception:  # one structure never stops the held set; an edit that fails there makes nothing
            continue
    return found


class HeldLookup:
    """The held set as sets to look rows up in."""

    def __init__(self, held_set: HeldSet):
        self.structure_keys = held_set.structure_keys()
        self.connectivity_keys = held_set.connectivity_keys()
        self.formulas = held_set.formulas()
        self.product_keys = {str(key) for key in held_set.product_keys}

    def kinds(
        self, structure_keys: Sequence[str], formulas: Sequence[str], smiles: Sequence[str], connectivity_keyer
    ) -> tuple[np.ndarray, int]:
        """Each row's kind (a sum of the module's three, 0: not held) and how many rows were keyed. `connectivity_keyer`
        gives a SMILES's connectivity key (`ConnectivityKeyer.key`); it is asked only for rows of a held formula."""
        kinds = np.zeros(len(structure_keys), dtype=np.uint8)
        keyed = 0
        for row, (key, formula, text) in enumerate(zip(structure_keys, formulas, smiles, strict=True)):
            kind = 0
            if key in self.structure_keys:
                kind |= BY_STRUCTURE_KEY
            if key in self.product_keys:
                kind |= AS_PRODUCT
            if formula in self.formulas:
                keyed += 1
                if connectivity_keyer.key(text) in self.connectivity_keys:
                    kind |= BY_CONNECTIVITY_KEY
            kinds[row] = kind
        return kinds, keyed

    def held(self, structure_keys: Sequence[str], connectivity_keys: Sequence[str | None]) -> np.ndarray:
        """Which structures, whose connectivity keys are known (None: not keyed, which only a structure outside the
        held formulas may be), are held."""
        return np.array(
            [
                key in self.structure_keys
                or key in self.product_keys
                or (bool(conn) and conn in self.connectivity_keys)
                for key, conn in zip(structure_keys, connectivity_keys, strict=True)
            ],
            dtype=bool,
        )


def no_held_set() -> HeldSet:
    return HeldSet(
        structures=pd.DataFrame({column: pd.Series(dtype=object) for column in HELD_SET_COLUMNS}),
        product_keys=np.zeros(0, dtype=object),
    )


def refuse_held(structure_keys: Sequence[str], connectivity_keys: Sequence[str | None], lookup: HeldLookup) -> None:
    """The guard of `round-trip-encoder rows` (section 4.2): raise ValueError when a structure of a training sample is
    held, naming how many and the first."""
    held = lookup.held(structure_keys, connectivity_keys)
    if held.any():
        first = int(np.flatnonzero(held)[0])
        raise ValueError(
            f"{int(held.sum())} structures of the sample are held (the first {structure_keys[first]}): a held "
            "structure is never a true structure, a wrong one or a structure-only example"
        )
