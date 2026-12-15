
import numpy as np

from src.chem.formula import smiles_formula
from src.chem.structure_edit import StructureEdit
from src.round_trip_encoder.formula_counts import shifted_formula
from src.round_trip_encoder.fragment_leg import FRAGMENT_MASS_UNIT, one_bond_fragments


def virtual_product_inputs(smiles: str, edit: StructureEdit) -> tuple[str | None, tuple[np.ndarray, float]]:
    """The parent `smiles` read as its product under `edit`: the product's formula (None when the parent lacks an atom
    the move takes away, or RDKit cannot read it), and the leg's fragment set: its one-bond fragment masses and the
    same plus the move's mass change (each once, increasing, positive), with the product's mass."""
    formula = smiles_formula(smiles)
    product_formula = shifted_formula(formula, edit.atom_change) if formula else None
    masses, whole = one_bond_fragments(smiles)
    change = edit.mass_change
    shifted = np.rint((masses + change) / FRAGMENT_MASS_UNIT) * FRAGMENT_MASS_UNIT
    both = np.unique(np.concatenate([masses, shifted[shifted > 0]]))
    return product_formula, (both, whole + change if np.isfinite(whole) else whole)
