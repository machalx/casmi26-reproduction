
from collections import Counter

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from src.candidates.base import BaseFormulaPrior
from src.candidates.datamodels import AbsentStructures
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.chem.formula import formula_masses, formula_text
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

# The structures read lie within this of the lightest and the heaviest formula, in Da: wider than any difference
# between PubChem's masses and RDKit's.
MASS_MARGIN = 1e-4


class PubchemFormulaPrior(BaseFormulaPrior):

    def __init__(self, pubchem_structure_repository: PubchemStructureRepository, absent_structures: AbsentStructures):
        self.pubchem_structure_repository = pubchem_structure_repository
        self.absent_structures = absent_structures

    def structure_counts(self, formulas: np.ndarray) -> np.ndarray:
        if not len(formulas):
            return np.zeros(0, dtype=np.int64)
        masses = formula_masses(formulas)
        structures = self.pubchem_structure_repository.structures_between(
            float(masses.min()) - MASS_MARGIN, float(masses.max()) + MASS_MARGIN
        )
        present = ~structures[STRUCTURE_KEY].isin(self.absent_structures.structure_keys).to_numpy()
        counted = Counter(_formula_of(smiles) for smiles in structures[SMILES].to_numpy()[present])
        return np.array([counted.get(formula_text(formula), 0) for formula in formulas], dtype=np.int64)


def _formula_of(smiles: str) -> str | None:
    """The structure's formula in Hill's order, as `formula_text` writes it; None when RDKit can't read it."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    return rdMolDescriptors.CalcMolFormula(molecule) if molecule is not None else None
