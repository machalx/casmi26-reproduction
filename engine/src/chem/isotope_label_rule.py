from rdkit import Chem

from src.chem.base import BaseStructureRule


class NoIsotopeLabelRule(BaseStructureRule):

    name = "no isotope label"

    def rejects(self, molecule: Chem.Mol) -> bool:
        return any(atom.GetIsotope() != 0 for atom in molecule.GetAtoms())
