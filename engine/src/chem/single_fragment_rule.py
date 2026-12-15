from rdkit import Chem

from src.chem.base import BaseStructureRule


class SingleFragmentRule(BaseStructureRule):
    """A structure is one connected fragment: no salt, no mixture."""

    name = "one fragment"

    def rejects(self, molecule: Chem.Mol) -> bool:
        return len(Chem.GetMolFrags(molecule)) > 1
