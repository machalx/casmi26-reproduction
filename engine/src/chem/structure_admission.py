
from collections.abc import Sequence

from rdkit import Chem, rdBase

from src.chem.base import BaseStructureRule
from src.chem.isotope_label_rule import NoIsotopeLabelRule
from src.chem.single_fragment_rule import SingleFragmentRule

UNREADABLE = "RDKit reads it"


class StructureAdmission:
    """Applies the structure rules to a SMILES, and names the first one it breaks."""

    def __init__(self, rules: Sequence[BaseStructureRule]):
        self.rules = tuple(rules)

    @property
    def rule_names(self) -> list[str]:
        return [UNREADABLE, *(rule.name for rule in self.rules)]

    def broken_rule(self, smiles: str) -> str | None:
        """The name of the first rule `smiles` breaks, or None when the structure is admitted."""
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        return self.molecule_broken_rule(molecule)

    def molecule_broken_rule(self, molecule: Chem.Mol | None) -> str | None:
        """Admission result when the SMILES was already parsed."""
        if molecule is None or molecule.GetNumAtoms() == 0:
            return UNREADABLE
        return next((rule.name for rule in self.rules if rule.rejects(molecule)), None)


def default_structure_admission() -> StructureAdmission:
    return StructureAdmission([SingleFragmentRule(), NoIsotopeLabelRule()])
