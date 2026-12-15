
from collections.abc import Mapping, Sequence

from src.candidates.base import BaseCandidateRule
from src.candidates.mass_evidence import mass_evidence
from src.chem.structure_admission import StructureAdmission
from src.common.datamodels import FrozenModel
from src.spectra.datamodels import Molecule


class RuleSurvival(FrozenModel):
    """How many of the validation molecules' true structures pass one rule."""

    rule: str
    passed: int
    molecules: int
    # The molecules whose true structure the rule rejects: each is a case to explain.
    rejected_molecule_ids: tuple[str, ...]

    @property
    def share(self) -> float:
        return self.passed / self.molecules


def true_structure_survival(
    molecules: Sequence[Molecule],
    solution: Mapping[str, str],
    candidate_rules: Sequence[BaseCandidateRule],
    structure_admission: StructureAdmission,
) -> list[RuleSurvival]:
    """Each rule's survival over `molecules`, whose true SMILES `solution` gives by molecule id. The admission rules
    come first, then the candidate rules."""
    rejected: dict[str, list[str]] = {name: [] for name in structure_admission.rule_names}
    rejected.update({rule.name: [] for rule in candidate_rules})
    for molecule in molecules:
        true_smiles = solution[molecule.molecule_id]
        broken = structure_admission.broken_rule(true_smiles)
        if broken is not None:
            rejected[broken].append(molecule.molecule_id)
        evidence = mass_evidence(molecule)
        for rule in candidate_rules:
            if rule.rejects(true_smiles, evidence):
                rejected[rule.name].append(molecule.molecule_id)
    return [
        RuleSurvival(
            rule=name,
            passed=len(molecules) - len(molecule_ids),
            molecules=len(molecules),
            rejected_molecule_ids=tuple(molecule_ids),
        )
        for name, molecule_ids in rejected.items()
    ]
