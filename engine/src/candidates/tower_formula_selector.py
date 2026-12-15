
from collections.abc import Sequence

from src.candidates.base import BaseFormulaSelectorFactory, BaseScoredFormulaSelector
from src.candidates.candidate_rule_set import CandidateRuleSet
from src.candidates.datamodels import MassEvidence, PoolContext, ScoredFormula, WrittenGeneratorConfig
from src.candidates.mass_match import mass_matched_positions
from src.candidates.structure_index import StructureIndex
from src.decoder.datamodels import FormulaHypothesis
from src.towers.base import BaseStructureScorer


class TowerFormulaSelector(BaseScoredFormulaSelector):
    """The formulas of the database structures that match the molecule's mass and pass the hard rules, the one whose
    best structure the structure scorer rates highest first. A tie goes to the formula with more structures, then to
    the formula's text, so the order is deterministic."""

    def __init__(
        self,
        structure_scorer: BaseStructureScorer,
        structure_index: StructureIndex,
        candidate_rule_set: CandidateRuleSet,
        config: WrittenGeneratorConfig,
    ):
        self.structure_scorer = structure_scorer
        self.structure_index = structure_index
        self.candidate_rule_set = candidate_rule_set
        self.config = config

    def scored_formulas(self, evidence: MassEvidence) -> list[ScoredFormula]:
        matched = mass_matched_positions(
            self.structure_index, evidence, self.config.search_tolerance_ppm, self.config.mass_tolerance_ppm
        )
        # The structures the pool's database candidates are: of the molecule's mass, and kept by the hard rules.
        structures = [
            smiles
            for smiles in (self.structure_index.smiles[position] for position, _ in matched)
            if self.candidate_rule_set.broken_rule(smiles, evidence) is None
        ]
        if not structures:
            return []
        return scored_formulas(structures, self.structure_scorer.scores(evidence.spectra, structures))


class TowerFormulaSelectorFactory(BaseFormulaSelectorFactory):
    """Makes the towers' formula selector over each run's structure database."""

    def __init__(
        self,
        structure_scorer: BaseStructureScorer,
        candidate_rule_set: CandidateRuleSet,
        config: WrittenGeneratorConfig,
    ):
        self.structure_scorer = structure_scorer
        self.candidate_rule_set = candidate_rule_set
        self.config = config

    def selector(self, context: PoolContext) -> TowerFormulaSelector:
        return TowerFormulaSelector(
            self.structure_scorer, context.structure_index, self.candidate_rule_set, self.config
        )


def scored_formulas(structures: Sequence[str], scores: Sequence[float]) -> list[ScoredFormula]:
    """The formulas of `structures`, the one whose best structure scores highest first; a tie goes to the formula
    with more structures, then to the formula's text. A structure RDKit can't read is left out."""
    best: dict[FormulaHypothesis, float] = {}
    count: dict[FormulaHypothesis, int] = {}
    for smiles, score in zip(structures, scores, strict=True):
        formula = FormulaHypothesis.of_structure(smiles)
        if formula is None:
            continue
        best[formula] = max(best.get(formula, float("-inf")), float(score))
        count[formula] = count.get(formula, 0) + 1
    ordered = sorted(best, key=lambda formula: (-best[formula], -count[formula], _text(formula)))
    return [ScoredFormula(formula=formula, tower_score=best[formula], structures=count[formula]) for formula in ordered]


def _text(formula: FormulaHypothesis) -> str:
    """The formula as text, for a tie: `C2H6O`, `C4H12N+1`."""
    charge = f"{formula.charge:+d}" if formula.charge else ""
    return "".join(f"{symbol}{number}" for symbol, number in formula.elements) + f"H{formula.hydrogens}{charge}"
