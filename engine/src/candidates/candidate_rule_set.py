
from collections import Counter
from collections.abc import Sequence

from src.candidates.base import BaseCandidateRule
from src.candidates.datamodels import Candidate, MassEvidence, PooledCandidate


class CandidateRuleSet:
    """Applies candidate rules in order: a candidate is rejected by the first rule it breaks."""

    def __init__(self, rules: Sequence[BaseCandidateRule]):
        self.rules = tuple(rules)

    @property
    def rule_names(self) -> list[str]:
        return [rule.name for rule in self.rules]

    def broken_rule(self, smiles: str, evidence: MassEvidence) -> str | None:
        """The name of the first rule the structure breaks for this molecule, or None."""
        return next((rule.name for rule in self.rules if rule.rejects(smiles, evidence)), None)

    def kept[StructureT: (Candidate, PooledCandidate)](
        self, candidates: Sequence[StructureT], evidence: MassEvidence
    ) -> tuple[list[StructureT], Counter[str]]:
        """`candidates` without those a rule rejects, in the same order, and how many each rule rejected."""
        kept, rejected = [], Counter()
        for candidate in candidates:
            broken = self.broken_rule(candidate.smiles, evidence)
            if broken is None:
                kept.append(candidate)
            else:
                rejected[broken] += 1
        return kept, rejected
