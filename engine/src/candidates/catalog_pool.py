"""Merge pre-mass catalog routes with the existing scored proposals and padding."""

from collections import Counter
from collections.abc import Sequence

from src.candidates.analog_generator import AnalogCandidateGenerator
from src.candidates.candidate_rule_set import CandidateRuleSet
from src.candidates.catalog_fingerprint_search import CatalogFingerprintSearch, CatalogProposal
from src.candidates.datamodels import Candidate, MassEvidence, PooledCandidate, PoolGroupName
from src.candidates.precursor_mass_rule import PrecursorMassRule
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.datamodels import FrozenModel
from src.towers.base import BaseStructureScorer

CATALOG_GROUP = PoolGroupName.CATALOG_FINGERPRINT


class CatalogMerge(FrozenModel):
    pool: list[PooledCandidate]
    padding: list[Candidate]
    proposals: list[dict]
    additions: int
    promoted: int
    rejected: Counter[str]


class CatalogPool:
    """Add admitted scorer identities and record how the route relates to earlier proposals."""

    def __init__(
        self,
        search: CatalogFingerprintSearch,
        keyer: ConnectivityKeyer,
        candidate_rules: CandidateRuleSet,
        analogs: AnalogCandidateGenerator,
        towers: BaseStructureScorer,
        random_seed: int | None,
    ):
        self.search = search
        self.keyer = keyer
        self.rules = CandidateRuleSet(
            [rule for rule in candidate_rules.rules if not isinstance(rule, PrecursorMassRule)]
        )
        self.analogs = analogs
        self.towers = towers
        self.random_seed = random_seed

    def merge(
        self,
        evidence: MassEvidence,
        existing: list[PooledCandidate],
        padding: list[Candidate],
        proposals: list[CatalogProposal],
    ) -> CatalogMerge:
        if not proposals:
            return CatalogMerge(
                pool=existing, padding=padding, proposals=[], additions=0, promoted=0, rejected=Counter()
            )
        pool = list(existing)
        identity_to_position = {}
        for position, candidate in enumerate(pool):
            identity_to_position.setdefault(self._key(candidate.smiles), position)
        padded_keys = {self._key(candidate.smiles) for candidate in padding}
        accepted, rows, rejected = self._classify(evidence, proposals, identity_to_position, padded_keys)
        promoted = {proposal.scorer_key for proposal in accepted if proposal.scorer_key in padded_keys}
        additions = len(accepted) - len(promoted)
        if self.random_seed is not None:
            accepted, rows, rejected = self._draw(evidence, additions, identity_to_position.keys() | padded_keys)
            promoted = set()
        else:
            for proposal in proposals:
                position = identity_to_position.get(proposal.scorer_key)
                if position is not None:
                    pool[position] = pool[position].model_copy(
                        update={
                            "catalog_fingerprint_rank": proposal.rank,
                            "catalog_fingerprint_similarity": proposal.similarity,
                        }
                    )
        if accepted:
            smiles = [proposal.smiles for proposal in accepted]
            tower_scores = self.towers.scores(evidence.spectra, smiles)
            analog_scores = self.analogs.evidence_for(evidence, smiles)
            pool.extend(
                PooledCandidate(
                    structure_key=proposal.structure_key,
                    smiles=proposal.smiles,
                    mass_error_ppm=proposal.mass_error_ppm,
                    tower_score=float(tower) or None,
                    analog_score=float(analog) or None,
                    groups=frozenset({CATALOG_GROUP}),
                    catalog_fingerprint_rank=proposal.rank,
                    catalog_fingerprint_similarity=proposal.similarity,
                )
                for proposal, tower, analog in zip(accepted, tower_scores, analog_scores, strict=True)
            )
        return CatalogMerge(
            pool=pool,
            padding=[candidate for candidate in padding if self._key(candidate.smiles) not in promoted],
            proposals=rows,
            additions=additions,
            promoted=len(promoted),
            rejected=rejected,
        )

    def _key(self, smiles: str) -> str | None:
        try:
            return self.search.known_keys.get(smiles) or self.keyer.key(smiles)
        except (ValueError, RuntimeError):
            return None

    def _classify(
        self,
        evidence: MassEvidence,
        proposals: Sequence[CatalogProposal],
        existing: dict[str | None, int],
        padded_keys: set[str | None],
    ) -> tuple[list[CatalogProposal], list[dict], Counter[str]]:
        accepted, rows, rejected = [], [], Counter()
        for proposal in proposals:
            if proposal.scorer_key in existing:
                outcome = "existing"
            else:
                broken = self.rules.broken_rule(proposal.smiles, evidence)
                if broken:
                    outcome = "rejected"
                    rejected[broken] += 1
                else:
                    outcome = "padding-promoted" if proposal.scorer_key in padded_keys else "added"
                    accepted.append(proposal)
            rows.append({"molecule_id": evidence.molecule_id, **proposal.model_dump(), "outcome": outcome})
        return accepted, rows, rejected

    def _draw(
        self, evidence: MassEvidence, count: int, existing: set[str | None]
    ) -> tuple[list[CatalogProposal], list[dict], Counter[str]]:
        if count == 0:
            return [], [], Counter()
        random = self.search.random(evidence, self.random_seed)
        accepted, rows, rejected = [], [], Counter()
        for proposal in random:
            if proposal.scorer_key in existing:
                continue
            broken = self.rules.broken_rule(proposal.smiles, evidence)
            if broken:
                rejected[broken] += 1
                continue
            proposal = proposal.model_copy(update={"rank": len(accepted) + 1})
            accepted.append(proposal)
            rows.append({"molecule_id": evidence.molecule_id, **proposal.model_dump(), "outcome": "added"})
            if len(accepted) == count:
                break
        if len(accepted) != count:
            raise ValueError(f"{evidence.molecule_id}: only {len(accepted)} of {count} random controls could be drawn")
        return accepted, rows, rejected
