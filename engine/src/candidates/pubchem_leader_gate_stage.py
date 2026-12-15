
from src.candidates.base import BaseRankingStage
from src.candidates.candidate_union import submitted_candidates
from src.candidates.datamodels import PooledCandidate, PubchemLeaderGateConfig, RankedList, StageContext
from src.candidates.pubchem_leader_gate import pubchem_leader_gated

PUBCHEM_LEADER_GATE_STAGE = "pubchem-leader-gate"


class PubchemLeaderGateStage(BaseRankingStage):
    """The ranking with PubChem's leader first when the gate fires (`pubchem_leader_gated`); as it is otherwise.
    PubChem's group is read over the pool's candidates that can reach the ranking: one outside the submitted groups
    or masked is not in it, so a class 3 split's true structure never leads the group. It may move the first place.

    Example: a group of five whose fits are 1, 2, 3, 4 and 10 and whose documentation is 0 but for the last, 8: the
    last's number is 2.90, and at the threshold 2.5 it goes first."""

    def __init__(self, config: PubchemLeaderGateConfig):
        super().__init__(PUBCHEM_LEADER_GATE_STAGE)
        self.config = config

    def _staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        ordered = [ranked.candidate for ranked in ranking.candidates]
        reachable = {
            (candidate.structure_key, candidate.smiles)
            for candidate in submitted_candidates(ordered, context.pool, context.submitted_groups)
        }

        def live(candidate: PooledCandidate) -> bool:
            return (candidate.structure_key, candidate.smiles) in reachable and not context.masked(candidate)

        gated = pubchem_leader_gated(
            ordered, context.pool, lambda candidate: candidate.documentation, self.config, live
        )
        by_candidate = {id(ranked.candidate): ranked for ranked in ranking.candidates}
        return ranking.model_copy(update={"candidates": tuple(by_candidate[id(candidate)] for candidate in gated)})
