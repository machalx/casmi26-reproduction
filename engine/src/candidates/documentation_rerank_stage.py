
from src.candidates.base import BaseRankingStage
from src.candidates.candidate_union import submitted_candidates
from src.candidates.datamodels import Candidate, DocumentationRerankConfig, RankedList, StageContext
from src.candidates.documentation_rerank import documentation_reranked
from src.chem.connectivity_key import ConnectivityKeyer

DOCUMENTATION_RERANK_STAGE = "documentation-rerank"


class DocumentationRerankStage(BaseRankingStage):
    """The ranking's first `depth` ranked candidates ordered again by their place and their documentation     (`documentation_reranked`)."""

    def __init__(self, connectivity_keyer: ConnectivityKeyer, config: DocumentationRerankConfig):
        super().__init__(DOCUMENTATION_RERANK_STAGE, protected_places=1 if config.lock_first else 0)
        self.connectivity_keyer = connectivity_keyer
        self.config = config

    def _staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        ordered = [ranked.candidate for ranked in ranking.candidates]
        reachable = {
            id(candidate) for candidate in submitted_candidates(ordered, context.pool, context.submitted_groups)
        }
        documentation = {
            (candidate.structure_key, candidate.smiles): candidate.documentation for candidate in context.pool
        }

        def ranking_key(candidate: Candidate) -> str | None:
            if id(candidate) not in reachable or context.masked(candidate):
                return None
            return self.connectivity_keyer.key(candidate.smiles)

        reranked = documentation_reranked(
            ordered,
            lambda candidate: documentation.get((candidate.structure_key, candidate.smiles)),
            weight=self.config.weight,
            rank_weight=self.config.rank_weight,
            depth=self.config.depth,
            lock_first=self.config.lock_first,
            ranking_key=ranking_key,
        )
        by_candidate = {id(ranked.candidate): ranked for ranked in ranking.candidates}
        return ranking.model_copy(update={"candidates": tuple(by_candidate[id(candidate)] for candidate in reranked)})
