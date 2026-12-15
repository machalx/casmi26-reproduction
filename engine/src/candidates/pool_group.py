
from collections.abc import Sequence

from src.candidates.base import BaseCandidateGeneratorFactory, BasePoolOrderer
from src.candidates.datamodels import PooledCandidate, PoolGroupConfig, PoolGroupName


class PoolGroup:
    """One group of the pool: the structures one generator proposes outside the structure database, and how the
    order treats them."""

    def __init__(self, candidate_generator_factory: BaseCandidateGeneratorFactory, config: PoolGroupConfig):
        self.candidate_generator_factory = candidate_generator_factory
        self.config = config

    @property
    def name(self) -> PoolGroupName:
        return self.config.name

    def with_its_best(self, pool: Sequence[PooledCandidate], pool_orderer: BasePoolOrderer) -> list[PooledCandidate]:
        """`pool` with only the group's first `config.kept` candidates by `pool_orderer`, the other candidates as they
        are. Call it once the group's candidates have their analog evidence: the order reads it. A candidate the
        group doesn't keep leaves the pool, whatever other group proposed it.

        Example: PubChem keeps 300. Of a molecule's 1,000 PubChem candidates the best 300 stay, and an edit product
        that PubChem holds stays only if it is among them.
        """
        members = [candidate for candidate in pool if self.name in candidate.groups]
        if self.config.kept is None or len(members) <= self.config.kept:
            return list(pool)
        best = {candidate.structure_key for candidate in pool_orderer.ordered(members)[: self.config.kept]}
        return [candidate for candidate in pool if self.name not in candidate.groups or candidate.structure_key in best]
