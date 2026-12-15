
from collections.abc import Mapping, Sequence

from src.candidates.base import BaseListEngine, BasePoolOrderer
from src.candidates.datamodels import (
    Candidate,
    ListViewConfig,
    MassEvidence,
    PooledCandidate,
    PoolGroupName,
    RankedCandidate,
    RankedList,
)
from src.candidates.ranked_lists import standardised
from src.chem.connectivity_key import ConnectivityKeyer

DATABASE_GROUP = frozenset({PoolGroupName.DATABASE})


class PoolViewEngine(BaseListEngine):
    """The candidates of the view's groups, in the order its orderer gives the whole pool, one a connectivity key: the     first `depth` keys are the list and the rest its tail."""

    def __init__(self, connectivity_keyer: ConnectivityKeyer, pool_orderer: BasePoolOrderer, config: ListViewConfig):
        self.connectivity_keyer = connectivity_keyer
        self.pool_orderer = pool_orderer
        self.config = config

    def start_run(self) -> None:
        self.pool_orderer.start_run()

    def log_summary(self) -> None:
        self.pool_orderer.log_summary()

    @property
    def name(self) -> str:
        return self.config.name

    def counted(self) -> Mapping[str, int]:
        return self.pool_orderer.counted()

    def ranked(self, evidence: MassEvidence, pool: Sequence[PooledCandidate]) -> RankedList:
        groups = frozenset(self.config.groups)
        pooled = {(candidate.structure_key, candidate.smiles): candidate for candidate in pool}
        depth = self.config.depth
        members: list[tuple[Candidate, PooledCandidate, str | None]] = []
        seen_keys: set[str] = set()
        for candidate in self.pool_orderer.ordered(pool):
            columns = pooled.get((candidate.structure_key, candidate.smiles))
            if columns is None or not (columns.groups or DATABASE_GROUP) & groups:
                continue
            if len(seen_keys) >= depth:
                # Past the depth the tail is keyed by whoever reads it, as far as it reads: a key is about 15 ms of
                # RDKit, and a view of 700 candidates keyed whole cost 10 s a molecule.
                members.append((candidate, columns, None))
                continue
            key = self.connectivity_keyer.key(candidate.smiles)
            if key is None or key in seen_keys:
                continue
            seen_keys.add(key)
            members.append((candidate, columns, key))
        scores = standardised([candidate.score for candidate, _, _ in members], self.config.depth)
        ranked = [
            RankedCandidate(
                candidate=candidate,
                connectivity_key=key,
                score=candidate.score,
                standardised=score,
                pooled=columns,
                origin=self.config.name,
            )
            for (candidate, columns, key), score in zip(members, scores, strict=True)
        ]
        return RankedList(name=self.config.name, candidates=tuple(ranked[:depth]), tail=tuple(ranked[depth:]))
