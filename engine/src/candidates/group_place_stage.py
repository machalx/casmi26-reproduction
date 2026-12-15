
from src.candidates.base import BaseRankingStage
from src.candidates.candidate_union import submitted_candidates
from src.candidates.datamodels import GroupPlaceStageConfig, PoolGroupName, RankedCandidate, RankedList, StageContext
from src.candidates.group_place import group_placed
from src.candidates.ranked_lists import vote_key
from src.chem.connectivity_key import ConnectivityKeyer

GROUP_PLACE_STAGE = "group-place"
NO_GROUP: frozenset[PoolGroupName] = frozenset()


class GroupPlaceStage(BaseRankingStage):
    """Each named group's leader at its place or higher (`GroupPlaceStageConfig`, `group_placed`), over the ranking's     candidates (not its tail)."""

    def __init__(self, connectivity_keyer: ConnectivityKeyer, config: GroupPlaceStageConfig):
        super().__init__(GROUP_PLACE_STAGE, protected_places=1)
        self.connectivity_keyer = connectivity_keyer
        self.config = config

    def _staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        entries = list(ranking.candidates)
        reachable = {
            id(candidate)
            for candidate in submitted_candidates(
                [entry.candidate for entry in entries], context.pool, context.submitted_groups
            )
        }
        column = self.config.column

        def column_value(entry: RankedCandidate) -> float | None:
            return getattr(entry.pooled, column) if entry.pooled is not None else None

        placed, events = group_placed(
            entries,
            self.config,
            groups_of=lambda entry: entry.pooled.groups if entry.pooled is not None else NO_GROUP,
            value_of=column_value,
            library_score_of=lambda entry: entry.pooled.library_score if entry.pooled is not None else None,
            reaches=lambda entry: id(entry.candidate) in reachable and not context.masked(entry.candidate),
            key_of=lambda entry: vote_key(entry, self.connectivity_keyer),
        )
        self.counts.update(events)
        return ranking.model_copy(update={"candidates": tuple(placed)})
