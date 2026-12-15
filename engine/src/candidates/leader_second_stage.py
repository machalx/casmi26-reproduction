
from src.candidates.base import BaseRankingStage
from src.candidates.datamodels import LeaderSecondStageConfig, RankedList, StageContext
from src.candidates.ranked_lists import vote_key
from src.chem.connectivity_key import ConnectivityKeyer

LEADER_SECOND_STAGE = "leader-second"


class LeaderSecondStage(BaseRankingStage):
    """When the leader of the list `config.list` (read from `StageContext.lists`) is not the ranking's first, every
    entry of its connectivity key is taken out and its first entry (the list's leader itself when the ranking lacks
    the key) is put at place 2; the first `config.depth` are the list, the rest the tail, the key's other entries
    last. Place 1 never moves.

    Example: the second list's leader at place 5 of 25 goes to place 2; the places 2 to 4 move down one, and the old
    place 25 is the first of the tail."""

    def __init__(self, connectivity_keyer: ConnectivityKeyer, config: LeaderSecondStageConfig):
        super().__init__(LEADER_SECOND_STAGE, protected_places=1)
        self.connectivity_keyer = connectivity_keyer
        self.config = config

    def _staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        second = context.lists.get(self.config.list)
        entries = list(ranking.in_order)
        if second is None or not second.candidates or not entries:
            self.counts["no leader to read"] += 1
            return ranking
        leader = second.candidates[0]
        key = vote_key(leader, self.connectivity_keyer)
        if key is None or vote_key(entries[0], self.connectivity_keyer) == key:
            self.counts["the leader is first"] += 1
            return ranking
        held = [entry for entry in entries if vote_key(entry, self.connectivity_keyer) == key]
        rest = [entry for entry in entries if vote_key(entry, self.connectivity_keyer) != key]
        self.counts["moved to place 2" if held else "added at place 2"] += 1
        placed = [rest[0], held[0] if held else leader, *rest[1:], *held[1:]]
        depth = self.config.depth
        return ranking.model_copy(update={"candidates": tuple(placed[:depth]), "tail": tuple(placed[depth:])})
