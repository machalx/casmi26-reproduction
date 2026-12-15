
import sys

from src.candidates.base import BaseRankingStage
from src.candidates.datamodels import FillStageConfig, RankedList, StageContext
from src.candidates.ranked_lists import vote_key
from src.chem.connectivity_key import ConnectivityKeyer

FILL_STAGE = "fill"


class FillStage(BaseRankingStage):
    """When the ranking (its candidates and tail) holds fewer than `config.depth` connectivity keys, the keys it lacks
    are added to its tail from the lists `config.lists` of `StageContext.lists`, in that order, each read whole, until
    it holds `depth`. It moves no place: every place it is given is protected.

    Example: a ranking of 18 keys, and a main list whose tail holds 30 keys the ranking lacks: the first 7 of them are
    added."""

    def __init__(self, connectivity_keyer: ConnectivityKeyer, config: FillStageConfig):
        super().__init__(FILL_STAGE, protected_places=sys.maxsize)
        self.connectivity_keyer = connectivity_keyer
        self.config = config

    def _staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        seen = {vote_key(entry, self.connectivity_keyer) for entry in ranking.in_order} - {None}
        if len(seen) >= self.config.depth:
            return ranking
        added = []
        for name in self.config.lists:
            listed = context.lists.get(name)
            for candidate in listed.in_order if listed is not None else ():
                if len(seen) >= self.config.depth:
                    break
                key = vote_key(candidate, self.connectivity_keyer)
                if key is None or key in seen:
                    continue
                seen.add(key)
                added.append(candidate)
                self.counts[f"filled from {name}"] += 1
        if not added:
            self.counts["short, nothing to fill with"] += 1
            return ranking
        return ranking.model_copy(update={"tail": ranking.tail + tuple(added)})
