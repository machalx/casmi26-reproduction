
import logging
from collections import Counter
from collections.abc import Mapping

from src.candidates.base import BaseListFuser
from src.candidates.datamodels import MassEvidence, RankedCandidate, RankedList, ReciprocalRankConfig
from src.candidates.rank_votes import rank_votes
from src.candidates.ranked_lists import standardised, vote_key
from src.chem.connectivity_key import ConnectivityKeyer

logger = logging.getLogger(__name__)


FUSION_PART = "fusion"

# candidates, its leader displaced, and, with an agreement, the lists' leaders disagreeing (the first list kept).
REORDERED = "reordered the first list"
LEADER_DISPLACED = "displaced the first list's leader"
DISAGREED = "the leaders disagree: the list stands"
AGREED = "the leaders agree: fused"


class ReciprocalRankFuser(BaseListFuser):

    def __init__(self, connectivity_keyer: ConnectivityKeyer, config: ReciprocalRankConfig):
        self.connectivity_keyer = connectivity_keyer
        self.config = config
        self.counts: Counter[str] = Counter()

    @property
    def name(self) -> str:
        return FUSION_PART

    @property
    def reads(self) -> tuple[str, ...]:
        return self.config.list_names

    def start_run(self) -> None:
        self.counts.clear()

    def counted(self) -> Mapping[str, int]:
        return dict(self.counts)

    def log_summary(self) -> None:
        if self.counts:
            logger.info("The fusion: %s", ", ".join(f"{event} {count}" for event, count in sorted(self.counts.items())))

    def fused(self, lists: Mapping[str, RankedList], evidence: MassEvidence) -> RankedList:
        agreement = self.config.agreement
        if agreement is not None:
            within = lists[agreement.within]
            if not self._agree(lists[agreement.leader_of], within, agreement.places):
                self.counts[DISAGREED] += 1
                return RankedList(name=self.config.name, candidates=within.candidates, tail=within.tail)
            self.counts[AGREED] += 1
        ordered_keys: dict[str, dict[str, None]] = {}
        first_met: dict[str, RankedCandidate] = {}
        for list_weight in self.config.weights:
            seen: dict[str, None] = {}
            for candidate in lists[list_weight.name].candidates:
                key = vote_key(candidate, self.connectivity_keyer)
                if key is None or key in seen:
                    continue
                seen[key] = None
                first_met.setdefault(key, candidate)
            ordered_keys[list_weight.name] = seen
        weights = {weight.name: weight.weight for weight in self.config.weights}
        scores = rank_votes(ordered_keys, weights, self.config.k)
        order = sorted(scores, key=lambda key: -scores[key])
        self._count_changes(lists[self.config.weights[0].name], order)
        standardised_scores = standardised([scores[key] for key in order], self.config.kept)
        fused = [
            first_met[key].model_copy(
                update={
                    "candidate": first_met[key].candidate.model_copy(update={"score": scores[key]}),
                    "connectivity_key": key,
                    "score": scores[key],
                    "standardised": standardised_score,
                }
            )
            for key, standardised_score in zip(order, standardised_scores, strict=True)
        ]
        kept = self.config.kept
        return RankedList(name=self.config.name, candidates=tuple(fused[:kept]), tail=tuple(fused[kept:]))

    def _keys(self, ranked: RankedList, count: int) -> list[str]:
        """The first `count` connectivity keys of `ranked`'s candidates, one a key."""
        keys: list[str] = []
        for candidate in ranked.candidates:
            key = vote_key(candidate, self.connectivity_keyer)
            if key is not None and key not in keys:
                keys.append(key)
                if len(keys) >= count:
                    break
        return keys

    def _agree(self, leading: RankedList, within: RankedList, places: int) -> bool:
        """Whether `leading`'s leader is among `within`'s first `places` keys; False when `leading` has none."""
        leader = self._keys(leading, 1)
        return bool(leader) and leader[0] in self._keys(within, places)

    def _count_changes(self, first: RankedList, order: list[str]) -> None:
        """Counts a molecule whose fused order differs from the first list's own among its candidates' places, and one
        whose first list's leader is not the fused list's."""
        own = self._keys(first, len(first.candidates))
        if own and order[: len(own)] != own:
            self.counts[REORDERED] += 1
        if own and order[0] != own[0]:
            self.counts[LEADER_DISPLACED] += 1
