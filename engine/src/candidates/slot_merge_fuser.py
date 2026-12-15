
import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from src.candidates.base import BaseListFuser
from src.candidates.datamodels import MassEvidence, PoolGroupName, RankedCandidate, RankedList, SlotMergeConfig
from src.candidates.ranked_lists import vote_key
from src.chem.connectivity_key import ConnectivityKeyer

logger = logging.getLogger(__name__)

# A spread under this reads every lead as 0: a channel whose fits are all equal leads by nothing.
SPREAD_FLOOR = 1e-9

MERGE_PART = "merge"
DATABASE_GROUP = frozenset({PoolGroupName.DATABASE})


class SlotMergeFuser(BaseListFuser):
    """The main list with the channel's candidates in fixed places (`SlotMergeConfig` says which and when). The merged
    list takes the main list's name, holds `depth` candidates, and keeps the rest as its tail: what is left of the main
    list, then of the channel's when it was merged. Each candidate keeps its own list's score and origin.

    Example: main A, B, C (best library score 0.5), channel X, Y, sparse slots 2 and 4, no lead and no promotion:
    A, X, B, Y, C. With the main list's best library score 0.9: A, B, C."""

    def __init__(self, connectivity_keyer: ConnectivityKeyer, config: SlotMergeConfig):
        self.connectivity_keyer = connectivity_keyer
        self.config = config

        self.counts: Counter[str] = Counter()

    def start_run(self) -> None:
        self.counts.clear()

    @property
    def name(self) -> str:
        return MERGE_PART

    def counted(self) -> Mapping[str, int]:
        return self.counts

    def log_summary(self) -> None:
        counts = self.counts
        if not counts["molecules"]:
            return
        logger.info(
            "The channel's merge over %d molecules: %d without a channel list, %d shielded by a library match of %g "
            "or more; %d with the dense slots, %d the sparse; the leader promoted by its score and prior for %d, by "
            "its lead for %d; leads in %s (%d read in the channel's own spread, no window fit kept)",
            counts["molecules"],
            counts["without a channel list"],
            counts["shielded"],
            self.config.library_shield,
            counts["dense slots"],
            counts["sparse slots"],
            counts["promoted by score and prior"],
            counts["promoted by lead"],
            "spreads of the window's fit" if self.config.lead_in_spreads else "the fit's raw units",
            counts["leads in the channel's own spread"],
        )

    @property
    def reads(self) -> tuple[str, ...]:
        return self.config.main, self.config.channel

    def fused(self, lists: Mapping[str, RankedList], evidence: MassEvidence) -> RankedList:
        config = self.config
        main, channel = lists[config.main], lists[config.channel]
        best_library = _best(main.in_order, "library_score")
        self.counts["molecules"] += 1
        if not channel.candidates or (best_library is not None and best_library >= config.library_shield):
            self.counts["without a channel list" if not channel.candidates else "shielded"] += 1
            return self._listed(main.name, list(main.candidates), [main.candidates, main.tail])

        # The channel's candidates the main list holds stay where the main list has them, and a candidate without a
        # key never enters.
        kept_out = {None, *(vote_key(candidate, self.connectivity_keyer) for candidate in main.candidates)}
        entering = [
            candidate
            for candidate in channel.candidates
            if vote_key(candidate, self.connectivity_keyer) not in kept_out
        ]
        best_main_fit = _best(self._fit_candidates(main), config.fit.value)
        spread = self._spread(channel) if config.lead_in_spreads else None
        lead = self._lead(_best(channel.in_order, config.fit.value), best_main_fit, spread)
        dense = lead is not None and lead > config.dense_lead
        self.counts["dense slots" if dense else "sparse slots"] += 1
        slots = config.dense_slots if dense else config.sparse_slots
        merged = _slotted(list(main.candidates), entering, frozenset(slots), config.depth)
        leader = channel.candidates[0]
        promotion = self._promotion(leader, best_main_fit, spread)
        if promotion is not None:
            self.counts[promotion] += 1
            leader_key = vote_key(leader, self.connectivity_keyer)
            merged = [leader, *(c for c in merged if vote_key(c, self.connectivity_keyer) != leader_key)]
        return self._listed(main.name, merged, [merged, main.candidates, main.tail, entering, channel.tail])

    def _fit_candidates(self, main: RankedList) -> tuple[RankedCandidate, ...]:
        """The main list's candidates the leads are measured from: those of `fit_groups` (a candidate of no group
        is the database's), or every one."""
        if self.config.fit_groups is None:
            return main.in_order
        groups = frozenset(self.config.fit_groups)
        return tuple(
            candidate
            for candidate in main.in_order
            if candidate.pooled is not None and (candidate.pooled.groups or DATABASE_GROUP) & groups
        )

    def _promotion(self, leader: RankedCandidate, best_main_fit: float | None, spread: float | None) -> str | None:
        """Why the channel's leader goes first, None when it does not: its score and prior both pass, or its own fit
        leads."""
        config = self.config
        prior = getattr(leader.pooled, config.prior.value, None) if leader.pooled is not None else None
        fit = getattr(leader.pooled, config.fit.value, None) if leader.pooled is not None else None
        lead = self._lead(fit, best_main_fit, spread)
        by_score = leader.score is not None and leader.score > config.promotion_score
        if by_score and (prior or 0.0) >= config.promotion_prior:
            return "promoted by score and prior"
        if lead is not None and lead > config.promotion_lead:
            return "promoted by lead"
        return None

    def _spread(self, channel: RankedList) -> float:
        """The spread a lead is read in (`lead_in_spreads`): the PubChem window's fit, kept on the channel's
        candidates; for a pool without it, the population spread of the channel's own fits, counted. 0 when no
        candidate of the channel has the fit."""
        candidates = [candidate.pooled for candidate in channel.in_order if candidate.pooled is not None]
        window = next((pooled.window_fit_spread for pooled in candidates if pooled.window_fit_spread is not None), None)
        if window is not None:
            return window
        self.counts["leads in the channel's own spread"] += 1
        fits = [getattr(pooled, self.config.fit.value) for pooled in candidates]
        values = [fit for fit in fits if fit is not None and math.isfinite(fit)]
        return float(np.std(values)) if values else 0.0

    @staticmethod
    def _lead(channel_fit: float | None, best_main_fit: float | None, spread: float | None = None) -> float | None:
        """How far `channel_fit` leads the main list's best fit, in the fit's units, or in `spread`s when one is
        given (0 for a spread under `SPREAD_FLOOR`); infinite when no main candidate has the fit (the public
        notebook's convention for a pool without evidence), None when the channel's has none."""
        if best_main_fit is None:
            return math.inf
        if channel_fit is None:
            return None
        lead = channel_fit - best_main_fit
        if spread is None:
            return lead
        return lead / spread if spread >= SPREAD_FLOOR else 0.0

    def _listed(
        self, name: str, placed: list[RankedCandidate], sources: Sequence[Sequence[RankedCandidate]]
    ) -> RankedList:
        """The first `depth` of `placed` as the list, and the rest of `sources`, in their order, as its tail: one a key
        among the keyed candidates, and an unkeyed one (a view's tail, keyed only as far as a reader reads) once by its
        identity, so that a later reader skips a key it holds already."""
        depth = self.config.depth
        listed = placed[:depth]
        held = {vote_key(candidate, self.connectivity_keyer) for candidate in listed}
        seen = {candidate.identity for candidate in listed}
        tail = []
        for source in sources:
            for candidate in source:
                key = candidate.connectivity_key
                if key is None and candidate.identity not in seen:
                    seen.add(candidate.identity)
                    tail.append(candidate)
                elif key is not None and key not in held:
                    held.add(key)
                    seen.add(candidate.identity)
                    tail.append(candidate)
        return RankedList(name=name, candidates=tuple(listed), tail=tuple(tail))


def _slotted(
    main: list[RankedCandidate], channel: list[RankedCandidate], slots: frozenset[int], depth: int
) -> list[RankedCandidate]:
    """`depth` places at most: a slot's place takes the channel's next candidate, another place the main list's next;
    when one list runs out the other fills on."""
    merged: list[RankedCandidate] = []
    next_main = next_channel = 0
    for place in range(1, depth + 1):
        if place in slots and next_channel < len(channel):
            merged.append(channel[next_channel])
            next_channel += 1
        elif next_main < len(main):
            merged.append(main[next_main])
            next_main += 1
        elif next_channel < len(channel):
            merged.append(channel[next_channel])
            next_channel += 1
    return merged


def _best(candidates: Sequence[RankedCandidate], column: str) -> float | None:
    """The largest value of the pool's `column` among `candidates`; None when none has it."""
    values = [
        value
        for candidate in candidates
        if candidate.pooled is not None and (value := getattr(candidate.pooled, column)) is not None
    ]
    return max(values) if values else None
