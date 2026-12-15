
import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from src.candidates.base import BasePoolOrderer
from src.candidates.candidate_union import window_fit_carrier
from src.candidates.datamodels import Candidate, ChannelOrderConfig, PooledCandidate, PoolGroupName

logger = logging.getLogger(__name__)

# The column the channel's z reads: the separation score, whose mean and spread over the window the generator keeps.
FIT_COLUMN = "fingerprint_separation_score"
# A spread under this gives every candidate z = 0: a window whose fits are all equal says nothing.
SPREAD_FLOOR = 1e-9
DATABASE_GROUP = frozenset({PoolGroupName.DATABASE})


class ChannelOrderer(BasePoolOrderer):

    def __init__(self, config: ChannelOrderConfig):
        self.config = config
        self.counts: Counter[str] = Counter()

    def start_run(self) -> None:
        self.counts.clear()

    def counted(self) -> Mapping[str, int]:
        return self.counts

    def log_summary(self) -> None:
        if not self.counts["pools"]:
            return
        logger.info(
            "The %s order of %s over %d pools: %d by the window's fit, %d by the view's own spread (no window fit "
            "kept), %d with every z 0 (a spread under %g); %d candidates without the separation score, %d without "
            "the prior %s",
            "channel" if self.config.window else "fit-and-prior",
            "+".join(group.value for group in self.config.groups),
            self.counts["pools"],
            self.counts["pools by the window's fit"],
            self.counts["pools by the view's own spread"],
            self.counts["pools with every z 0"],
            SPREAD_FLOOR,
            self.counts["candidates without the separation score"],
            self.counts["candidates without the prior"],
            self.config.prior.value,
        )

    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        groups = frozenset(self.config.groups)
        is_member = [bool((candidate.groups or DATABASE_GROUP) & groups) for candidate in pool]
        members = [candidate for candidate, member in zip(pool, is_member, strict=True) if member]
        if members:
            self.counts["pools"] += 1
        mean, spread = self._population(members)
        if members and spread is not None and spread < SPREAD_FLOOR:
            self.counts["pools with every z 0"] += 1
        entries = []
        for candidate, member in zip(pool, is_member, strict=True):
            score, has_fit = self._score(candidate, mean, spread, counted=member)
            entries.append((not member, not has_fit, -score, abs(candidate.mass_error_ppm), candidate.smiles, score))
        order = sorted(range(len(pool)), key=lambda place: entries[place][:5])
        return [
            Candidate(
                structure_key=pool[place].structure_key,
                smiles=pool[place].smiles,
                score=entries[place][5],
                mass_error_ppm=pool[place].mass_error_ppm,
            )
            for place in order
        ]

    def _population(self, members: Sequence[PooledCandidate]) -> tuple[float | None, float | None]:
        """The mean and the spread z is taken over: the window's fit, or the members' own separation scores'
        (population standard deviation); (None, None) when no member has the score."""
        if self.config.window:
            carrier = window_fit_carrier(members)
            if carrier is not None and carrier.window_fit_spread is not None:
                self.counts["pools by the window's fit"] += 1
                return carrier.window_fit_mean, carrier.window_fit_spread
        fits = [getattr(candidate, FIT_COLUMN) for candidate in members]
        values = np.array([fit for fit in fits if fit is not None and math.isfinite(fit)], dtype=np.float64)
        if not len(values):
            return None, None
        if self.config.window:
            self.counts["pools by the view's own spread"] += 1
        return float(values.mean()), float(values.std())

    def _score(
        self, candidate: PooledCandidate, mean: float | None, spread: float | None, counted: bool
    ) -> tuple[float, bool]:
        """`S` of a candidate and whether it has a fit; without one, the prior's part alone. `counted`: a member of
        the view, whose missing columns the run's summary counts."""
        prior = getattr(candidate, self.config.prior.value)
        if prior is None:
            self.counts["candidates without the prior"] += counted
            prior = 0.0
        prior_part = self.config.prior_weight * prior
        fit = getattr(candidate, FIT_COLUMN)
        if fit is None or not math.isfinite(fit) or mean is None or spread is None:
            self.counts["candidates without the separation score"] += counted and fit is None
            return prior_part, False
        if spread < SPREAD_FLOOR:
            return prior_part, True
        return (fit - mean) / spread + prior_part, True
