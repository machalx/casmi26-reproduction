
import math
from collections.abc import Mapping, Sequence

import numpy as np

from src.candidates.base import BasePoolRanker
from src.candidates.datamodels import FittedSelector, PooledCandidate, SelectorForm, World, WorldPrior
from src.candidates.score_orderers import ConfidentLibraryOrderer, ScoreOrderer
from src.candidates.selector_features import (
    DOCUMENTATION_TERM,
    POOL_FEATURE_NAMES,
    POOL_FEATURE_SET,
    ConstantTerms,
    TermsOrder,
    candidate_world,
    constant_terms,
    held_world,
    pool_features,
    standardized_terms,
)


class ConstantsPoolSelector(BasePoolRanker):
    """A selector of the form `constants`: the profile's order with the learned numbers (`terms-v1`), in units of
    the analog evidence's weight, so that its scores are the profile's scores with other numbers."""

    def __init__(self, order: ScoreOrderer):
        self.order = order

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        return list(self.order.scores(pool))


class StandardizedTermsPoolSelector(BasePoolRanker):

    def __init__(
        self, terms_order: TermsOrder, units: Sequence[float], feature_set: str, terms: ConstantTerms | None = None
    ):
        self.terms_order = terms_order
        self.units = tuple(units)
        self.feature_set = feature_set
        # One pool's terms computed elsewhere, read in place of the pool's own: a control of a reading that gives a

        self.terms = terms

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        if not pool:
            return []
        if self.terms is not None and len(self.terms.terms) != len(pool):
            raise ValueError(f"the terms given are of {len(self.terms.terms)} candidates, the pool has {len(pool)}")
        own = self.terms if self.terms is not None else constant_terms(pool, self.terms_order)
        return standardized_terms(own, self.feature_set, self.terms_order).scores(self.units).tolist()

    def spectral_scores(self, pool: Sequence[PooledCandidate]) -> np.ndarray:
        if not pool:
            return np.empty(0, dtype=np.float64)
        own = self.terms if self.terms is not None else constant_terms(pool, self.terms_order)
        st = standardized_terms(own, self.feature_set, self.terms_order)
        width = st.terms.shape[1]
        weights = np.asarray(self.units[:width], dtype=np.float64).copy()
        for i, name in enumerate(self.terms_order.feature_names[:width]):
            if name == DOCUMENTATION_TERM:
                weights[i] = 0.0
        return st.terms @ weights


class LinearPoolSelector(BasePoolRanker):
    """A selector of the form `linear` (form A): a weight a feature of `pool-v1`, on the features standardized by the
    fit's means and spreads. Its scores are log-probabilities up to a number the same for every candidate of the
    pool. A candidate missing a score has its `miss:` feature, so a pool never raises."""

    def __init__(self, fitted: FittedSelector):
        if fitted.feature_set != POOL_FEATURE_SET or fitted.feature_names != POOL_FEATURE_NAMES:
            raise ValueError(f"a selector of the form linear reads {POOL_FEATURE_SET}, not {fitted.feature_set}")
        self.weights = np.asarray(fitted.weights, dtype=np.float64)
        self.means = np.asarray(fitted.means, dtype=np.float64)
        self.scales = np.asarray(fitted.scales, dtype=np.float64)

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        if not pool:
            return []
        return (((pool_features(pool) - self.means) / self.scales) @ self.weights).tolist()


class SelectorOrderer(ScoreOrderer):

    LEAD = ConfidentLibraryOrderer.LEAD

    def __init__(
        self,
        pool_selector: BasePoolRanker,
        guard_confidence: float | None,
        world_shift: Mapping[World, float] | None = None,
    ):
        self.pool_selector = pool_selector
        self.guard_confidence = guard_confidence
        self.world_shift = dict(world_shift or {})

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        scores = self.pool_selector.scores(pool)
        return [
            self.LEAD + candidate.library_score
            if self.guard_confidence is not None and (candidate.library_score or 0.0) >= self.guard_confidence
            else score + self.world_shift.get(candidate_world(candidate), 0.0)
            for candidate, score in zip(pool, scores, strict=True)
        ]

    def unmasked_components(self, pool: Sequence[PooledCandidate]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(pool)
        if not n:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty
        raw_base = np.asarray(self.pool_selector.scores(pool), dtype=np.float64)
        shifts = np.asarray(
            [self.world_shift.get(candidate_world(candidate), 0.0) for candidate in pool], dtype=np.float64
        )
        raw = raw_base + shifts

        # Decompose network selectors (`NetworkPoolSelector` / `PeakReaderSelector`) into pure spectral form-C +
        # peak_reader_score.
        constants = getattr(self.pool_selector, "constants", None)
        scale = getattr(self.pool_selector, "scale", None)
        if constants is not None and scale is not None:
            reader_values = getattr(self.pool_selector, "reader_values", None)
            if reader_values is not None:
                pr_raw = np.asarray(reader_values, dtype=np.float64)
                if len(pr_raw) != n:
                    raise ValueError(f"the reader read {len(pr_raw)} candidates, the pool has {n}")
            else:
                pr_raw = np.asarray([float(c.selector_score or 0.0) for c in pool], dtype=np.float64)
            base_spectral = (
                constants.spectral_scores(pool)
                if hasattr(constants, "spectral_scores")
                else np.asarray(constants.scores(pool), dtype=np.float64)
            )
            return raw, base_spectral + pr_raw / float(scale), pr_raw
        if hasattr(self.pool_selector, "spectral_scores"):
            return raw, self.pool_selector.spectral_scores(pool), np.zeros(n, dtype=np.float64)
        return raw, raw.copy(), np.zeros(n, dtype=np.float64)


def world_shift(fitted: FittedSelector, world_prior: WorldPrior) -> dict[World, float]:

    def held_share(prior: WorldPrior, world: World) -> float:
        return sum(prior.share(other) for other in World if held_world(other) == held_world(world))

    shift = {}
    for world in World:
        fitted_share, new_share = held_share(fitted.fitted_prior, world), held_share(world_prior, world)
        if fitted_share <= 0:
            shift[world] = 0.0
        elif new_share <= 0:
            shift[world] = -SelectorOrderer.LEAD
        else:
            shift[world] = math.log(new_share / fitted_share) / fitted.scale
    return shift


def selector_units(fitted: FittedSelector) -> dict[str, float]:
    """A selector of the form `constants` as the profile's own settings: each learned number over the analog
    evidence's weight, and the penalties as they are taken off.

    Example: weights 16.54 for the analog evidence and 6.17 for the towers give `towers.weight` 0.373."""
    if fitted.form == SelectorForm.LINEAR:
        raise ValueError(f"a selector of the form {fitted.form.value} is not a profile's settings")
    return {name: weight / fitted.scale for name, weight in zip(fitted.feature_names, fitted.weights, strict=True)}
