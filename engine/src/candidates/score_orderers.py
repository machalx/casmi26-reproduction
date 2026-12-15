
import math
from collections.abc import Collection, Mapping, Sequence

import numpy as np

from src.candidates.base import BasePoolOrderer, BasePoolRanker
from src.candidates.datamodels import (
    Candidate,
    DecoderShareConfig,
    FragmentShareConfig,
    MassErrorTermConfig,
    PooledCandidate,
    PoolGroupName,
)


class ScoreOrderer(BasePoolOrderer):
    """Orders a pool by one number a candidate, the highest first. A subclass gives the number of one candidate
    (`score`), or of every candidate at once when it depends on the rest of the pool (`scores`)."""

    def score(self, candidate: PooledCandidate) -> float:
        """The number `candidate` is ordered by."""
        raise NotImplementedError

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        """The number each candidate of `pool` is ordered by."""
        return [self.score(candidate) for candidate in pool]

    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        candidates = [
            Candidate(
                structure_key=pooled.structure_key,
                smiles=pooled.smiles,
                score=score,
                mass_error_ppm=pooled.mass_error_ppm,
            )
            for pooled, score in zip(pool, self.scores(pool), strict=True)
        ]
        candidates.sort(key=lambda candidate: (-candidate.score, abs(candidate.mass_error_ppm), candidate.smiles))
        return candidates


class FixedScoreOrderer(ScoreOrderer):

    def __init__(self, scores: Sequence[float]):
        self.fixed = [float(score) for score in scores]

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        if len(pool) != len(self.fixed):
            raise ValueError(f"{len(self.fixed)} scores for a pool of {len(pool)} candidates")
        return list(self.fixed)


class MassIndependentOrderer(BasePoolOrderer):
    """Mask precursor errors from ranking while preserving the measured evidence in its output."""

    def __init__(self, order: BasePoolOrderer):
        self.order = order

    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        mass_errors = {(candidate.structure_key, candidate.smiles): candidate.mass_error_ppm for candidate in pool}
        masked = [candidate.model_copy(update={"mass_error_ppm": 0.0}) for candidate in pool]
        return [
            candidate.model_copy(update={"mass_error_ppm": mass_errors[candidate.structure_key, candidate.smiles]})
            for candidate in self.order.ordered(masked)
        ]


class CatalogFingerprintOrderer(ScoreOrderer):
    """Add a similarity term to candidates whose eligibility comes from the catalog fingerprint route."""

    def __init__(self, order: ScoreOrderer, weight: float):
        self.order = order
        self.weight = weight

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        return [
            score + self.weight * (candidate.catalog_fingerprint_similarity or 0.0)
            if PoolGroupName.CATALOG_FINGERPRINT in candidate.groups
            else score
            for candidate, score in zip(pool, self.order.scores(pool), strict=True)
        ]


class DocumentationOrderer(ScoreOrderer):

    def __init__(self, order: ScoreOrderer, weight: float):
        self.order = order
        self.weight = weight

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        return [
            score + self.weight * (candidate.documentation or 0.0)
            for candidate, score in zip(pool, self.order.scores(pool), strict=True)
        ]


class MassErrorTermOrderer(ScoreOrderer):

    def __init__(self, order: ScoreOrderer, config: MassErrorTermConfig):
        self.order = order
        self.config = config

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        return [
            score - self.config.weight * min(abs(candidate.mass_error_ppm), self.config.cap)
            for candidate, score in zip(pool, self.order.scores(pool), strict=True)
        ]


class GroupPenaltyOrderer(ScoreOrderer):

    def __init__(self, order: ScoreOrderer, penalties: Mapping[PoolGroupName, float]):
        self.order = order
        self.penalties = penalties

    def penalty(self, candidate: PooledCandidate) -> float:
        return min((self.penalties.get(group, 0.0) for group in candidate.groups), default=0.0)

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        return [score - self.penalty(candidate) for candidate, score in zip(pool, self.order.scores(pool), strict=True)]


class DecoderShareOrderer(ScoreOrderer):

    def __init__(
        self,
        order: ScoreOrderer,
        config: DecoderShareConfig,
        groups_apart: Sequence[PoolGroupName] = (),
        *,
        temperature: float | None = None,
    ):
        self.order = order
        self.config = config
        resolved_temperature = float(config.temperature if temperature is None else temperature)
        if not math.isfinite(resolved_temperature) or resolved_temperature <= 0.0:
            raise ValueError(f"DecoderShareOrderer temperature must be finite and > 0, got {resolved_temperature!r}")
        self.temperature = resolved_temperature
        # The pool groups whose candidates share the probability among themselves, in the groups' order.
        self.groups_apart = tuple(groups_apart)

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        return (np.asarray(self.order.scores(pool), dtype=np.float64) + self.config.weight * self.shares(pool)).tolist()

    def shares(self, pool: Sequence[PooledCandidate]) -> np.ndarray:
        """Each candidate's share of its softmax's probability: one softmax for each group judged apart, one for the
        rest. Zeros for a softmax the judge answered for none of."""
        values = np.array(
            [
                np.nan
                if candidate.decoder_score is None
                else candidate.decoder_score - self.config.formula_share * (candidate.decoder_formula_score or 0.0)
                for candidate in pool
            ],
            dtype=np.float64,
        )
        # The place in `groups_apart` of the softmax each candidate shares in; the rest's is one past the last.
        softmax_of = np.array([self._softmax_of(candidate) for candidate in pool], dtype=np.int64)
        shares = np.zeros(len(pool))
        for softmax in range(len(self.groups_apart) + 1):
            members = softmax_of == softmax
            shares[members] = self._shares(values[members])
        return shares

    def _softmax_of(self, candidate: PooledCandidate) -> int:
        """The place of the first group judged apart that holds `candidate`, or `len(groups_apart)` for the rest."""
        return next(
            (place for place, group in enumerate(self.groups_apart) if group in candidate.groups),
            len(self.groups_apart),
        )

    def _shares(self, values: np.ndarray) -> np.ndarray:
        """The softmax of `values` over `self.temperature`; non-finite values mark candidates the judge couldn't
        answer for, placed `1.0 * temperature` below the group's lowest finite value so unanswered candidates stay
        1.0 scaled logit below the worst answered candidate at every `temperature` (exact `min - 1.0` at `tau=1`)."""
        if values.size == 0:
            return np.zeros(0, dtype=np.float64)
        unanswered = ~np.isfinite(values)
        if unanswered.all():
            return np.zeros(values.size, dtype=np.float64)
        floor = float(values[~unanswered].min()) - self.temperature
        filled = np.where(unanswered, floor, values)
        weights = np.exp((filled - float(filled.max())) / self.temperature)
        return weights / float(weights.sum())


class RankerOrderer(ScoreOrderer):

    def __init__(self, pool_ranker: BasePoolRanker):
        self.pool_ranker = pool_ranker

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        return self.pool_ranker.scores(pool)


class LibraryScoreOrderer(ScoreOrderer):

    def score(self, candidate: PooledCandidate) -> float:
        return candidate.library_score or 0.0


class NaturalLikenessOrderer(ScoreOrderer):

    def __init__(self, order: ScoreOrderer, weight: float, groups: Collection[PoolGroupName] = ()):
        self.order = order
        self.weight = weight
        self.groups = frozenset(groups)

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        return [
            score + self.weight * (candidate.natural_likeness or 0.0)
            if not self.groups or candidate.groups & self.groups
            else score
            for candidate, score in zip(pool, self.order.scores(pool), strict=True)
        ]


class FragmentShareOrderer(ScoreOrderer):

    def __init__(self, order: ScoreOrderer, config: FragmentShareConfig):
        self.order = order
        self.config = config

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        scores = list(self.order.scores(pool))
        groups = frozenset(self.config.groups)
        judged = [
            position
            for position, candidate in enumerate(pool)
            if candidate.fragment_explanation is not None and (not groups or candidate.groups & groups)
        ]
        if not judged:
            return scores
        explained = np.array([pool[position].fragment_explanation for position in judged], dtype=np.float64)
        if self.config.term == "plain":
            shares = explained
        else:
            shares = np.exp((explained - explained.max()) / self.config.temperature)
            shares /= shares.sum()
        for position, share in zip(judged, shares, strict=True):
            scores[position] += self.config.weight * float(share)
        return scores


class NaturalLikenessScoreOrderer(ScoreOrderer):

    def score(self, candidate: PooledCandidate) -> float:
        return candidate.natural_likeness if candidate.natural_likeness is not None else float("-inf")


class DocumentationScoreOrderer(ScoreOrderer):

    def score(self, candidate: PooledCandidate) -> float:
        return candidate.documentation or 0.0


class AnalogScoreOrderer(ScoreOrderer):
    """The analog evidence alone."""

    def score(self, candidate: PooledCandidate) -> float:
        return candidate.analog_score or 0.0


class FingerprintScoreOrderer(ScoreOrderer):

    def score(self, candidate: PooledCandidate) -> float:
        return candidate.fingerprint_score or 0.0


class ConfidentLibraryOrderer(ScoreOrderer):
    """A candidate whose own reference spectra match the molecule's at least as well as `library_confidence` goes     first, by that match."""

    # Above any score of the rest.
    LEAD = 1000.0

    def __init__(self, library_confidence: float, rest: ScoreOrderer | None = None):
        self.library_confidence = library_confidence
        self.rest = rest or AnalogScoreOrderer()

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        return [
            self.LEAD + candidate.library_score
            if (candidate.library_score or 0.0) >= self.library_confidence
            else rest_score
            for candidate, rest_score in zip(pool, self.rest.scores(pool), strict=True)
        ]


class AnalogAndFingerprintOrderer(ScoreOrderer):
    """The sum of the analog evidence and the fingerprint similarity: two scores of a candidate that need no spectrum
    of it, each between 0 and 1."""

    def score(self, candidate: PooledCandidate) -> float:
        return (candidate.analog_score or 0.0) + (candidate.fingerprint_score or 0.0)


class TowerScoreOrderer(ScoreOrderer):

    def score(self, candidate: PooledCandidate) -> float:
        return candidate.tower_score or 0.0


class AnalogAndTowersOrderer(ScoreOrderer):

    def __init__(self, tower_weight: float):
        self.tower_weight = tower_weight

    def score(self, candidate: PooledCandidate) -> float:
        return (candidate.analog_score or 0.0) + self.tower_weight * (candidate.tower_score or 0.0)


class StandardizedSumOrderer(ScoreOrderer):
    """The sum of the analog evidence and the fingerprint similarity, each first put on a common scale within the
    pool: its mean over the pool's candidates subtracted, and divided by its spread. The two then weigh the same
    however wide each one's raw values run.

    Example: analog evidences 0.2, 0.4, 0.6 become -1.22, 0, 1.22, and fingerprint similarities 0.10, 0.11, 0.12
    become -1.22, 0, 1.22 too, though the second set is twenty times narrower.
    """

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        analog = self._standardized([candidate.analog_score or 0.0 for candidate in pool])
        fingerprint = self._standardized([candidate.fingerprint_score or 0.0 for candidate in pool])
        return (analog + fingerprint).tolist()

    @staticmethod
    def _standardized(values: Sequence[float]) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        spread = array.std() if len(array) else 0.0
        return (array - array.mean()) / spread if spread > 0 else np.zeros(len(array))


class MassErrorOrderer(ScoreOrderer):

    def score(self, candidate: PooledCandidate) -> float:
        return 0.0


class LargerScoreOrderer(ScoreOrderer):
    """The larger of the two scores: a candidate whose own spectra match keeps that match, and one without spectra
    is carried by its analogs. Example: library 0.9 and analog 0.4 give 0.9; no library score and analog 0.6 give 0.6.
    """

    def score(self, candidate: PooledCandidate) -> float:
        return max(candidate.library_score or 0.0, candidate.analog_score or 0.0)


def is_only_written_candidate(candidate: PooledCandidate) -> bool:
    """True iff `candidate` belongs exclusively to `WRITTEN` (absent from `DATABASE`, `PUBCHEM`, `EDITS`, etc.)."""
    return candidate.groups == frozenset({PoolGroupName.WRITTEN})


class ExcludeOnlyWrittenOrderer(BasePoolOrderer):

    def __init__(self, order: BasePoolOrderer):
        self.order = order

    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        pure = [candidate for candidate in pool if not is_only_written_candidate(candidate)]
        return self.order.ordered(pure)
