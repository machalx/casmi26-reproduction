import logging
import math
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from src.candidates.datamodels import (
    Candidate,
    MassEvidence,
    PoolContext,
    PooledCandidate,
    RankedCandidate,
    RankedList,
    ReferenceReadings,
    ScoredFormula,
    StageContext,
)
from src.candidates.formula_softmax import softmax
from src.decoder.datamodels import FormulaHypothesis
from src.forward.datamodels import PeakEvidence


class BaseCandidateGenerator(ABC):

    @abstractmethod
    def generate(self, evidence: MassEvidence) -> list[Candidate]:
        """Candidates for the molecule of `evidence`, best first. Never sees its true structure."""

    def log_summary(self) -> None:  # noqa: B027 - a hook most generators leave empty
        """Log what the generator did over the run, once its molecules are ranked. Most have nothing to say."""


class BaseCandidateGeneratorFactory(ABC):

    @abstractmethod
    def generator(self, context: PoolContext) -> BaseCandidateGenerator:
        """The group's generator over the run's candidate database."""


class BaseCandidateRule(ABC):

    # The rule as the reports name it: "H11 the adduct's atoms exist".
    name: str

    @abstractmethod
    def rejects(self, smiles: str, evidence: MassEvidence) -> bool:
        """Whether the structure `smiles` can't be the molecule of `evidence`."""


class BasePoolOrderer(ABC):

    @abstractmethod
    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        """`pool` best first, each candidate with the score it was ordered by. Ties go to the smaller mass error, then
        to the SMILES, so the order is deterministic."""

    def start_run(self) -> None:  # noqa: B027 - a hook most orderers leave empty
        """Forget what it counted over a run before; an orderer that counts nothing has nothing to forget."""

    def log_summary(self) -> None:  # noqa: B027 - a hook most orderers leave empty
        pass

    def counted(self) -> Mapping[str, int]:
        return {}


class BasePoolRanker(ABC):

    @abstractmethod
    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        """One score for each candidate of `pool`, higher for a likelier true structure."""


class BasePoolScorer(ABC):

    @abstractmethod
    def scores(self, pool: Sequence[PooledCandidate], peak_evidence: PeakEvidence) -> list[float]:
        """One number a candidate, the evidence's structures being `pool`'s in its order."""


class BaseFormulaSelector(ABC):

    @abstractmethod
    def formulas(self, evidence: MassEvidence) -> list[FormulaHypothesis]:
        """The formula hypotheses for the molecule of `evidence`, the likeliest first. Never sees its true structure."""

    def ranked_formulas(self, evidence: MassEvidence) -> list[tuple[FormulaHypothesis, float]]:
        return [(formula, math.nan) for formula in self.formulas(evidence)]

    def log_summary(self) -> None:  # noqa: B027 - a hook most selectors leave empty
        """Log what the selector did over the run, once its molecules are ranked. Most have nothing to say."""


class BaseScoredFormulaSelector(BaseFormulaSelector):

    @abstractmethod
    def scored_formulas(self, evidence: MassEvidence) -> list[ScoredFormula]:
        """The formulas of `formulas`, in its order, each with its score and its structures."""

    def formulas(self, evidence: MassEvidence) -> list[FormulaHypothesis]:
        return [scored.formula for scored in self.scored_formulas(evidence)]


class BaseFormulaRanker(ABC):

    @abstractmethod
    def scores(self, features: np.ndarray) -> np.ndarray:
        """One score a row of `features` (one column a `FORMULA_FEATURES`)."""

    def probabilities(self, scores: np.ndarray) -> np.ndarray:
        """The candidates' chances from their scores: the plain softmax, unless the ranker was calibrated."""
        return softmax(scores)


class BaseFormulaSelectorFactory(ABC):

    @abstractmethod
    def selector(self, context: PoolContext) -> BaseFormulaSelector:
        """The formula selector over the run's candidate database."""


class BaseFormulaPrior(ABC):

    @abstractmethod
    def structure_counts(self, formulas: np.ndarray) -> np.ndarray:
        """For each of `formulas` (neutral formula vectors, one a row), how many known structures have it."""


logger = logging.getLogger(__name__)


# changed, and the three ways its answer is refused and the ranking kept as it was.
STAGE_MOLECULES = "molecules"
STAGE_CHANGED = "changed"
STAGE_RAISED = "raised"
STAGE_MOVED_PROTECTED = "moved a protected place"
STAGE_LOST_OR_DOUBLED = "lost or doubled a candidate"


class BaseListEngine(ABC):

    @abstractmethod
    def ranked(self, evidence: MassEvidence, pool: Sequence[PooledCandidate]) -> RankedList:
        """The list for the molecule of `evidence`, from `pool`, its candidates that the ranking can hold."""

    def start_run(self) -> None:  # noqa: B027 - a hook an engine that counts nothing leaves empty
        """Forget what it counted over a run before."""

    def log_summary(self) -> None:  # noqa: B027 - a hook an engine that counts nothing leaves empty
        """Log what it counted over the run."""

    @property
    def name(self) -> str:
        """What a replay's counts and `--without` call it: the name of the list it makes."""
        return type(self).__name__

    def counted(self) -> Mapping[str, int]:
        """What it counted over the run so far, by event; empty for an engine that counts nothing."""
        return {}


class BaseListFuser(ABC):

    @property
    @abstractmethod
    def reads(self) -> tuple[str, ...]:
        """The names of the lists it merges: the regime hands it these and keeps its list in their place."""

    @abstractmethod
    def fused(self, lists: Mapping[str, RankedList], evidence: MassEvidence) -> RankedList:
        """One list made of the lists `reads` names, out of `lists`."""

    def start_run(self) -> None:  # noqa: B027 - a hook a fuser that counts nothing leaves empty
        """Forget what it counted over a run before."""

    def log_summary(self) -> None:  # noqa: B027 - a hook a fuser that counts nothing leaves empty
        """Log what it counted over the run (how often each gate fired)."""

    @property
    def name(self) -> str:
        """What a replay's counts and `--without` call it: `merge`, `fusion`."""
        return type(self).__name__

    def counted(self) -> Mapping[str, int]:
        """What it counted over the run so far, by event (how often each gate fired); empty for a fuser that counts
        nothing."""
        return {}


class BaseRankingStage(ABC):

    def __init__(self, name: str, protected_places: int = 0):
        # How the run's summary names it: `documentation-rerank`.
        self.name = name
        self.protected_places = protected_places
        self.counts: Counter[str] = Counter()

    def applied(self, ranking: RankedList, context: StageContext) -> RankedList:
        """`ranking` with the rule applied; `ranking` itself when the rule raises or breaks a check."""
        self.counts[STAGE_MOLECULES] += 1
        try:
            staged = self._staged(ranking, context)
        except Exception:
            self.counts[STAGE_RAISED] += 1
            logger.exception(
                "The stage %s failed on molecule %s: its ranking stays as it was",
                self.name,
                context.evidence.molecule_id,
            )
            return ranking
        problem = self._broken(ranking, staged)
        if problem is not None:
            self.counts[problem] += 1
            logger.warning(
                "The stage %s %s on molecule %s: its ranking stays as it was",
                self.name,
                problem,
                context.evidence.molecule_id,
            )
            return ranking
        if [candidate.identity for candidate in staged.in_order] != [
            candidate.identity for candidate in ranking.in_order
        ]:
            self.counts[STAGE_CHANGED] += 1
        return staged

    @abstractmethod
    def _staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        """`ranking` with the rule applied. May add candidates; may not drop or double one."""

    def _broken(self, before: RankedList, after: RankedList) -> str | None:
        """Which check `after` breaks, or None."""
        protected = self.protected_places
        if [c.identity for c in after.candidates[:protected]] != [c.identity for c in before.candidates[:protected]]:
            return STAGE_MOVED_PROTECTED
        if _lost_or_doubled(before.in_order, after.in_order):
            return STAGE_LOST_OR_DOUBLED
        return None

    def log_summary(self) -> None:
        """Log what the stage did over the run."""
        if not self.counts[STAGE_MOLECULES]:
            return
        logger.info(
            "The stage %s: %d of %d molecules changed; refused %d times (%s)",
            self.name,
            self.counts[STAGE_CHANGED],
            self.counts[STAGE_MOLECULES],
            sum(self.counts[problem] for problem in (STAGE_RAISED, STAGE_MOVED_PROTECTED, STAGE_LOST_OR_DOUBLED)),
            ", ".join(
                f"{self.counts[problem]} {problem}"
                for problem in (STAGE_RAISED, STAGE_MOVED_PROTECTED, STAGE_LOST_OR_DOUBLED)
            ),
        )


def _lost_or_doubled(before: Sequence[RankedCandidate], after: Sequence[RankedCandidate]) -> bool:
    """Whether a candidate of `before` is missing from `after`, or `after` holds one more often than `before` held
    it (once, for a candidate the stage added)."""
    held = Counter(candidate.identity for candidate in before)
    now = Counter(candidate.identity for candidate in after)
    return any(now[identity] < count for identity, count in held.items()) or any(
        count > max(held[identity], 1) for identity, count in now.items()
    )


class BaseSetStage(ABC):

    @abstractmethod
    def applied(self, rankings: Mapping[str, RankedList]) -> dict[str, RankedList]:
        """The rankings, by molecule id, with the rule applied."""


class BaseReferenceEvidenceScorer(ABC):

    @abstractmethod
    def evidence(self, readings: Sequence[ReferenceReadings]) -> list[float]:
        """Each candidate's log-odds of being the true structure against "none of them is": one molecule's
        candidates with references, as `ReferenceReader.readings` gives them. A candidate without references has
        none, so it is not among `readings`."""

    @abstractmethod
    def leader_probability(self, readings: Sequence[ReferenceReadings]) -> float | None:
        """The probability that the candidate the evidence puts first is the true structure; None without a
        candidate."""
