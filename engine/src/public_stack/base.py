
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from src.public_stack.datamodels import (
    RANKING_DEPTH,
    AnalogOrder,
    BonusCandidate,
    ChannelList,
    EngineCandidateListing,
    EngineCandidates,
    ForwardBlockResult,
    ForwardRequest,
    ForwardRun,
    FragmentListScores,
    FragmentQuerySpectrum,
    JudgedCandidates,
    LayerBudget,
    LayerReport,
    LayerStatus,
    MainEngineListing,
    MainList,
    MoleculeLogits,
    NeuralScore,
    PinnedListInputs,
    QuerySpectrum,
    RefillCandidate,
    RunnerSpectrum,
    ScorerReadiness,
    ScoringQuery,
    SecondEngineMolecule,
    SecondEngineQuery,
    SecondList,
    SecondPassListing,
    TierListing,
    WindowRows,
)
from src.public_stack.layer_deadline import LayerDeadline
from src.public_stack.session_clock import BaseSessionClock

logger = logging.getLogger(__name__)

# Each molecule's structures as SMILES, best first, by molecule id: what a layer is given and what it gives.
LayerRankings = dict[str, tuple[str, ...]]


class BaseRankingLayer(ABC):
    """One layer of the public stack: every molecule's ranking in, every molecule's ranking out."""

    def __init__(
        self,
        name: str,
        clock: BaseSessionClock,
        budget: LayerBudget | None = None,
        protected_places: int = 0,
        enabled: bool = True,
    ):
        # How a run's reports and `public-stack parity` name it: `adduct-pattern-prior`.
        self.name = name
        self.clock = clock
        self.budget = budget or LayerBudget()
        self.protected_places = protected_places
        self.enabled = enabled

    def applied(self, rankings: Mapping[str, Sequence[str]]) -> tuple[LayerRankings, LayerReport]:
        """The rankings with the layer applied, and what it did; the rankings as given when it is off, past its
        guard, raises or fails a check."""
        given = {molecule_id: tuple(ranking) for molecule_id, ranking in rankings.items()}
        if not self.enabled:
            return given, LayerReport(layer=self.name, status=LayerStatus.OFF)
        guard = self.budget.session_seconds
        if guard is not None and self.clock.seconds() > guard:
            logger.warning("The layer %s is past its session guard of %.0f s: the rankings stay", self.name, guard)
            return given, LayerReport(layer=self.name, status=LayerStatus.KEPT_BY_GUARD)
        started = time.monotonic()
        counts: dict[str, float] = {}
        try:
            layered = {molecule_id: tuple(ranking) for molecule_id, ranking in self._layered(given, counts).items()}
        except Exception as error:
            logger.exception("The layer %s raised: every molecule keeps its ranking", self.name)
            return given, self._kept(LayerStatus.KEPT_AFTER_ERROR, f"{type(error).__name__}: {error}", started, counts)
        problem = self._problem(given, layered) or self._own_problem(given, layered)
        if problem is not None:
            logger.warning("The layer %s failed a check (%s): every molecule keeps its ranking", self.name, problem)
            return given, self._kept(LayerStatus.KEPT_AFTER_CHECK, problem, started, counts)
        report = LayerReport(
            layer=self.name,
            status=LayerStatus.APPLIED,
            changed=sum(layered[molecule_id] != ranking for molecule_id, ranking in given.items()),
            first_place_changed=sum(layered[molecule_id][:1] != ranking[:1] for molecule_id, ranking in given.items()),
            seconds=time.monotonic() - started,
            budget_bound=bool(counts.pop(BUDGET_BOUND, 0)),
            counts=counts,
        )
        return layered, report

    @abstractmethod
    def _layered(self, rankings: LayerRankings, counts: dict[str, float]) -> Mapping[str, Sequence[str]]:
        """Every molecule's new ranking. `counts` is the layer's own tally for its report; a layer whose budget ran
        out before its last molecule sets `counts[BUDGET_BOUND]`."""

    def _own_problem(self, before: LayerRankings, after: LayerRankings) -> str | None:
        """A check of the layer's own that `after` breaks, in words, or None."""
        return None

    def _problem(self, before: LayerRankings, after: LayerRankings) -> str | None:
        if list(after) != list(before):
            return "the molecules are not the ones given, in their order"
        for molecule_id, ranking in after.items():
            if not 1 <= len(ranking) <= RANKING_DEPTH:
                return f"molecule {molecule_id} has {len(ranking)} structures"
            if any(not isinstance(smiles, str) or not smiles.strip() for smiles in ranking):
                return f"molecule {molecule_id} has an empty structure"
            if len(set(ranking)) != len(ranking):
                return f"molecule {molecule_id} repeats a structure"
            protected = self.protected_places
            if ranking[:protected] != before[molecule_id][:protected]:
                return f"molecule {molecule_id} moved one of its first {protected} places"
        return None

    def _kept(self, status: LayerStatus, problem: str, started: float, counts: dict[str, float]) -> LayerReport:
        counts.pop(BUDGET_BOUND, None)
        return LayerReport(
            layer=self.name, status=status, problem=problem, seconds=time.monotonic() - started, counts=counts
        )


class OffLayer(BaseRankingLayer):

    def __init__(self, name: str, clock: BaseSessionClock):
        super().__init__(name, clock, enabled=False)

    def _layered(self, rankings: LayerRankings, counts: dict[str, float]) -> Mapping[str, Sequence[str]]:
        raise RuntimeError(f"the layer {self.name} is cut and never runs")


class BaseAdductPatternScorer(ABC):
    """The learned part of the adduct-pattern prior: how well a candidate's structure explains the adducts a
    molecule was seen with.

    Example: a molecule seen as `[M+H]+` and `[M+Na]+` and never as `[M-H]-`: a candidate with a basic amine and no
    acid explains that pattern better than one with a carboxylic acid, and gets the higher log-likelihood."""

    def made_ready(self, deadline: LayerDeadline) -> ScorerReadiness:
        """Whatever the scorer does once a layer's run, inside the layer's seconds (a fit at run time), and what it
        reports. A scorer that is ready when built has nothing to do."""
        return ScorerReadiness()

    @abstractmethod
    def log_likelihoods(self, candidates: Sequence[str], adducts_seen: frozenset[str]) -> list[float | None]:
        """One value a candidate, in order: the log-likelihood of the pattern (which of the scorer's adducts are in
        `adducts_seen` and which are not) under the candidate; None for a candidate the scorer cannot read."""


class BaseLeaderEvidence(ABC):
    """How strongly a structure belongs to a molecule, for one structure a molecule: the evidence that decides
    which of several molecules led by one structure keeps it.

    Example: by reference spectra, molecule m_a has 0.95 for a structure and m_b 0.70: m_a owns it."""

    @abstractmethod
    def evidence(self, molecule_id: str, structure_key: str) -> float | None:
        """The evidence that `molecule_id` is the structure of `structure_key`; None when there is none to read."""


class BaseLeaderMarginScorer(ABC):
    """The learned part of one structure a molecule: the fingerprint networks' say on a molecule's first     candidates, asked when reference spectra cannot decide a shared leader."""

    @abstractmethod
    def margins(
        self, requested: Mapping[str, Sequence[str]], rankings: Mapping[str, Sequence[str]], seconds: float
    ) -> Mapping[str, Mapping[str, float]]:
        """For each molecule of `requested`, the margin of each requested SMILES. `rankings` holds each requested
        molecule's whole ranking, which is scored beside the pool; `seconds` is what the scorer may spend. A
        molecule or a SMILES it cannot score is left out. It may raise: the layer then decides without it."""


class BaseLikenessScorer(ABC):
    """The learned part of the natural-product likeness: the probability that a structure is a natural product, and
    whether a natural-product table lists it.

    Example: a flavonoid glycoside 0.99 and listed; a sulfonamide with a trifluoromethyl group 0.01 and not."""

    def made_ready(self, deadline: LayerDeadline) -> ScorerReadiness:
        """As `BaseAdductPatternScorer.made_ready`. A scorer whose gate fails is not trusted, and the layer leaves
        every ranking as it was."""
        return ScorerReadiness()

    @abstractmethod
    def probabilities(self, structures: Sequence[str], deadline: LayerDeadline | None = None) -> list[float | None]:
        """One probability a SMILES, in order; None for one the scorer cannot read. With a deadline, the scorer
        looks at it as it reads each structure."""

    @abstractmethod
    def listed(self, smiles: str) -> bool:
        """Whether a natural-product table lists the structure."""


class BaseFamilyScorer(ABC):
    """The learned part of the family prior: how much likelier a structure's biosynthetic family is among the
    organizer's examples than among natural products at large, as a logarithm.

    Example: an alkaloid 0.67 (alkaloids are twice as common among the examples), a terpenoid -0.61."""

    def made_ready(self, deadline: LayerDeadline) -> ScorerReadiness:
        """As `BaseLikenessScorer.made_ready`."""
        return ScorerReadiness()

    @abstractmethod
    def family_scores(self, structures: Sequence[str], deadline: LayerDeadline | None = None) -> list[float | None]:
        """One score a SMILES, in order; None for one the scorer cannot read."""


# The key of a layer's counts that says its own budget ended before its last molecule.
BUDGET_BOUND = "budget bound"


class BaseSpectrumStructureScorer(ABC):

    @abstractmethod
    def scores(self, queries: Sequence[ScoringQuery]) -> list[tuple[NeuralScore, ...]]:
        """For each query, a score a structure, in the query's order. A molecule the scorer cannot judge (no usable
        spectrum, a structure it cannot read) gets an unscored zero on every structure. Raises when it cannot run
        at all: their run then stops, or goes on with the other scorer alone."""


class BaseFingerprintLogitNetwork(ABC):
    """Reads a molecule's spectra and predicts its fingerprint: a logit for each selected bit, which a candidate is     then fitted to by the sum over its set bits."""

    @property
    @abstractmethod
    def bit_count(self) -> int:
        """How many selected bits a row of logits has."""

    @abstractmethod
    def molecule_logits(self, spectra: Sequence[QuerySpectrum]) -> MoleculeLogits | None:
        """The logits of the molecule whose spectra these are, in the file's order; None without a spectrum. The
        caller decides how many of a molecule's spectra are read (their channel: the first 16). It may raise: a
        caller of theirs then leaves the molecule out."""


class BaseQueryBitLogits(ABC):

    @property
    @abstractmethod
    def bit_count(self) -> int:
        """How many selected bits a row of logits has."""

    @abstractmethod
    def bit_logits(self, query: SecondEngineQuery) -> np.ndarray | None:
        """The molecule's logits, float32; None when none of its spectra can be read. It may raise: the second
        engine then has no list for any molecule, as theirs."""


class BaseSecondListScorer(ABC):

    def made_ready(self) -> ScorerReadiness:
        """Whatever the scorer does once a run (their bags are fitted at run time), and what it reports. A scorer
        that is ready when built has nothing to do."""
        return ScorerReadiness()

    @abstractmethod
    def scores(self, molecule: SecondEngineMolecule) -> np.ndarray:
        """One score a candidate of `molecule`, in the candidates' order, float64; the higher the better. The
        molecule has at least one candidate."""


class BaseWindowGenerator(ABC):

    @abstractmethod
    def rows(self, neutral_mass: float) -> WindowRows:
        """The window's rows in the table's order; no row when the window is empty."""


# --- what the layers from the bonuses to the external libraries read of the run before them --------------------


class BaseListEvidence(ABC):
    """What the pinned pipeline and the consensus left for the layers after them, read a molecule at a time."""

    @abstractmethod
    def molecule_ids(self) -> Sequence[str]:
        """The molecules that have listed candidates, in the order the evidence first names them."""

    @abstractmethod
    def library_match(self, molecule_id: str) -> float | None:
        """The pinned pipeline's best library match of the molecule (their `library_max`): the largest over its
        evidence rows, or None for a molecule without one."""

    @abstractmethod
    def listed_candidates(self, molecule_id: str) -> Sequence[BonusCandidate]:
        """The pinned pipeline's list for the molecule, in the evidence's order (by pinned place); empty when the
        evidence has none."""

    @abstractmethod
    def outside_candidates(self, molecule_id: str) -> Sequence[RefillCandidate]:
        """The structures the pinned pipeline left out of the molecule's list, in the evidence's order."""

    @abstractmethod
    def control_ranking(self, molecule_id: str) -> tuple[str, ...]:
        """The consensus ranking the fragment check was run on (their `V2`: the neural weight 0.50 on places 2 to
        25)."""

    @abstractmethod
    def consensus_ranking(self, molecule_id: str) -> tuple[str, ...]:
        """The consensus ranking the run chose (their `CUSTOM`: the neural weight 0.75 on places 2 to 25)."""

    @abstractmethod
    def first_neutral_mass(self, molecule_id: str) -> float | None:
        """The neutral mass the pinned pipeline read from the molecule's first spectrum (the column `nm` of their
        `effective_query_spectra.parquet`), or None."""


# --- what the virtual tier's layer reads -----------------------------------------------------------------------


class BaseTierListEngine(ABC):

    @abstractmethod
    def lists(
        self, spectra: Mapping[str, Sequence[QuerySpectrum]], rankings: Mapping[str, Sequence[str]], seconds: float
    ) -> TierListing:
        """The list of each molecule of `spectra` (the test's molecules, in the file's order, each with its spectra
        in the file's order) that could be made within `seconds`. `rankings` are the rankings the layer was given.
        A molecule without a neutral mass, without logits, whose list raised or that the budget did not reach has
        no list. It may raise: the layer then keeps every ranking."""


class BaseEarlierRankings(ABC):

    @abstractmethod
    def before_external_libraries(self) -> Mapping[str, Sequence[str]] | None:
        """Every molecule's ranking as the external libraries' layer was given it; None when that layer never
        started (their file is written as it starts, whatever it then does)."""

    @abstractmethod
    def before_one_structure(self) -> Mapping[str, Sequence[str]] | None:
        """Every molecule's ranking as one structure a molecule was given it, when that layer changed a ranking;
        None when it changed none or did not run (their file is written only with a change)."""


# --- the whole run of their pipeline -------------------------------------------------------------------------


class BasePinnedInputs(ABC):

    @abstractmethod
    def inputs(self, molecule_ids: Sequence[str], spectra: Mapping[str, Sequence[QuerySpectrum]]) -> PinnedListInputs:
        """The merge's inputs. `molecule_ids` are the answer's molecules in the sample file's order, `spectra` the
        test spectra the pinned pipeline reads, each with its neutral mass: its molecules are the processed ones."""


# --- the forward models and the fragment re-ranker -------------------------------------------------------------


class BaseForwardScorer(ABC):

    @abstractmethod
    def scored(self, requests: Sequence[ForwardRequest]) -> ForwardRun:
        """Each requested molecule's score of each of its candidates, the requests read in their order (the first
        matter most: a budget ends the run), with how the run ended. Which molecules have an entry is the scorer's
        to say: their runners give every molecule they were sent one, all None where they did not reach it. It
        may raise: the block then reads it as a failed stage."""


class BaseForwardBlock(ABC):
    """The forward models' block of their pinned pipeline: from the three engines' lists and the test's rows to what the
    merge reads (`ForwardBlockResult`). Their runners (`ForwardModelBlock`), or the block cut for time
    (`CutForwardBlock`)."""

    @abstractmethod
    def forwarded(
        self,
        main: Mapping[str, MainList],
        channel: Mapping[str, ChannelList],
        second: Mapping[str, SecondList],
        spectra: Mapping[str, Sequence[RunnerSpectrum]],
    ) -> ForwardBlockResult:
        """The block's result. `main` holds each molecule's main list of 60 in the test file's order; `spectra`
        each molecule's rows in the file's order."""


class BaseFragmentListScorer(ABC):

    @abstractmethod
    def scores(self, spectra: Sequence[FragmentQuerySpectrum], structures: Sequence[str]) -> FragmentListScores:
        """One score a structure of `structures`, in order, nan where there is none. May raise: the layer then
        leaves the molecule's ranking as it is."""


# --- the main engine -------------------------------------------------------------------------------------------


class MainEngineFailure(RuntimeError):
    """The main engine raised on a molecule of the pinned pipeline's run. Their notebook counts such molecules and
    stops at its check of the fill (`n_err == 0`), so the run makes no answer; ours stops here."""


class BaseMainListEngine(ABC):

    @abstractmethod
    def main_lists(self, spectra: Mapping[str, Sequence[QuerySpectrum]]) -> MainEngineListing:
        """The main list of each molecule of `spectra` (the run's molecules in the test file's order, each with its
        spectra in the file's order); an empty one for a molecule the engine has nothing for. Raises
        `MainEngineFailure` when the engine raised on a molecule."""

    @abstractmethod
    def second_pass(
        self, spectra: Mapping[str, Sequence[QuerySpectrum]], whole_test: bool, seconds: float | None = None
    ) -> SecondPassListing:
        """The second pass's rows of each molecule of `spectra`. `whole_test` says whether these are all the test's
        molecules; `seconds` is what the pass may spend: past it the pass is stopped and `TimeoutError` raised. A
        molecule the engine raised on has no rows and is counted."""


class BaseMainCandidateGenerator(ABC):

    @abstractmethod
    def candidates(
        self,
        spectra: Mapping[str, Sequence[QuerySpectrum]],
        analog_order: AnalogOrder = AnalogOrder.BY_SIMILARITY,
        seconds: float | None = None,
    ) -> EngineCandidateListing:
        """The candidates of each molecule of `spectra`, in its order. A molecule the engine raised on has none and
        carries the error. Raises `TimeoutError` past `seconds`, and when the engine cannot be set up at all."""


class BaseMainCandidateScorer(ABC):

    @abstractmethod
    def scores(self, spectra: Sequence[QuerySpectrum], candidates: EngineCandidates) -> Sequence[float]:
        """A score a candidate, in the candidates' order."""


class BaseEngineProcess(ABC):
    """Runs the loaded engine's driver to its end in a process of its own."""

    @abstractmethod
    def run(self, arguments: Sequence[str], working_folder: Path, log_file: Path, seconds: float | None = None) -> None:
        """Runs the driver with `arguments` in `working_folder`, its output in `log_file`. Raises `TimeoutError`
        when it has not ended after `seconds` (it is stopped), `RuntimeError` when it ended with an error."""


class BaseSecondPassRows(ABC):

    @abstractmethod
    def rows(self, seconds: float) -> SecondPassListing:
        """The second pass's rows of the run's molecules. Raises `TimeoutError` when they cannot be had within
        `seconds`, and any other error when the pass failed as a whole: the layer then keeps every ranking."""


# --- Run O: our judges over another engine's candidates -----------------------------------------------------------


class BaseCandidateJudges(ABC):

    @abstractmethod
    def judged(self, molecule_id: str, smiles: Sequence[str]) -> JudgedCandidates:
        """`smiles` as candidates of the molecule's pool, one a structure in order; a structure our judges cannot
        read is a candidate without values (every column missing). It may raise: the engine then reads it as the
        scorer failing on the molecule."""
