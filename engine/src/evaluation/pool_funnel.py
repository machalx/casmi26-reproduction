
import math
import multiprocessing
from collections import Counter
from collections.abc import Mapping, Sequence
from enum import StrEnum

import numpy as np
from pydantic import Field

from src.candidates.base import BasePoolOrderer
from src.candidates.candidate_union import submitted_candidates
from src.candidates.datamodels import Candidate, OrderTerm, PoolGroupName
from src.candidates.stage_recorder import GROUP_LISTS, STRUCTURE_WATCH, is_list_stage
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.formula import smiles_formula
from src.common.datamodels import FrozenModel
from src.evaluation.repository.kept_pool_repository import KeptMolecule, KeptPools
from src.evaluation.submission import TOP_K
from src.evaluation.tuning_exam import TEST_MAKE_UP

# The groups whose copies of a split's true structures are dropped from the ranking where the split says no database
# holds them, as the pipeline drops them (`RetrievalPipeline._ranked_smiles`).
MASKED_GROUPS = frozenset({PoolGroupName.PUBCHEM, PoolGroupName.DOCUMENTED, PoolGroupName.CATALOG_FINGERPRINT})
# The bands a rank is read in: the largest rank of each, and its name.
BANDS = ((1, "first"), (5, "2 to 5"), (25, "6 to 25"), (100, "26 to 100"), (300, "101 to 300"))
BEYOND_300, NOT_RANKED = "beyond 300", "not ranked"
BAND_NAMES = (*(name for _, name in BANDS), BEYOND_300, NOT_RANKED)
DATABASE_ROUTE = PoolGroupName.DATABASE.value

AUTO_ANSWER = "auto"
# The group whose stages a source's structures go through first.
SOURCE_GROUPS = {
    "library": DATABASE_ROUTE,
    "database": DATABASE_ROUTE,
    "pubchem": "pubchem",
    "documented": "documented",
}


class Outcome(StrEnum):

    NO_SOURCE = "no source, never made"
    IN_SOURCE_NEVER_PROPOSED = "in a source, never proposed"
    PROPOSED_THEN_CUT = "proposed, then cut"
    REJECTED_BY_A_RULE = "rejected by a rule"
    # A run without a trace can't tell the four above apart.
    OUTSIDE_THE_POOL = "outside the pool"
    IN_THE_PADDING_ONLY = "in the padding only"
    LEFT_OUT_OF_THE_RANKING = "left out of the ranking"
    BEYOND_THE_FIRST_25 = "beyond the first 25"
    IN_THE_FIRST_25 = "in the first 25"


OUTSIDE_OUTCOMES = (
    Outcome.NO_SOURCE,
    Outcome.IN_SOURCE_NEVER_PROPOSED,
    Outcome.PROPOSED_THEN_CUT,
    Outcome.REJECTED_BY_A_RULE,
    Outcome.OUTSIDE_THE_POOL,
    Outcome.IN_THE_PADDING_ONLY,
)


class MoleculeFunnel(FrozenModel):
    """One molecule's row of the funnel."""

    molecule_id: str
    true_smiles: str
    true_connectivity_key: str | None
    # The pool holds a candidate under the true structure key.
    in_pool_by_structure_key: bool
    # The pool holds the true structure by connectivity key, in a copy the split doesn't mask.
    in_pool: bool
    # In the pool by connectivity key only under a tautomer twin's structure key.
    through_twin: bool
    # In the pool only as a copy the split masks (a PubChem copy on a class 3 split): not alive.
    masked_only: bool
    # Among the structures that pad the pool, and not in the pool.
    in_padding_only: bool
    # The groups whose candidate the true structure is in the pool; `database` for the database's.
    route: tuple[str, ...]
    # The rank after each term of the ladder; None when not ranked.
    ranks: dict[str, int | None]
    # The run's own reciprocal rank, when the kept pools hold it.
    stored_reciprocal_rank: float | None
    outcome: Outcome
    # For a molecule outside the pool, in a traced run: the stage that lost it, `group/stage`.
    lost_at: str | None = None
    # In a traced run: the watched identity's place after each stage, `group/stage` (a structure watch) or
    # `group/stage@formula` (another watch); None when the stage's list doesn't hold it.
    stage_places: dict[str, int | None] = Field(default_factory=dict)
    # In a traced run: each source's state (`holds`, `held out`, `absent`, `not read`).
    sources: dict[str, str] = Field(default_factory=dict)
    # In a traced run, for a molecule outside the pool: the reciprocal rank its scored answer gets put into its pool
    # under today's order (`--answer-as`); None otherwise.
    answer_reciprocal_rank: float | None = None
    # The group the answer joined.
    answer_group: str | None = None

    def reciprocal_rank(self, term: str) -> float:
        rank = self.ranks.get(term)
        return 1.0 / rank if rank is not None and rank <= TOP_K else 0.0

    @property
    def final_term(self) -> str:
        return list(self.ranks)[-1]


def band(rank: int | None) -> str:
    if rank is None:
        return NOT_RANKED
    return next((name for limit, name in BANDS if rank <= limit), BEYOND_300)


def absent_connectivity_keys(true_keys: Sequence[str | None], pubchem_holds_solutions: bool) -> frozenset[str]:
    """The keys whose PubChem copies the split masks: every true structure's on a split whose true structures are in
    no database, none otherwise (as `absent_from_pubchem`)."""
    if pubchem_holds_solutions:
        return frozenset()
    return frozenset(key for key in true_keys if key is not None)


class PoolFunnel:

    def __init__(
        self,
        connectivity_keyer: ConnectivityKeyer,
        order_ladder: Sequence[tuple[OrderTerm, BasePoolOrderer]],
        submitted_groups: Sequence[PoolGroupName] | None = None,
        profile_groups: Sequence[PoolGroupName] = (),
        answer_as: str = AUTO_ANSWER,
    ):
        self.connectivity_keyer = connectivity_keyer
        self.order_ladder = tuple(order_ladder)
        self.submitted_groups = submitted_groups
        # The profile's pool groups, in its order: where `auto` puts a lost answer.
        self.profile_groups = tuple(profile_groups)
        self.answer_as = answer_as
        if answer_as not in (AUTO_ANSWER, DATABASE_ROUTE) and PoolGroupName(answer_as) not in self.profile_groups:
            raise ValueError(f"--answer-as {answer_as}: the profile has no such group")

    def answer_group(self, sources: Mapping[str, str]) -> str:
        if self.answer_as != AUTO_ANSWER:
            return self.answer_as
        if sources.get("database") == "holds":
            return DATABASE_ROUTE
        for source in (PoolGroupName.PUBCHEM, PoolGroupName.DOCUMENTED):
            if sources.get(source.value) == "holds" and source in self.profile_groups:
                return source.value
        for group in (PoolGroupName.EDITS, PoolGroupName.WRITTEN):
            if group in self.profile_groups:
                return group.value
        return DATABASE_ROUTE

    def molecule(
        self,
        molecule: KeptMolecule,
        keys: Mapping[str, str | None],
        absent: frozenset[str],
        watches: Sequence[Mapping] = (),
        sources: Mapping[str, str] | None = None,
    ) -> MoleculeFunnel:
        """`molecule`'s row; `keys` holds the connectivity key of the true structure and of every candidate of its
        formula. With a traced run's `watches` (this molecule's stage watches, in the order reported) and `sources`,
        the outcome is told apart outside the pool, with `lost_at`, and a lost answer is put into the pool."""
        true_key = keys.get(molecule.true_smiles)
        truth = (
            frozenset(smiles for smiles, key in keys.items() if key == true_key)
            if true_key is not None
            else frozenset()
        )
        masked = {(c.structure_key, c.smiles) for c in molecule.pool if c.groups & MASKED_GROUPS} if absent else set()
        members = [candidate for candidate in molecule.pool if candidate.smiles in truth]
        alive = [
            candidate
            for candidate in members
            if not (absent and (candidate.structure_key, candidate.smiles) in masked and true_key in absent)
        ]
        in_padding = any(candidate.smiles in truth for candidate in molecule.padding)
        ranks = {
            term.value: self.true_rank(molecule, orderer.ordered(list(molecule.pool)), truth, masked, absent)
            for term, orderer in self.order_ladder
        }
        route = sorted(
            {group.value for c in alive for group in c.groups}
            | ({DATABASE_ROUTE} if any(not c.groups for c in alive) else set())
        )
        final_rank = list(ranks.values())[-1]
        if alive:
            outcome = (
                Outcome.LEFT_OUT_OF_THE_RANKING
                if final_rank is None
                else Outcome.IN_THE_FIRST_25
                if final_rank <= TOP_K
                else Outcome.BEYOND_THE_FIRST_25
            )
        else:
            outcome = Outcome.IN_THE_PADDING_ONLY if in_padding else Outcome.OUTSIDE_THE_POOL
        stage_places = {stage_name(watch["group"], watch["stage"], watch["watch"]): watch["place"] for watch in watches}
        lost_at = None
        answer_reciprocal_rank = answer_group = None
        if sources is not None and not alive:
            outcome, lost_at = traced_outcome(watches, sources, in_padding)
            if molecule.answer is not None:
                answer_group = self.answer_group(sources)
                answer_reciprocal_rank = self._answer_reciprocal_rank(molecule, truth, masked, absent, answer_group)
        return MoleculeFunnel(
            molecule_id=molecule.molecule_id,
            true_smiles=molecule.true_smiles,
            true_connectivity_key=true_key,
            in_pool_by_structure_key=bool(molecule.true_structure_key)
            and any(c.structure_key == molecule.true_structure_key for c in molecule.pool),
            in_pool=bool(alive),
            through_twin=bool(alive) and not any(c.structure_key == molecule.true_structure_key for c in alive),
            masked_only=bool(members) and not alive,
            in_padding_only=in_padding and not alive,
            route=tuple(route),
            ranks=ranks,
            stored_reciprocal_rank=molecule.stored_reciprocal_rank,
            outcome=outcome,
            lost_at=lost_at,
            stage_places=stage_places,
            sources=dict(sources or {}),
            answer_reciprocal_rank=answer_reciprocal_rank,
            answer_group=answer_group,
        )

    def _answer_reciprocal_rank(
        self,
        molecule: KeptMolecule,
        truth: frozenset[str],
        masked: set[tuple[str, str]],
        absent: frozenset[str],
        group: str,
    ) -> float:
        """The reciprocal rank of the scored answer put into the pool as a candidate of `group`, the pool ordered
        again by the profile's orderer (its softmax shares computed again with it in)."""
        answer = molecule.answer.model_copy(
            update={"groups": frozenset() if group == DATABASE_ROUTE else frozenset({PoolGroupName(group)})}
        )
        with_answer = molecule.model_copy(update={"pool": (*molecule.pool, answer)})
        orderer = self.order_ladder[-1][1]
        unmasked = masked - {(answer.structure_key, answer.smiles)}
        rank = self.true_rank(
            with_answer, orderer.ordered(list(with_answer.pool)), truth | {answer.smiles}, unmasked, absent
        )
        return 1.0 / rank if rank is not None and rank <= TOP_K else 0.0

    def true_rank(
        self,
        molecule: KeptMolecule,
        ordered_pool: Sequence[Candidate],
        truth: frozenset[str],
        masked: set[tuple[str, str]],
        absent: frozenset[str],
    ) -> int | None:
        """The rank of the first candidate in `truth` in the ranking built from `ordered_pool` and the padding: one
        candidate a connectivity key down to the first 25, one a structure key after; None when it is not there."""
        for place, candidate in enumerate(self.ranking(molecule, ordered_pool, masked, absent, truth), start=1):
            if candidate.smiles in truth:
                return place
        return None

    def ranking(
        self,
        molecule: KeptMolecule,
        ordered_pool: Sequence[Candidate],
        masked: set[tuple[str, str]],
        absent: frozenset[str],
        stop_at: frozenset[str] = frozenset(),
    ) -> list[Candidate]:
        """The ranking the run builds from `ordered_pool` and the padding, best first: the submitted groups, a class
        3 split's masked copies of an absent structure left out, one candidate a connectivity key down to the first
        25, one a structure key after. It ends early after the first candidate whose SMILES is in `stop_at`."""
        ordered = submitted_candidates([*ordered_pool, *molecule.padding], molecule.pool, self.submitted_groups)
        seen_keys: set[str] = set()
        seen_structures: set[str] = set()
        ranked: list[Candidate] = []
        for candidate in ordered:
            if (
                absent
                and (candidate.structure_key, candidate.smiles) in masked
                and self.connectivity_keyer.key(candidate.smiles) in absent
            ):
                continue
            if len(ranked) < TOP_K:
                key = self.connectivity_keyer.key(candidate.smiles)
                if key is None or key in seen_keys:
                    continue
                seen_keys.add(key)
            elif candidate.structure_key in seen_structures:
                continue
            seen_structures.add(candidate.structure_key)
            ranked.append(candidate)
            if candidate.smiles in stop_at:
                break
        return ranked

    def molecules(
        self,
        kept: KeptPools,
        keys: Mapping[str, Mapping[str, str | None]],
        workers: int = 0,
        watches: Mapping[str, Sequence[Mapping]] | None = None,
        sources: Mapping[str, Mapping[str, str]] | None = None,
    ) -> list[MoleculeFunnel]:
        """Every molecule's row, on `workers` forked processes (0: in this one). A traced run gives each molecule's
        stage watches and sources."""
        true_keys = [keys[molecule.molecule_id].get(molecule.true_smiles) for molecule in kept.molecules]
        absent = absent_connectivity_keys(true_keys, kept.pubchem_holds_solutions)
        traced = (watches or {}, sources)
        if workers == 0:
            return [self._traced_molecule(m, keys, absent, traced) for m in kept.molecules]
        _WORK.update(funnel=self, molecules=kept.molecules, keys=keys, absent=absent, traced=traced)
        try:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                funnels = pool.map(_funnel_one, range(len(kept.molecules)), chunksize=8)
        finally:
            _WORK.clear()
        # A StopIteration in a worker ends its chunk early without an error, and the chunk's other rows stay None.
        missing = [m.molecule_id for m, funnel in zip(kept.molecules, funnels, strict=True) if funnel is None]
        if missing:
            raise RuntimeError(f"no funnel row for {len(missing)} molecules ({', '.join(missing[:5])})")
        return funnels

    def _traced_molecule(self, molecule: KeptMolecule, keys, absent, traced) -> MoleculeFunnel:
        watches, sources = traced
        return self.molecule(
            molecule,
            keys[molecule.molecule_id],
            absent,
            watches.get(molecule.molecule_id, ()),
            None if sources is None else sources.get(molecule.molecule_id, {}),
        )


_WORK: dict = {}


def _funnel_one(position: int) -> MoleculeFunnel:
    molecule = _WORK["molecules"][position]
    return _WORK["funnel"]._traced_molecule(molecule, _WORK["keys"], _WORK["absent"], _WORK["traced"])


def stage_name(group: str, stage: str, watch: str = STRUCTURE_WATCH) -> str:
    return f"{group}/{stage}" if watch == STRUCTURE_WATCH else f"{group}/{stage}@{watch}"


# `lost_at` of a molecule whose true structure key reached the pool in a copy the scorer keys otherwise.
ANOTHER_CONNECTIVITY_KEY = "in the pool under another connectivity key"

PROPOSED, KEPT, POOL = "proposed", "kept", "pool"
PADDING_GROUP = "padding"


def traced_outcome(
    watches: Sequence[Mapping], sources: Mapping[str, str], in_padding: bool
) -> tuple[Outcome, str | None]:
    """The outcome of a molecule whose true structure is not in its pool, and the stage that lost it: the group
    that carried it through the most stages (a tie to the first reported), and that group's first stage it is not
    alive after. Alive at no stage, with a source that holds it: the first stage of that source's group."""
    by_group: dict[str, list[tuple[str, bool]]] = {}
    for watch in watches:
        if watch["watch"] != STRUCTURE_WATCH or watch["group"] == PADDING_GROUP or is_list_stage(watch["stage"]):
            continue
        by_group.setdefault(watch["group"], []).append((watch["stage"], watch["place"] is not None))
    alive_at = {(group, stage) for group, stages in by_group.items() for stage, alive in stages if alive}
    groups_alive = {group for group, _ in alive_at}
    if in_padding:
        outcome = Outcome.IN_THE_PADDING_ONLY
    elif any((group, KEPT) in alive_at for group in groups_alive):
        outcome = Outcome.REJECTED_BY_A_RULE
    elif any((group, PROPOSED) in alive_at for group in groups_alive):
        outcome = Outcome.PROPOSED_THEN_CUT
    elif any(state == "holds" for state in sources.values()):
        outcome = Outcome.IN_SOURCE_NEVER_PROPOSED
    else:
        outcome = Outcome.NO_SOURCE
    carried = {group: sum(alive for _, alive in stages) for group, stages in by_group.items()}
    best = max(carried, key=lambda group: carried[group], default=None)
    if best is not None and carried[best] > 0:
        stage = next((stage for stage, alive in by_group[best] if not alive), None)
        if stage is None:
            # Alive by structure key at every stage of its group, the pool's included, yet no copy in the pool is the
            # true structure by connectivity key: a zwitterion can map to a different first block.
            return Outcome.OUTSIDE_THE_POOL, f"{best}/{ANOTHER_CONNECTIVITY_KEY}"
        return outcome, f"{best}/{stage}"
    for source, state in sources.items():
        group = SOURCE_GROUPS.get(source)
        if state == "holds" and group in by_group:
            return outcome, f"{group}/{by_group[group][0][0]}"
    return outcome, None if outcome != Outcome.NO_SOURCE else outcome.value


def _formula_keys(task: tuple[str, str, list[str]]) -> tuple[str, dict[str, str | None]]:
    molecule_id, true_smiles, smiles = task
    keyer = _WORK.setdefault("keyer", ConnectivityKeyer(cache_size=None))
    formula = smiles_formula(true_smiles)
    keys = {true_smiles: keyer.key(true_smiles)}
    for candidate in smiles:
        if candidate not in keys and formula is not None and smiles_formula(candidate) == formula:
            keys[candidate] = keyer.key(candidate)
    return molecule_id, keys


def true_formula_keys(kept: KeptPools, workers: int = 0) -> dict[str, dict[str, str | None]]:
    """For each molecule, the connectivity key of its true structure and of every candidate of its pool and padding
    that has the true formula: the only candidates that can be the true structure."""
    tasks = [
        (
            molecule.molecule_id,
            molecule.true_smiles,
            list(dict.fromkeys(c.smiles for c in [*molecule.pool, *molecule.padding])),
        )
        for molecule in kept.molecules
    ]
    if workers == 0:
        found = [_formula_keys(task) for task in tasks]
        _WORK.pop("keyer", None)
    else:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            found = pool.map(_formula_keys, tasks, chunksize=4)
    return dict(found)


# ---- the tables --------------------------------------------------------------------------------------------------


class SplitShare(FrozenModel):
    """A share of a split's molecules, or a mean over them, with its standard error."""

    value: float
    standard_error: float


def mean_and_error(values: Sequence[float]) -> SplitShare:
    array = np.asarray(values, dtype=np.float64)
    if len(array) < 2:
        return SplitShare(value=float(array.mean()) if len(array) else 0.0, standard_error=0.0)
    return SplitShare(value=float(array.mean()), standard_error=float(array.std(ddof=1) / math.sqrt(len(array))))


class PoolTable(FrozenModel):
    """Table 1: who is in the pool."""

    molecules: int
    by_structure_key: int
    by_connectivity_key: int
    through_twin_only: int
    masked_only: int
    in_padding_only: int
    # The molecules by the groups whose candidate the true structure is (`pubchem+edits`), in the pool.
    by_route: dict[str, int]


def pool_table(funnels: Sequence[MoleculeFunnel]) -> PoolTable:
    return PoolTable(
        molecules=len(funnels),
        by_structure_key=sum(f.in_pool_by_structure_key for f in funnels),
        by_connectivity_key=sum(f.in_pool for f in funnels),
        through_twin_only=sum(f.through_twin for f in funnels),
        masked_only=sum(f.masked_only for f in funnels),
        in_padding_only=sum(f.in_padding_only for f in funnels),
        by_route=dict(Counter("+".join(f.route) for f in funnels if f.in_pool).most_common()),
    )


class LadderRow(FrozenModel):
    """Table 4, one term: the scores after it, its bands, and its change from the row above."""

    term: str
    mrr_at_25: float
    hit_at_1: float
    hit_at_5: float
    hit_at_25: float
    bands: dict[str, int]
    change: SplitShare | None


def ladder_rows(funnels: Sequence[MoleculeFunnel]) -> list[LadderRow]:
    rows = []
    previous = None
    for term in funnels[0].ranks:
        reciprocal = [f.reciprocal_rank(term) for f in funnels]
        ranks = [f.ranks[term] for f in funnels]
        rows.append(
            LadderRow(
                term=term,
                mrr_at_25=float(np.mean(reciprocal)),
                hit_at_1=float(np.mean([r is not None and r <= 1 for r in ranks])),
                hit_at_5=float(np.mean([r is not None and r <= 5 for r in ranks])),
                hit_at_25=float(np.mean([r is not None and r <= TOP_K for r in ranks])),
                bands={name: sum(band(r) == name for r in ranks) for name in BAND_NAMES},
                change=None
                if previous is None
                else mean_and_error([after - before for before, after in zip(previous, reciprocal, strict=True)]),
            )
        )
        previous = reciprocal
    return rows


class WaterfallRow(FrozenModel):
    """Table 5, one outcome (or one stage, in the breakdown by `lost_at`): its molecules, what they lose with the
    rest perfect, and what keeping them would gain under today's order (a traced run only)."""

    name: str
    molecules: int
    lost: SplitShare
    gained_if_kept: SplitShare | None = None


class Waterfall(FrozenModel):

    molecules: int
    mrr_at_25: float
    rows: list[WaterfallRow]
    # The true structure first whenever it is in its pool.
    ceiling_order: SplitShare
    # Every true structure in its pool, today's order; None without the scored answers.
    ceiling_first_stage: SplitShare | None = None
    by_lost_at: tuple[WaterfallRow, ...] = ()


WATERFALL_ORDER = (
    *OUTSIDE_OUTCOMES,
    Outcome.LEFT_OUT_OF_THE_RANKING,
    Outcome.BEYOND_THE_FIRST_25,
    Outcome.IN_THE_FIRST_25,
)


def waterfall(funnels: Sequence[MoleculeFunnel], answered: Mapping[str, float] | None = None) -> Waterfall:
    """The waterfall of a split. `answered` gives, for a molecule outside the pool, the reciprocal rank its scored
    answer gets when put into its pool under today's order."""
    term = funnels[0].final_term
    reciprocal = {f.molecule_id: f.reciprocal_rank(term) for f in funnels}
    rows = []
    for outcome in WATERFALL_ORDER:
        members = {f.molecule_id for f in funnels if f.outcome == outcome}
        if not members:
            continue
        gained = None
        if answered is not None and outcome in OUTSIDE_OUTCOMES:
            gained = mean_and_error(
                [max(answered.get(m, 0.0), reciprocal[m]) - reciprocal[m] if m in members else 0.0 for m in reciprocal]
            )
        rows.append(
            WaterfallRow(
                name=outcome.value,
                molecules=len(members),
                lost=mean_and_error([1.0 - reciprocal[m] if m in members else 0.0 for m in reciprocal]),
                gained_if_kept=gained,
            )
        )
    outside = {f.molecule_id for f in funnels if f.outcome in OUTSIDE_OUTCOMES}
    ceiling_order = mean_and_error([1.0 if m not in outside else reciprocal[m] for m in reciprocal])
    ceiling_first_stage = None
    by_lost_at = []
    if answered is not None:
        ceiling_first_stage = mean_and_error(
            [max(answered.get(m, 0.0), reciprocal[m]) if m in outside else reciprocal[m] for m in reciprocal]
        )
        stages = Counter(f.lost_at or f.outcome.value for f in funnels if f.molecule_id in outside)
        for stage, count in stages.most_common():
            members = {
                f.molecule_id for f in funnels if f.molecule_id in outside and (f.lost_at or f.outcome.value) == stage
            }
            by_lost_at.append(
                WaterfallRow(
                    name=stage,
                    molecules=count,
                    lost=mean_and_error([1.0 - reciprocal[m] if m in members else 0.0 for m in reciprocal]),
                    gained_if_kept=mean_and_error(
                        [
                            max(answered.get(m, 0.0), reciprocal[m]) - reciprocal[m] if m in members else 0.0
                            for m in reciprocal
                        ]
                    ),
                )
            )
    return Waterfall(
        molecules=len(funnels),
        mrr_at_25=float(np.mean(list(reciprocal.values()))),
        rows=rows,
        ceiling_order=ceiling_order,
        ceiling_first_stage=ceiling_first_stage,
        by_lost_at=tuple(by_lost_at),
    )


def weighted_like_the_test(by_split: Mapping[str, SplitShare | None]) -> SplitShare | None:
    if any(by_split.get(split) is None for split in TEST_MAKE_UP):
        return None
    return SplitShare(
        value=sum(weight * by_split[split].value for split, weight in TEST_MAKE_UP.items()),
        standard_error=math.sqrt(
            sum((weight * by_split[split].standard_error) ** 2 for split, weight in TEST_MAKE_UP.items())
        ),
    )


def stored_disagreements(funnels: Sequence[MoleculeFunnel]) -> list[str]:
    """The molecules whose last term's reciprocal rank is not the run's own: the kept pool and the profile
    disagree. Molecules without a stored rank are not checked."""
    return [
        f.molecule_id
        for f in funnels
        if f.stored_reciprocal_rank is not None
        and abs(f.reciprocal_rank(f.final_term) - f.stored_reciprocal_rank) > 1e-12
    ]


class StageRow(FrozenModel):
    """Table 3, one stage of one group: the molecules alive after it, those lost here, of them the ones the pool
    still holds through another group, what the lost ones would gain if kept under today's order, and for an ordered
    stage its recall at each depth and with no cut."""

    stage: str
    alive: int
    lost_here: int
    held_by_another_group: int
    gained_if_kept: SplitShare | None
    ordered: bool
    recall: dict[str, float]


class SourceTable(FrozenModel):
    """Table 2: the molecules by each source's state, and those no source holds."""

    states: dict[str, dict[str, int]]
    no_source: int


def source_table(funnels: Sequence[MoleculeFunnel]) -> SourceTable:
    states: dict[str, Counter] = {}
    for funnel in funnels:
        for source, state in funnel.sources.items():
            states.setdefault(source, Counter())[state] += 1
    return SourceTable(
        states={source: dict(counter) for source, counter in states.items()},
        no_source=sum(not any(state == "holds" for state in f.sources.values()) for f in funnels),
    )


def group_tables(
    funnels: Sequence[MoleculeFunnel], stages: Sequence[tuple], depths: Sequence[int]
) -> dict[str, list[StageRow]]:
    """Table 3 for each group: `stages` are the run's (group, stage, ordered), in the order first reported. A group's
    table starts with the source of its name. Recall at a depth counts a molecule whose watched identity is among the
    stage's first `depth`."""
    reciprocal = {f.molecule_id: f.reciprocal_rank(f.final_term) for f in funnels}
    count = len(funnels)
    tables: dict[str, list[StageRow]] = {}
    previous_alive: dict[str, set[str]] = {}
    for group, stage, ordered, *rest in stages:
        watch = rest[0] if rest else STRUCTURE_WATCH
        name = stage_name(group, stage, watch)
        places = {f.molecule_id: f.stage_places.get(name) for f in funnels if name in f.stage_places}
        alive = {molecule for molecule, place in places.items() if place is not None}
        rows = tables.setdefault(group, [])
        if not rows and any(group in f.sources for f in funnels):
            holds = {f.molecule_id for f in funnels if f.sources.get(group) == "holds"}
            rows.append(
                StageRow(
                    stage=f"the source {group} holds it",
                    alive=len(holds),
                    lost_here=0,
                    held_by_another_group=0,
                    gained_if_kept=None,
                    ordered=False,
                    recall={},
                )
            )
            previous_alive[group] = holds
        # A stage watched for another identity (the seeds, the formula), or one of the lists a group is the union of

        in_sequence = watch == STRUCTURE_WATCH and not is_list_stage(stage)
        before = previous_alive.get(group) if in_sequence else None
        lost = (before - alive) if before is not None else set()
        in_pool = {f.molecule_id for f in funnels if f.in_pool}
        lost_outside = lost - in_pool
        answered = {f.molecule_id: f.answer_reciprocal_rank for f in funnels}
        gained = (
            mean_and_error(
                [
                    max(answered[m] or 0.0, reciprocal[m]) - reciprocal[m] if m in lost_outside else 0.0
                    for m in reciprocal
                ]
            )
            if lost_outside and any(answered[m] is not None for m in lost_outside)
            else None
        )
        recall = {}
        if ordered:
            recall = {
                f"{depth:,}": sum(p is not None and p < depth for p in places.values()) / count for depth in depths
            }
            recall["no cut"] = len(alive) / count
        rows.append(
            StageRow(
                stage=stage if watch == STRUCTURE_WATCH else f"{stage} (the {watch})",
                alive=len(alive),
                lost_here=len(lost),
                held_by_another_group=len(lost & in_pool),
                gained_if_kept=gained,
                ordered=ordered,
                recall=recall,
            )
        )
        if in_sequence:
            previous_alive[group] = alive
    return tables


class GroupListTable(FrozenModel):

    group: str
    molecules: int
    holds: dict[str, int]
    in_the_group: int
    not_on_the_chooser_list: dict[str, int]
    on_it_alone: dict[str, int]
    # Of the molecules whose true structure the group lacks: the matched window held it (PubChem's `selected`).
    lacking_held_by_the_window: int


def group_list_table(funnels: Sequence[MoleculeFunnel], group: str = "pubchem") -> GroupListTable | None:
    """The lists' table of `group`, or None when the run recorded no list of it (a profile without the lists)."""
    names = [stage_name(group, stage, STRUCTURE_WATCH) for stage in GROUP_LISTS]
    made = [f for f in funnels if names[0] in f.stage_places]
    if not made:
        return None
    # The chooser's list and every list the run recorded for some molecule: a profile sets its own lists.
    recorded = [
        (stage, name)
        for place, (stage, name) in enumerate(zip(GROUP_LISTS, names, strict=True))
        if place == 0 or any(name in f.stage_places for f in made)
    ]
    on: dict[str, set[str]] = {
        stage: {f.molecule_id for f in made if f.stage_places.get(name) is not None} for stage, name in recorded
    }
    union = set().union(*on.values())
    chooser = on[GROUP_LISTS[0]]
    window = stage_name(group, "selected", STRUCTURE_WATCH)
    return GroupListTable(
        group=group,
        molecules=len(made),
        holds={stage: len(found) for stage, found in on.items()},
        in_the_group=len(union),
        not_on_the_chooser_list={stage: len(found - chooser) for stage, found in on.items() if stage != GROUP_LISTS[0]},
        on_it_alone={
            stage: len(found - set().union(*(other for name, other in on.items() if name != stage)))
            for stage, found in on.items()
        },
        lacking_held_by_the_window=sum(
            f.molecule_id not in union and f.stage_places.get(window) is not None for f in made
        ),
    )



# a product of the parent that made the true structure, a product of another parent, PubChem's, the database's,
# a written structure, anything else.
SAME_PARENT, OTHER_PARENT = "products of its parent", "products of other parents"
RIVAL_KINDS = (SAME_PARENT, OTHER_PARENT, "pubchem", DATABASE_ROUTE, "written", "other")


class RivalsAbove(FrozenModel):
    """For a molecule whose true structure is in the pool and not first: its rank after each term, and the
    candidates the last term ranks above it, by kind."""

    molecule_id: str
    route: tuple[str, ...]
    ranks: dict[str, int | None]
    # The place among the edited parents of the parent that made the true structure; None when no parent did.
    true_parent_place: int | None
    above: dict[str, int]


def rivals_above(
    funnel: PoolFunnel,
    molecule: KeptMolecule,
    row: MoleculeFunnel,
    keys: Mapping[str, str | None],
    parent_places: Mapping[str, int],
    true_parent_place: int | None,
    absent: frozenset[str],
) -> RivalsAbove:
    """The candidates the profile's order ranks above `molecule`'s true structure, one a connectivity key as the
    ranking counts them. `parent_places` gives an edit product's parent's place (from the trace's wider list of
    `edits/products`); a product not in it is counted as another parent's."""
    true_key = keys.get(molecule.true_smiles)
    truth = frozenset(smiles for smiles, key in keys.items() if key == true_key)
    masked = {(c.structure_key, c.smiles) for c in molecule.pool if c.groups & MASKED_GROUPS} if absent else set()
    groups = {(c.structure_key, c.smiles): c.groups for c in molecule.pool}
    ordered = funnel.order_ladder[-1][1].ordered(list(molecule.pool))
    ranked = submitted_candidates([*ordered, *molecule.padding], molecule.pool, funnel.submitted_groups)
    above: Counter[str] = Counter()
    seen: set[str] = set()
    for candidate in ranked:
        key = funnel.connectivity_keyer.key(candidate.smiles)
        if absent and (candidate.structure_key, candidate.smiles) in masked and key in absent:
            continue
        if candidate.smiles in truth:
            break
        if key is None or key in seen:
            continue
        seen.add(key)
        candidate_groups = groups.get((candidate.structure_key, candidate.smiles), frozenset())
        if PoolGroupName.EDITS in candidate_groups:
            place = parent_places.get(candidate.structure_key)
            same = place is not None and true_parent_place is not None and place == true_parent_place
            above[SAME_PARENT if same else OTHER_PARENT] += 1
        elif PoolGroupName.PUBCHEM in candidate_groups:
            above["pubchem"] += 1
        elif not candidate_groups:
            above[DATABASE_ROUTE] += 1
        elif PoolGroupName.WRITTEN in candidate_groups:
            above["written"] += 1
        else:
            above["other"] += 1
    return RivalsAbove(
        molecule_id=molecule.molecule_id,
        route=row.route,
        ranks=row.ranks,
        true_parent_place=true_parent_place,
        above={kind: above.get(kind, 0) for kind in RIVAL_KINDS},
    )
