
import math
from collections.abc import Sequence
from enum import StrEnum

import lightgbm
import numpy as np

from src.candidates.base import BasePoolOrderer, BasePoolRanker
from src.candidates.datamodels import (
    Candidate,
    FillStageConfig,
    FittedTableRanker,
    LeaderAgreement,
    LeaderSecondStageConfig,
    ListViewConfig,
    ListWeight,
    PooledCandidate,
    PoolGroupName,
    ReciprocalRankConfig,
    ViewOrder,
)
from src.candidates.pool_columns import CANDIDATE_COLUMNS, NO_FACTS, PoolFacts, pool_columns
from src.candidates.score_orderers import ScoreOrderer


def booster_feature_name(column: str) -> str:
    """A column's name as a booster keeps it: LightGBM refuses a `:` in a feature's name, so `tower_score:rank` is
    `tower_score__rank`."""
    return column.replace(":", "__")


def is_table_candidate(candidate: PooledCandidate) -> bool:
    """Whether a table holds the candidate: a database candidate (no group, or `database` named), as a list's view of
    the group `database` reads it. An edit product or a structure only PubChem holds is not one."""
    return not candidate.groups or PoolGroupName.DATABASE in candidate.groups


def table_candidates(pool: Sequence[PooledCandidate]) -> list[int]:
    """The places in `pool` of its table candidates, in the pool's order."""
    return [place for place, candidate in enumerate(pool) if is_table_candidate(candidate)]


class TableRanker(BasePoolRanker):
    """A fitted table ranker read on one molecule's pool. The pool's statistics read the molecule's spectra
    (`PoolFacts`): a run gives them with `for_molecule`, so that a ranker never reads a pool without them unknowingly.

    Example: a pool of a database candidate, a PubChem candidate and a second database candidate scores the two
    database candidates by the boosters' mean, say 1.3 and -0.4, and the PubChem candidate `-inf`."""

    def __init__(self, fitted: FittedTableRanker, facts: PoolFacts = NO_FACTS, threads: int = 1):
        self.fitted = fitted
        self.facts = facts
        self.threads = threads
        self.boosters = [lightgbm.Booster(model_str=text) for text in fitted.boosters]
        expected = [booster_feature_name(name) for name in fitted.column_names]
        for booster in self.boosters:
            if booster.feature_name() != expected:
                raise ValueError("a booster reads other columns than the ranker names")

    def for_molecule(self, facts: PoolFacts) -> "TableRanker":
        """The same boosters, reading a molecule whose spectra give `facts`."""
        bound = object.__new__(TableRanker)
        bound.fitted, bound.facts, bound.threads, bound.boosters = self.fitted, facts, self.threads, self.boosters
        return bound

    def table_scores(self, table_pool: Sequence[PooledCandidate]) -> np.ndarray:
        """The mean of the boosters' scores of each candidate of `table_pool`, a molecule's table candidates alone."""
        if not table_pool:
            return np.zeros(0)
        columns = pool_columns(table_pool, self.fitted.column_names, self.facts)
        return self.scores_of(columns.values)

    def scores_of(self, values: np.ndarray) -> np.ndarray:
        """The mean of the boosters' scores of rows of the ranker's columns."""
        return np.mean([booster.predict(values, num_threads=self.threads) for booster in self.boosters], axis=0)

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        places = table_candidates(pool)
        found = [-math.inf] * len(pool)
        for place, score in zip(places, self.table_scores([pool[place] for place in places]), strict=True):
            found[place] = float(score)
        return found


# The forms a column with no value in any row still varies in: a missing value ranks last, so its rank over the pool
# and inside its formula group follow the pool's size and its formula groups', not the column (a pool of one ranks 0).
SHAPE_FORMS = frozenset({"rank", "formula_rank"})


def learned_columns(table_ranker: TableRanker) -> frozenset[str]:
    """The judges' columns (`CANDIDATE_COLUMNS`) whose values the boosters learned from: those a booster splits on in     a form other than the ranks (`SHAPE_FORMS`)."""
    learned = set()
    for booster in table_ranker.boosters:
        splits = booster.feature_importance(importance_type="split")
        for name, count in zip(table_ranker.fitted.column_names, splits, strict=True):
            column, _, form = name.partition(":")
            if count > 0 and column in CANDIDATE_COLUMNS and form not in SHAPE_FORMS:
                learned.add(column)
    return frozenset(learned)


class TableRankerOrderer(ScoreOrderer):
    """Orders a pool by its table ranker's score: the table candidates by it, every other candidate after them. Ties
    go to the smaller mass error, then the SMILES, as for every orderer."""

    def __init__(self, table_ranker: BasePoolRanker):
        self.table_ranker = table_ranker

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        return self.table_ranker.scores(pool)


def table_ranker_candidates(pool: Sequence[PooledCandidate], table_ranker: TableRanker) -> list[PooledCandidate]:
    """`pool` with each table candidate's `table_ranker_score`; every other candidate keeps None."""
    scores = table_ranker.scores(pool)
    return [
        candidate.model_copy(update={"table_ranker_score": score}) if math.isfinite(score) else candidate
        for candidate, score in zip(pool, scores, strict=True)
    ]


class TableRankerFill(StrEnum):
    """What a run's table ranker did with one molecule's pool."""

    SCORED = "scored"
    # No candidate of the pool is a table's: nothing to order.
    NO_TABLE_CANDIDATES = "no table candidates"
    # No judge's column the ranker reads has a value for any table candidate: its scores would be a constant, and the
    # place `main` would order the table candidates by their mass error alone.
    NOTHING_TO_READ = "every column missing"


def table_ranker_fill(
    pool: Sequence[PooledCandidate], table_ranker: TableRanker
) -> tuple[list[PooledCandidate], TableRankerFill]:
    """`pool` with each table candidate's `table_ranker_score`, and what was done. A pool without a table candidate,
    or whose table candidates have no value in any judge's column the ranker reads, is returned as it was: no
    candidate gets the column, so the place `main` leaves the order as it was. A booster that raises raises here: the
    pipeline counts the molecule and goes on (`RetrievalPipeline._with_table_ranker`)."""
    table_pool = [candidate for candidate in pool if is_table_candidate(candidate)]
    if not table_pool:
        return list(pool), TableRankerFill.NO_TABLE_CANDIDATES
    judges = {name.partition(":")[0] for name in table_ranker.fitted.column_names} & set(CANDIDATE_COLUMNS)
    if not any(getattr(candidate, judge) is not None for candidate in table_pool for judge in judges):
        return list(pool), TableRankerFill.NOTHING_TO_READ
    return table_ranker_candidates(pool, table_ranker), TableRankerFill.SCORED





def guard_scores(table_pool: Sequence[PooledCandidate], guard_confidence: float | None) -> np.ndarray:
    """The library score of each table candidate the guard leads (a library score of `guard_confidence` or more, as
    the selector's guard reads it), NaN for the rest and for every one with no guard."""
    scores = np.full(len(table_pool), np.nan)
    if guard_confidence is None:
        return scores
    for index, candidate in enumerate(table_pool):
        if (candidate.library_score or 0.0) >= guard_confidence:
            scores[index] = candidate.library_score
    return scores


def table_ranker_order(
    guard: np.ndarray, scores: np.ndarray, abs_mass_errors: np.ndarray, smiles: Sequence[str]
) -> np.ndarray:
    """The table candidates' indices in the ranker's order: those the guard leads (`guard` not NaN) first, by their
    library score, then the rest by `scores`, the higher first; ties to the smaller mass error, then the SMILES, then
    the pool's order.

    Example: library scores 0.92 (guarded) and None, ranker scores -1.0 and 2.0: the guarded one stays first."""
    guarded = ~np.isnan(guard)
    keys = [
        (
            0 if guarded[i] else 1,
            -guard[i] if guarded[i] else -scores[i],
            abs_mass_errors[i],
            smiles[i],
        )
        for i in range(len(scores))
    ]
    return np.array(sorted(range(len(scores)), key=lambda i: keys[i]), dtype=np.int64)


def refilled_table_places(entries: Sequence[int], order: np.ndarray) -> list[int]:
    """For each entry of an order (its table candidate's index, -1 for any other candidate), the table candidate that
    takes its place: the places the table candidates hold are filled again in `order`; every other entry keeps its
    place (-1).

    Example: entries `[1, -1, 0]` (table candidate 1 first, a PubChem candidate second, table candidate 0 third)
    and the order `[0, 1]` give `[0, -1, 1]`."""
    refill = iter(order.tolist())
    return [next(refill) if index >= 0 else -1 for index in entries]


def _scored_table_pool(pool: Sequence[PooledCandidate]) -> list[PooledCandidate]:
    """The pool's table candidates that have the ranker's score, in the pool's order (`table_ranker_fill` scores all
    or none)."""
    return [c for c in pool if is_table_candidate(c) and c.table_ranker_score is not None]


def _refilled_order(
    ordered: Sequence[Candidate],
    table_pool: Sequence[PooledCandidate],
    order: np.ndarray,
    referenced: np.ndarray | None,
) -> list[Candidate]:
    """`ordered` with the places of `table_pool`'s candidates filled again in `order` (indices of `table_pool`), through
    `refilled_table_places`; with `referenced`, a table candidate it marks keeps its place too
    (`unreferenced_entries`). Every other candidate keeps its place; each place keeps the score the order gave it."""
    index_of = {(candidate.structure_key, candidate.smiles): index for index, candidate in enumerate(table_pool)}
    entries = [index_of.get((c.structure_key, c.smiles), -1) for c in ordered]
    if referenced is not None:
        entries = unreferenced_entries(entries, referenced)
    fills = refilled_table_places(entries, order)
    by_identity = {(candidate.structure_key, candidate.smiles): candidate for candidate in ordered}
    placed = []
    for slot, fill in zip(ordered, fills, strict=True):
        if fill < 0:
            placed.append(slot)
            continue
        chosen = table_pool[fill]
        placed.append(by_identity[chosen.structure_key, chosen.smiles].model_copy(update={"score": slot.score}))
    return placed


def main_order(
    pool: Sequence[PooledCandidate], ordered: Sequence[Candidate], guard_confidence: float | None
) -> list[Candidate]:
    """`ordered` (an order of `pool`) with the places of its table candidates filled again in the ranker's order
    (`table_ranker_order` over their `table_ranker_score`). A table candidate without the score keeps its place, and
    so does every other candidate; each place keeps the score the order gave it. A pool whose table candidates have
    no score is returned in its order."""
    table_pool = _scored_table_pool(pool)
    if not table_pool:
        return list(ordered)
    order = table_ranker_order(
        guard_scores(table_pool, guard_confidence),
        np.array([candidate.table_ranker_score for candidate in table_pool], dtype=np.float64),
        np.array([abs(candidate.mass_error_ppm) for candidate in table_pool]),
        [candidate.smiles for candidate in table_pool],
    )
    return _refilled_order(ordered, table_pool, order, None)



#
# The place `main` lost where the true structure has reference spectra below the guard (the 250's `p1-typical` -0.067 ±
# 0.014 with `tr-dev-own`, 28 correct leaders displaced): the ranker's columns barely read a reference match, the
# selector's order does. This form lets the ranker reorder only the table candidates without a reference match, among
# the places they hold; a candidate with one keeps the selector's place, whatever its library score.


def has_reference_match(candidate: PooledCandidate) -> bool:
    """Whether the candidate has a reference match: a library score above 0."""
    return (candidate.library_score or 0.0) > 0.0


def unreferenced_table_order(
    referenced: np.ndarray, scores: np.ndarray, abs_mass_errors: np.ndarray, smiles: Sequence[str]
) -> np.ndarray:
    """The indices of the table candidates without a reference match (`referenced` False) in the ranker's order
    (`table_ranker_order` with no guard: every candidate the guard leads has a library score of 0.8 or more, so a
    reference match, so it is not here), the higher score first, ties to the smaller mass error, then the SMILES. A
    candidate with a reference match is not in the order: it keeps its place.

    Example: referenced False, True, False and scores 0.1, 5.0, 0.7 give `[2, 0]`."""
    movable = np.flatnonzero(~np.asarray(referenced, dtype=bool))
    order = table_ranker_order(
        np.full(len(movable), np.nan),
        np.asarray(scores, dtype=np.float64)[movable],
        np.asarray(abs_mass_errors, dtype=np.float64)[movable],
        [smiles[i] for i in movable],
    )
    return movable[order]


def unreferenced_entries(entries: Sequence[int], referenced: np.ndarray) -> list[int]:
    """`entries` (each entry of an order: its table candidate's index, -1 for any other candidate) with each table
    candidate that has a reference match marked -1 as well, so that `refilled_table_places` leaves its place alone.

    Example: entries `[1, -1, 0, 2]` with candidate 0 referenced give `[1, -1, -1, 2]`."""
    return [index if index >= 0 and not referenced[index] else -1 for index in entries]


def unreferenced_main_order(pool: Sequence[PooledCandidate], ordered: Sequence[Candidate]) -> list[Candidate]:
    """`ordered` (an order of `pool`) with the places of its table candidates without a reference match filled again
    in the ranker's order of them (`unreferenced_table_order`, `refilled_table_places`). A table candidate with a
    reference match keeps its place, whatever its library score, and so does every other candidate; each place keeps
    the score the order gave it. A pool whose table candidates have no score is returned in its order."""
    table_pool = _scored_table_pool(pool)
    if not table_pool:
        return list(ordered)
    referenced = np.array([has_reference_match(candidate) for candidate in table_pool], dtype=bool)
    order = unreferenced_table_order(
        referenced,
        np.array([candidate.table_ranker_score for candidate in table_pool], dtype=np.float64),
        np.array([abs(candidate.mass_error_ppm) for candidate in table_pool]),
        [candidate.smiles for candidate in table_pool],
    )
    return _refilled_order(ordered, table_pool, order, referenced)



#
# The selector's order and the ranker's order of the table candidates as two lists, fused by place, the second list's
# leader at place 2, the fill. The numbers are the public stack's own (the map's rows 11 to 13), taken as given: the
# main list cut to 25 keys (the merge's input, with no channel list), the second list to 40, fused at 1 and 0.6 with
# k = 3, the 40 best kept. A run reads them through its profile's block `lists` (`second_views` and these configs),
# the reading on kept pools through `src.evaluation.table_ranker_reading.second_place`.

MAIN_LIST, SECOND_LIST = "main", "second"
SECOND_MAIN_DEPTH = 25
SECOND_LIST_DEPTH = 40
SECOND_FUSION = ReciprocalRankConfig(
    weights=(ListWeight(name=MAIN_LIST, weight=1.0), ListWeight(name=SECOND_LIST, weight=0.6)), k=3.0, kept=40
)
# The second list's leader at place 2 when it is not first; then a ranking under 25 keys takes the keys it lacks from
# the main list and the second list, in that order (the fused list's own tail is in the ranking already).
SECOND_STAGES = (
    LeaderSecondStageConfig(list=SECOND_LIST, depth=25),
    FillStageConfig(lists=(MAIN_LIST, SECOND_LIST), depth=25),
)

# fused only when the second list's leader is the main list's first or second, else the main list stands. The leader
# second is left out: where the two agree, the second list's leader is first or second of the fused list already
# (at the main list's first it scores 1/4 + 0.6/4 = 0.40 against at most 1/5 + 0.6/5 = 0.32; at its second 0.35,
# which only the main list's first can pass), and where they disagree it must not move.
SECOND_AGREED_FUSION = SECOND_FUSION.model_copy(
    update={"agreement": LeaderAgreement(leader_of=SECOND_LIST, within=MAIN_LIST, places=2)}
)
SECOND_AGREED_STAGES = (FillStageConfig(lists=(MAIN_LIST, SECOND_LIST), depth=25),)


def second_views(groups: Sequence[PoolGroupName]) -> tuple[ListViewConfig, ListViewConfig]:
    """The place `second`'s two views of the pool: `main`, the candidates of `groups` (every group the profile makes,
    so that the ranking can hold any of them) in the profile's own order, its first 25 keys; `second`, the table
    candidates in the ranker's order (`TableRankerViewOrderer`), its first 40."""
    return (
        ListViewConfig(name=MAIN_LIST, groups=tuple(groups), depth=SECOND_MAIN_DEPTH),
        ListViewConfig(
            name=SECOND_LIST, groups=(PoolGroupName.DATABASE,), order=ViewOrder.TABLE_RANKER, depth=SECOND_LIST_DEPTH
        ),
    )


def second_list_order(scores: np.ndarray, abs_mass_errors: np.ndarray, smiles: Sequence[str]) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    scored = np.flatnonzero(~np.isnan(scores))
    order = table_ranker_order(
        np.full(len(scored), np.nan),
        scores[scored],
        np.asarray(abs_mass_errors, dtype=np.float64)[scored],
        [smiles[i] for i in scored],
    )
    return scored[order]


class TableRankerViewOrderer(BasePoolOrderer):

    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        scores = np.array(
            [math.nan if candidate.table_ranker_score is None else candidate.table_ranker_score for candidate in pool],
            dtype=np.float64,
        )
        order = second_list_order(
            scores, np.array([abs(candidate.mass_error_ppm) for candidate in pool]), [c.smiles for c in pool]
        )
        return [
            Candidate(
                structure_key=pool[index].structure_key,
                smiles=pool[index].smiles,
                score=float(scores[index]),
                mass_error_ppm=pool[index].mass_error_ppm,
            )
            for index in order.tolist()
        ]


class TableRankerMainOrderer(BasePoolOrderer):

    def __init__(self, order: BasePoolOrderer, guard_confidence: float | None):
        self.order = order
        self.guard_confidence = guard_confidence

    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        return main_order(pool, self.order.ordered(pool), self.guard_confidence)

    def start_run(self) -> None:
        self.order.start_run()

    def log_summary(self) -> None:
        self.order.log_summary()


class TableRankerUnreferencedOrderer(BasePoolOrderer):

    def __init__(self, order: BasePoolOrderer):
        self.order = order

    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        return unreferenced_main_order(pool, self.order.ordered(pool))

    def start_run(self) -> None:
        self.order.start_run()

    def log_summary(self) -> None:
        self.order.log_summary()
