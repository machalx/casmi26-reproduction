
import math
from collections.abc import Callable, Hashable, Sequence

import numpy as np

from src.candidates.datamodels import GroupPlace, GroupPlaceStageConfig, GroupPlaceTest, PoolGroupName

# A spread at or under this is 0: the column tells no candidate of the ranking's first places from another.
SPREAD_FLOOR = 1e-9

# What the rule did for a molecule, when it moved nothing for a reason that holds for every group.
NO_RANKING = "no candidate reaches the ranking"
SHIELDED = "shielded: the ranking's first has a library score at the shield or over"
FIRST_WITHOUT_VALUE = "the ranking's first has no value of the column"
FLAT_COLUMN = "the column is flat over the ranking's first places"
# What it did for one group of a molecule; an event is named `GROUP: EVENT`.
MOVED = "moved to place {place}"
AT_ITS_PLACE = "at its place or higher"
NO_CANDIDATE = "no candidate"
LEADER_WITHOUT_VALUE = "its leader has no value of the column"
OUTSIDE_THE_MARGIN = "its leader is outside the margin"


def group_event(group: PoolGroupName, event: str) -> str:
    """How an event of one group is named. Example: `pubchem: moved to place 2`."""
    return f"{group.value}: {event}"


def group_placed[CandidateT](
    ordered: Sequence[CandidateT],
    config: GroupPlaceStageConfig,
    *,
    groups_of: Callable[[CandidateT], frozenset[PoolGroupName]],
    value_of: Callable[[CandidateT], float | None],
    library_score_of: Callable[[CandidateT], float | None],
    reaches: Callable[[CandidateT], bool],
    key_of: Callable[[CandidateT], Hashable | None],
) -> tuple[list[CandidateT], list[str]]:
    """`ordered` (best first) with each group's leader at its place or higher (`GroupPlaceStageConfig`), and what     happened: one event for the molecule when nothing may move, else one a group."""
    order = list(ordered)
    first = _placed(order, reaches, key_of, config.spread_places)
    if not first:
        return order, [NO_RANKING]
    first_candidate = order[first[0]]
    shield = config.library_shield
    library_score = library_score_of(first_candidate)
    if shield is not None and library_score is not None and library_score >= shield:
        return order, [SHIELDED]
    bar = None
    if config.test == GroupPlaceTest.MARGIN:
        first_value = _finite(value_of(first_candidate))
        if first_value is None:
            return order, [FIRST_WITHOUT_VALUE]
        values = [value for value in (_finite(value_of(order[position])) for position in first) if value is not None]
        spread = float(np.std(values))
        if spread <= SPREAD_FLOOR:
            return order, [FLAT_COLUMN]
        bar = first_value - config.margin * spread
    events = []
    for group_place in config.places:
        order, event = _one_group_placed(order, group_place, bar, groups_of, value_of, reaches, key_of)
        events.append(group_event(group_place.group, event))
    return order, events


def _one_group_placed[CandidateT](
    order: list[CandidateT],
    group_place: GroupPlace,
    bar: float | None,
    groups_of: Callable[[CandidateT], frozenset[PoolGroupName]],
    value_of: Callable[[CandidateT], float | None],
    reaches: Callable[[CandidateT], bool],
    key_of: Callable[[CandidateT], Hashable | None],
) -> tuple[list[CandidateT], str]:
    """`order` with the leader of `group_place.group` at its place when it stood lower and passes `bar` (None: no
    test), and the event."""
    group, place = group_place.group, group_place.place
    leader_position = next(
        (
            position
            for position, candidate in enumerate(order)
            if group in groups_of(candidate) and reaches(candidate) and key_of(candidate) is not None
        ),
        None,
    )
    if leader_position is None:
        return order, NO_CANDIDATE
    leader = order[leader_position]
    above = _placed(order[:leader_position], reaches, key_of, place)
    if len(above) < place or key_of(leader) in {key_of(order[position]) for position in above}:
        return order, AT_ITS_PLACE
    if bar is not None:
        value = _finite(value_of(leader))
        if value is None:
            return order, LEADER_WITHOUT_VALUE
        if value < bar:
            return order, OUTSIDE_THE_MARGIN
    target = above[place - 1]
    moved = [*order[:target], leader, *order[target:leader_position], *order[leader_position + 1 :]]
    return moved, MOVED.format(place=place)


def _placed[CandidateT](
    order: Sequence[CandidateT],
    reaches: Callable[[CandidateT], bool],
    key_of: Callable[[CandidateT], Hashable | None],
    limit: int,
) -> list[int]:
    """The positions in `order` of the candidates that hold the ranking's first `limit` places (fewer when `order`
    holds fewer)."""
    positions: list[int] = []
    seen: set[Hashable] = set()
    for position, candidate in enumerate(order):
        if len(positions) == limit:
            break
        if not reaches(candidate):
            continue
        key = key_of(candidate)
        if key is None or key in seen:
            continue
        seen.add(key)
        positions.append(position)
    return positions


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


# The names of a stage's readings (`group_place_variants`): its own setting, and the form the ceiling is read from.
AS_SET = "as-set"
ALWAYS = "always"
ALONE_UNTESTED = "{group}-alone-untested"


def group_place_variants(
    config: GroupPlaceStageConfig, margins: Sequence[float] = ()
) -> dict[str, GroupPlaceStageConfig]:
    variants = {AS_SET: config}
    for margin in margins:
        if config.test == GroupPlaceTest.MARGIN and margin == config.margin:
            continue
        variants[f"margin-{margin:g}"] = config.model_copy(update={"test": GroupPlaceTest.MARGIN, "margin": margin})
    variants[ALWAYS] = config.model_copy(update={"test": GroupPlaceTest.ALWAYS})
    for group_place in config.places:
        variants[f"{group_place.group.value}-alone"] = config.model_copy(update={"places": (group_place,)})
    for group_place in config.places:
        variants[ALONE_UNTESTED.format(group=group_place.group.value)] = config.model_copy(
            update={"places": (group_place,), "test": GroupPlaceTest.ALWAYS, "library_shield": None}
        )
    return variants
