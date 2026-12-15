"""The first distinct, permitted candidates that a final ranking stage can reorder."""

from collections.abc import Sequence

from src.candidates.candidate_union import submitted_candidates
from src.candidates.datamodels import RankedList, StageContext
from src.candidates.ranked_lists import vote_key
from src.chem.connectivity_key import ConnectivityKeyer

# The competition depth. The candidates layer cannot import the evaluation scorer.
DEPTH = 25


def shortlist_positions(
    ranking: RankedList, context: StageContext, keyer: ConnectivityKeyer, depth: int = DEPTH
) -> dict[str, int]:
    """The first representative of each of the first `depth` (default 25) submitted identities, in parent order."""
    if depth <= 0:
        return {}
    entries = ranking.in_order
    permitted = None
    if context.submitted_groups is not None:
        permitted = {
            id(candidate)
            for candidate in submitted_candidates(
                [entry.candidate for entry in entries], context.pool, context.submitted_groups
            )
        }
    positions: dict[str, int] = {}
    for i, entry in enumerate(entries):
        if context.masked(entry.candidate) or (permitted is not None and id(entry.candidate) not in permitted):
            continue
        key = vote_key(entry, keyer)
        if key is not None:
            positions.setdefault(key, i)
        if len(positions) == depth:
            break
    return positions


def reordered_shortlist(ranking: RankedList, positions: Sequence[int], order: Sequence[int]) -> RankedList:
    """Apply a permutation to those representatives, preventing an earlier duplicate from reclaiming a lost place."""
    if all(i == source for i, source in enumerate(order)):
        return ranking
    entries = ranking.in_order
    representatives = set(positions)
    ranked = [entries[positions[i]] for i in order] + [e for i, e in enumerate(entries) if i not in representatives]
    depth = len(ranking.candidates)
    return ranking.model_copy(update={"candidates": tuple(ranked[:depth]), "tail": tuple(ranked[depth:])})
