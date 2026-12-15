
import math
from collections.abc import Callable, Hashable, Sequence


def documentation_reranked[CandidateT](
    ordered: Sequence[CandidateT],
    documentation_of: Callable[[CandidateT], float | None],
    *,
    weight: float,
    rank_weight: float,
    depth: int,
    lock_first: bool = False,
    ranking_key: Callable[[CandidateT], Hashable | None] | None = None,
) -> list[CandidateT]:
    """`ordered` (best first) with its first `depth` ranked candidates ordered again by     `-rank_weight * ln(rank) + weight * documentation`, the largest first; every other candidate keeps its place."""
    ranked: list[int] = []
    seen_keys: set[Hashable] = set()
    for position, candidate in enumerate(ordered):
        if len(ranked) == depth:
            break
        key = ranking_key(candidate) if ranking_key is not None else position
        if key is not None and key not in seen_keys:
            seen_keys.add(key)
            ranked.append(position)

    def number(rank: int, position: int) -> float:
        return -rank_weight * math.log(rank) + weight * (documentation_of(ordered[position]) or 0.0)

    numbered = [(number(rank, position), position) for rank, position in enumerate(ranked, start=1)]
    locked = numbered[:1] if lock_first else []
    reordered = locked + sorted(numbered[len(locked) :], key=lambda item: -item[0])
    reranked = list(ordered)
    for place, (_, position) in zip(ranked, reordered, strict=True):
        reranked[place] = ordered[position]
    return reranked
