
import math
from collections.abc import Sequence

import numpy as np

from src.candidates.datamodels import Candidate, PooledCandidate, RankedCandidate, RankedList
from src.chem.connectivity_key import ConnectivityKeyer

# Our arm's list (the profile's own order), the public arm's, and the name the regime hands the arm fuser them by.
OUR_ARM = "ours"
PUBLIC_ARM = "public"
# Added to a list's spread, so that a list whose scores are all equal standardises to 0, not to a division by 0.
SPREAD_FLOOR = 1e-9


def our_arm(ordered: Sequence[Candidate], pool: Sequence[PooledCandidate]) -> RankedList:
    """The pool's order (`ordered`, a pool orderer's output) as our arm's ranked list: every candidate in its place,
    with its columns from `pool`, its order's score, and no key computed. Nothing is dropped, so the stages see the
    order the ranking reads.

    Example: the selector's order D, A, B of a pool of three is the list `ours` of D, A, B, each with its selector
    score as `score`."""
    pooled = {(candidate.structure_key, candidate.smiles): candidate for candidate in pool}
    return RankedList(
        name=OUR_ARM,
        candidates=tuple(
            RankedCandidate(
                candidate=candidate,
                score=candidate.score,
                pooled=pooled.get((candidate.structure_key, candidate.smiles)),
                origin=OUR_ARM,
            )
            for candidate in ordered
        ),
    )


def standardised(scores: Sequence[float | None], count: int) -> list[float | None]:
    """Each of `scores` less the mean of the first `count` finite ones, over their spread (the population standard
    deviation); None for a score that is None or not finite. The first `count` are the list as it is read, and its
    tail is put on the same scale.

    Example: 1, 2, 3 and a tail of 5, with `count` 3: mean 2, spread 0.816, so -1.22, 0, 1.22 and 3.67."""
    listed = [score for score in scores[:count] if score is not None and math.isfinite(score)]
    if not listed:
        return [None] * len(scores)
    mean, spread = float(np.mean(listed)), float(np.std(listed)) + SPREAD_FLOOR
    return [(score - mean) / spread if score is not None and math.isfinite(score) else None for score in scores]


def vote_key(candidate: RankedCandidate, connectivity_keyer: ConnectivityKeyer) -> str | None:
    """The connectivity key `candidate` votes with: its list's, or computed now when its list computed none (our arm's
    order). None when RDKit can't read it: such a candidate never reaches a ranking."""
    if candidate.connectivity_key is not None:
        return candidate.connectivity_key
    return connectivity_keyer.key(candidate.smiles)
