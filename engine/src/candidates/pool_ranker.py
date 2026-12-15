
from collections.abc import Sequence

import numpy as np
from scipy import optimize, special

from src.candidates.base import BasePoolRanker
from src.candidates.datamodels import LinearPoolRankerWeights, PooledCandidate
from src.candidates.pool_features import FEATURE_NAMES, pool_features


class LinearPoolRanker(BasePoolRanker):
    """Scores a pool's candidates by a weighted sum of their features."""

    def __init__(self, weights: LinearPoolRankerWeights):
        if tuple(weights.feature_names) != FEATURE_NAMES:
            raise ValueError("the ranker was fitted to other features than this code computes")
        self.weights = weights
        self._weights = np.asarray(weights.weights)
        self._means = np.asarray(weights.means)
        self._scales = np.asarray(weights.scales)

    def scores(self, pool: Sequence[PooledCandidate]) -> list[float]:
        if not pool:
            return []
        return (((pool_features(pool) - self._means) / self._scales) @ self._weights).tolist()


def fit_linear_pool_ranker(
    pools: Sequence[Sequence[PooledCandidate]], true_positions: Sequence[int], l2: float = 1.0
) -> LinearPoolRanker:
    """The ranker fitted to `pools`, where `true_positions[i]` is the position of pool i's true structure.

    `l2` is the weight of the penalty on large weights, against a mean loss of one pool: larger means a more cautious
    ranker. Raises ValueError without a pool.
    """
    if not pools or len(pools) != len(true_positions):
        raise ValueError(f"{len(pools)} pools and {len(true_positions)} true positions: a ranker needs both, alike")
    features = [pool_features(pool) for pool in pools]
    stacked = np.vstack(features)
    means = stacked.mean(axis=0)
    scales = stacked.std(axis=0)
    scales[scales == 0] = 1.0
    scaled = [(pool - means) / scales for pool in features]

    def loss_and_gradient(weights: np.ndarray) -> tuple[float, np.ndarray]:
        loss, gradient = 0.0, np.zeros_like(weights)
        for pool, true_position in zip(scaled, true_positions, strict=True):
            scores = pool @ weights
            chances = special.softmax(scores)
            loss -= scores[true_position] - special.logsumexp(scores)
            gradient -= pool[true_position] - chances @ pool
        count = len(scaled)
        return loss / count + 0.5 * l2 * weights @ weights, gradient / count + l2 * weights

    fitted = optimize.minimize(loss_and_gradient, np.zeros(len(FEATURE_NAMES)), jac=True, method="L-BFGS-B")
    return LinearPoolRanker(
        LinearPoolRankerWeights(
            feature_names=FEATURE_NAMES,
            weights=tuple(float(weight) for weight in fitted.x),
            means=tuple(float(mean) for mean in means),
            scales=tuple(float(scale) for scale in scales),
            l2=l2,
            pools=len(pools),
        )
    )


def reciprocal_rank_of_truth(pool_ranker: BasePoolRanker, pool: Sequence[PooledCandidate], true_position: int) -> float:
    """1 / the rank the ranker gives the pool's true structure; candidates with its score share the worse rank."""
    scores = np.asarray(pool_ranker.scores(pool))
    return 1.0 / float(np.sum(scores >= scores[true_position]))


def chosen_penalty(
    pools: Sequence[Sequence[PooledCandidate]],
    true_positions: Sequence[int],
    groups: Sequence[str],
    penalties: Sequence[float],
    folds: int = 4,
    seed: int = 0,
) -> float:
    """The penalty of `penalties` whose rankers put the true structure highest in pools they weren't fitted to.

    The pools are cut into `folds` parts by `groups` (a molecule's pools stay together). For each penalty, each part
    is ranked by a ranker fitted to the other parts, and the mean reciprocal rank of the true structures is the
    penalty's mark. The largest penalty among the best marks wins a tie: the more cautious ranker.
    """
    if len(penalties) == 1:
        return penalties[0]
    names = sorted(set(groups))
    fold_of = dict(zip(np.random.default_rng(seed).permutation(names), np.arange(len(names)) % folds, strict=True))
    marks = {}
    for penalty in penalties:
        reciprocal_ranks = []
        for fold in range(folds):
            inside = [position for position, group in enumerate(groups) if fold_of[group] != fold]
            outside = [position for position, group in enumerate(groups) if fold_of[group] == fold]
            if not inside or not outside:
                continue
            fitted = fit_linear_pool_ranker(
                [pools[position] for position in inside], [true_positions[position] for position in inside], penalty
            )
            reciprocal_ranks += [
                reciprocal_rank_of_truth(fitted, pools[position], true_positions[position]) for position in outside
            ]
        marks[penalty] = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0
    return max(penalties, key=lambda penalty: (round(marks[penalty], 6), penalty))
