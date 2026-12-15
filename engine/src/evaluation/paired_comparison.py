
import math
from collections import defaultdict
from collections.abc import Mapping

from src.evaluation.datamodels import PairedDifference


def below_iteration_bar(magnitude: float, standard_error: float) -> bool:
    """Treat numerical equality at one paired SE consistently with the inclusive decision rule."""
    return magnitude < standard_error and not math.isclose(magnitude, standard_error, rel_tol=1e-12)


def meets_iteration_bar(gain: float, standard_error: float) -> bool:
    """Whether a positive paired gain qualifies for the next iteration."""
    return (
        math.isfinite(gain)
        and math.isfinite(standard_error)
        and standard_error >= 0
        and gain > 0
        and not below_iteration_bar(gain, standard_error)
    )


def paired_difference(first: Mapping[str, float], second: Mapping[str, float]) -> PairedDifference:
    """`second` less `first`, each a score for every molecule (`RankingScorer.reciprocal_ranks`, or a weighted sum of
    several splits' scores). Raises ValueError when the two don't hold the same molecules, or none."""
    if set(first) != set(second):
        raise ValueError("the two runs don't hold the same molecules")
    if not first:
        raise ValueError("no molecule to compare")
    differences = [second[molecule_id] - first[molecule_id] for molecule_id in first]
    count = len(differences)
    mean = sum(differences) / count
    spread = math.sqrt(sum((value - mean) ** 2 for value in differences) / (count - 1)) if count > 1 else 0.0
    return PairedDifference(
        molecules=count,
        first_mean=sum(first.values()) / count,
        second_mean=sum(second.values()) / count,
        difference=mean,
        standard_error=spread / math.sqrt(count),
        better=sum(value > 0 for value in differences),
        worse=sum(value < 0 for value in differences),
        same=sum(value == 0 for value in differences),
    )


def weighted_difference(
    differences: Mapping[str, Mapping[str, float]], weights: Mapping[str, float]
) -> tuple[float, float]:
    splits = list(weights)
    total = variance = 0.0
    for split in splits:
        values = list(differences[split].values())
        count = len(values)
        mean = sum(values) / count
        total += weights[split] * mean
        if count > 1:
            variance += weights[split] ** 2 * sum((value - mean) ** 2 for value in values) / (count - 1) / count
    for place, first in enumerate(splits):
        for second in splits[place + 1 :]:
            shared = sorted(set(differences[first]) & set(differences[second]))
            if len(shared) < 2:
                continue
            a = [differences[first][molecule] for molecule in shared]
            b = [differences[second][molecule] for molecule in shared]
            mean_a, mean_b = sum(a) / len(a), sum(b) / len(b)
            covariance = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True)) / (len(shared) - 1)
            variance += (
                2
                * weights[first]
                * weights[second]
                * covariance
                * len(shared)
                / (len(differences[first]) * len(differences[second]))
            )
    return total, math.sqrt(max(variance, 0.0))


def clustered_weighted_difference(
    differences: Mapping[str, Mapping[str, float]], weights: Mapping[str, float]
) -> tuple[float, float]:
    """Weighted paired mean and error, summing centered contributions by query key across splits.

    Within a cell, the scaling gives the usual sample standard error of its mean. A key reused in another cell
    contributes both centered differences to one cluster, so the error includes their dependence.
    """
    total = 0.0
    contributions: dict[str, float] = defaultdict(float)
    for split, weight in weights.items():
        scores = differences[split]
        count = len(scores)
        mean = sum(scores.values()) / count
        total += weight * mean
        if count > 1:
            scale = weight / math.sqrt(count * (count - 1))
            for key, value in scores.items():
                contributions[key] += scale * (value - mean)
    return total, math.sqrt(sum(contribution**2 for contribution in contributions.values()))
