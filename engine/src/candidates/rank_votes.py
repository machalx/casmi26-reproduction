"""Reciprocal-rank scores for named lists of distinct identities."""

from collections.abc import Iterable, Mapping


def rank_votes(rankings: Mapping[str, Iterable[str]], weights: Mapping[str, float], k: float) -> dict[str, float]:
    """Sum a term from each list that contains a key, in weight order, keeping insertion order for ties."""
    scores: dict[str, float] = {}
    for name, weight in weights.items():
        for place, key in enumerate(rankings[name], start=1):
            scores[key] = scores.get(key, 0.0) + weight / (k + place)
    return scores
