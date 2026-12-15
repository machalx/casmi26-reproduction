
import logging
import math
from collections.abc import Mapping, Sequence
from typing import ClassVar

from pydantic import Field

from src.candidates.rank_votes import rank_votes
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.datamodels import FrozenModel

logger = logging.getLogger(__name__)

DEPTH = 25


class RankFusionSettings(FrozenModel):
    """Settings shared by a recorded F1 reading and its production profile. B has weight one."""

    k: float = Field(default=3.0, ge=0, allow_inf_nan=False)
    a_weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)


class RankFusion:
    """One vote per connectivity key per list. B supplies the representation and order on ties."""

    def __init__(self, connectivity_keyer: ConnectivityKeyer, *, k: float = 3.0, a_weight: float = 1.0):
        self.connectivity_keyer = connectivity_keyer
        self.k = k
        self.weights = {"B": 1.0, "A": a_weight}
        if not math.isfinite(k) or k < 0:
            raise ValueError("the rank offset must be finite and nonnegative")
        self._validate_weights(self.weights)

    @staticmethod
    def _validate_weights(weights: Mapping[str, float]) -> None:
        if not weights or any(not math.isfinite(weight) or weight <= 0 for weight in weights.values()):
            raise ValueError("rank fusion requires finite positive weights")

    def first_keys(self, ranking: Sequence[str]) -> dict[str, str]:
        """The first final list by connectivity key, retaining each key's first SMILES."""
        keys: dict[str, str] = {}
        for smiles in ranking[:DEPTH]:
            key = self.connectivity_keyer.key(smiles)
            if key:
                keys.setdefault(key, smiles)
        return keys

    def fused_keys(self, rankings: Mapping[str, Mapping[str, str]], weights: Mapping[str, float]) -> list[str]:
        """Fuse already keyed, distinct final lists. Keep a unanimous leader and order ties by weight-map order."""
        self._validate_weights(weights)
        if weights.keys() != rankings.keys() or not all(rankings.values()):
            raise ValueError("fusion weights and nonempty ranked lists must name the same pipelines")
        leaders = {next(iter(ranking)) for ranking in rankings.values()}
        locked = next(iter(leaders)) if len(leaders) == 1 else None
        scores = rank_votes(rankings, weights, self.k)
        return sorted(scores, key=lambda key: (key != locked, -scores[key]))[:DEPTH]

    def fuse(self, a: Sequence[str] | None, b: Sequence[str]) -> list[str]:
        """Fuse A and B for one query, using B as delivered if A is missing or fusion fails."""
        if not a:
            return list(b)
        try:
            a_keys = self.first_keys(a)
            b_keys = self.first_keys(b)
            if not a_keys:
                return list(b)
            if not b_keys:
                return list(a_keys.values())
            order = self.fused_keys({"A": a_keys, "B": b_keys}, self.weights)
            smiles = a_keys | b_keys
            return [smiles[key] for key in order]
        except (RuntimeError, TimeoutError, ValueError):
            logger.exception("Rank fusion failed for a molecule. Kept B's ranking.")
            return list(b)


class FinalListRankBlend:
    """One fixed extra ordering vote on a completed list, preserving every original candidate slot.

    Finite scores vote at weight 0.25 against the original order's weight 1, both at offset 3. Ranks are
    within the eligible slots, so unavailable candidates stay at exactly their original positions. Model
    ties retain original order. Slot identities, rather than connectivity keys, preserve duplicates.
    """

    SETTINGS: ClassVar[dict[str, float]] = {"original_weight": 1.0, "model_weight": 0.25, "k": 3.0}

    def order(self, scores: Sequence[float | None], *, model_weight: float | None = None) -> list[int]:
        """Return original zero-based slot indices in their final order; no truth or structures are read."""
        weight = self.SETTINGS["model_weight"] if model_weight is None else model_weight
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("The final model vote needs a finite nonnegative weight")
        if weight == 0:
            return list(range(len(scores)))
        eligible = [slot for slot, score in enumerate(scores) if score is not None and math.isfinite(score)]
        order = list(range(len(scores)))
        if len(eligible) < 2 or len({scores[slot] for slot in eligible}) < 2:
            return order
        model = sorted(eligible, key=lambda slot: -scores[slot])
        names = {str(slot): slot for slot in eligible}
        votes = rank_votes(
            {"A": names, "model": map(str, model)},
            {"A": self.SETTINGS["original_weight"], "model": weight},
            self.SETTINGS["k"],
        )
        ranked = sorted(eligible, key=lambda slot: -votes[str(slot)])
        for position, slot in zip(eligible, ranked, strict=True):
            order[position] = slot
        return order
