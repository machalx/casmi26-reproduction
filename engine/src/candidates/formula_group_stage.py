
import math
from collections import defaultdict
from functools import lru_cache

import numpy as np
from rdkit import Chem, rdBase

from src.candidates.base import BaseRankingStage
from src.candidates.datamodels import FormulaGroupStageConfig, RankedCandidate, RankedList, StageContext
from src.chem.formula import smiles_formula

FORMULA_GROUP_STAGE = "formula-group"
# Added to a spread, so that equal values standardise to 0.
SPREAD_FLOOR = 1e-9


@lru_cache(maxsize=200_000)
def _formula(smiles: str) -> str | None:
    with rdBase.BlockLogs():
        return smiles_formula(smiles)


@lru_cache(maxsize=200_000)
def heavy_atoms(smiles: str) -> int | None:
    """The number of heavy atoms of `smiles`; None when RDKit can't read it."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    return molecule.GetNumHeavyAtoms() if molecule is not None else None


class FormulaGroupStage(BaseRankingStage):
    """Orders each formula group of the list's candidates (not its tail) again by `z(score) + weight x z(column)`     inside the places the group holds (`FormulaGroupStageConfig`)."""

    def __init__(self, config: FormulaGroupStageConfig):
        super().__init__(FORMULA_GROUP_STAGE)
        self.config = config

    def _staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        listed = list(ranking.candidates)
        values = [self._value(candidate) for candidate in listed]
        scores = [candidate.score for candidate in listed]
        read = [
            value is not None and score is not None and math.isfinite(score)
            for value, score in zip(values, scores, strict=False)
        ]
        if sum(read) < 2:
            return ranking
        z_score = _standardised([score if ok else math.nan for score, ok in zip(scores, read, strict=False)])
        z_column = _standardised([value if ok else math.nan for value, ok in zip(values, read, strict=False)])
        groups: dict[str, list[int]] = defaultdict(list)
        for place, candidate in enumerate(listed):
            formula = _formula(candidate.smiles)
            if formula is not None:
                groups[formula].append(place)
        reordered = list(listed)
        for places in groups.values():
            if len(places) < 2:
                continue
            if not all(read[place] for place in places):
                self.counts["groups left: a member without the column"] += 1
                continue
            if self._too_heavy([listed[place] for place in places]):
                self.counts[f"groups left: a member over {self.config.max_heavy_atoms} heavy atoms"] += 1
                continue
            order = sorted(places, key=lambda place: -(z_score[place] + self.config.weight * z_column[place]))
            if order != places:
                self.counts["groups reordered"] += 1
            for place, taken in zip(places, order, strict=True):
                reordered[place] = listed[taken]
        return ranking.model_copy(update={"candidates": tuple(reordered)})

    def _value(self, candidate: RankedCandidate) -> float | None:
        value = getattr(candidate.pooled, self.config.column) if candidate.pooled is not None else None
        return value if value is not None and math.isfinite(value) else None

    def _too_heavy(self, members: list[RankedCandidate]) -> bool:
        limit = self.config.max_heavy_atoms
        if limit is None:
            return False
        return any((heavy_atoms(member.smiles) or 0) > limit for member in members)


def _standardised(values: list[float]) -> list[float]:
    """Each value less the mean of the finite ones, over their population spread; NaN stays NaN."""
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    return ((array - finite.mean()) / (finite.std() + SPREAD_FLOOR)).tolist()
