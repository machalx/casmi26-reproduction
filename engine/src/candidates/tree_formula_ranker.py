
from collections.abc import Sequence

import lightgbm
import numpy as np

from src.candidates.base import BaseFormulaRanker
from src.candidates.datamodels import FittedFormulaRanker, FormulaCalibration
from src.candidates.formula_features import FIRST_FORMULA_FEATURES, FORMULA_FEATURES
from src.candidates.formula_softmax import softmax


class TreeFormulaRanker(BaseFormulaRanker):
    """LightGBM's trees over the columns `features` of `FORMULA_FEATURES`, run on `threads` threads."""

    def __init__(
        self,
        model_text: str,
        threads: int = 1,
        features: Sequence[str] = FIRST_FORMULA_FEATURES,
        calibration: FormulaCalibration | None = None,
        model_texts: Sequence[str] | None = None,
    ):
        unknown = [name for name in features if name not in FORMULA_FEATURES]
        if unknown:
            raise ValueError(f"the ranker reads features no feature maker makes: {unknown}")
        texts = tuple(model_texts) if model_texts else (model_text,)
        self.boosters = tuple(lightgbm.Booster(model_str=text) for text in texts)
        self.booster = self.boosters[0]
        self.threads = threads
        self.columns = [FORMULA_FEATURES.index(name) for name in features]
        self.calibration = calibration

    @classmethod
    def of_fitted(cls, fitted: FittedFormulaRanker, threads: int = 1) -> "TreeFormulaRanker":
        return cls(
            fitted.model_text,
            threads,
            fitted.features,
            fitted.calibration,
            model_texts=fitted.model_texts,
        )

    def scores(self, features: np.ndarray) -> np.ndarray:
        if not len(features):
            return np.zeros(0)
        selected = features[:, self.columns]
        if len(self.boosters) == 1:
            return np.asarray(self.booster.predict(selected, num_threads=self.threads), dtype=float)
        preds = [
            np.asarray(booster.predict(selected, num_threads=self.threads), dtype=float) for booster in self.boosters
        ]
        return np.mean(preds, axis=0)

    def probabilities(self, scores: np.ndarray) -> np.ndarray:
        if self.calibration is None:
            return super().probabilities(scores)
        return calibrated_probabilities(scores, self.calibration)


def calibrated_probabilities(scores: np.ndarray, calibration: FormulaCalibration) -> np.ndarray:
    """The softmax over the calibration's temperature, the first formula's probability mapped by its isotonic map and
    the others scaled to sum with it to 1. Example: scores 2.0 and 0.0 at a temperature of 2 give 0.73 and 0.27; a
    map taking 0.73 to 0.60 makes them 0.60 and 0.40."""
    probabilities = softmax(scores, calibration.temperature)
    if not len(probabilities) or not calibration.points_x:
        return probabilities
    first = int(np.argmax(probabilities))
    before = probabilities[first]
    after = float(np.interp(before, calibration.points_x, calibration.points_y))
    rest = 1.0 - before
    scaled = probabilities * ((1.0 - after) / rest if rest > 0 else 0.0)
    scaled[first] = after
    if rest <= 0 and len(scaled) > 1:
        scaled[np.arange(len(scaled)) != first] = (1.0 - after) / (len(scaled) - 1)
    return scaled
