
import logging
import math
from collections import Counter

import numpy as np

from src.candidates.base import BaseFormulaRanker, BaseFormulaSelectorFactory, BaseScoredFormulaSelector
from src.candidates.datamodels import (
    FormulaCandidates,
    MassEvidence,
    MassUncertaintyConfig,
    PoolContext,
    PrecursorOffsets,
    ScoredFormula,
)
from src.candidates.formula_features import FormulaFeatureMaker
from src.candidates.formula_softmax import softmax
from src.candidates.precursor_offset import molecule_mass
from src.candidates.written_generator import hypothesis_formula
from src.decoder.datamodels import FormulaHypothesis

logger = logging.getLogger(__name__)


class LearnedFormulaSelector(BaseScoredFormulaSelector):
    """The candidate formulas of a molecule, the ranker's best first; the towers' formulas when there is nothing to
    rank."""

    def __init__(
        self,
        formula_selector: BaseScoredFormulaSelector,
        formula_feature_maker: FormulaFeatureMaker,
        formula_ranker: BaseFormulaRanker,
        precursor_offsets: PrecursorOffsets,
        uncertainty: MassUncertaintyConfig,
    ):
        self.formula_selector = formula_selector
        self.formula_feature_maker = formula_feature_maker
        self.formula_ranker = formula_ranker
        self.precursor_offsets = precursor_offsets
        self.uncertainty = uncertainty
        # What the run did, summed over its molecules: read by `log_summary`.
        self.counts: Counter[str] = Counter()

    def scored_formulas(self, evidence: MassEvidence):
        return self.formula_selector.scored_formulas(evidence)

    def formulas(self, evidence: MassEvidence) -> list[FormulaHypothesis]:
        return [formula for formula, _ in self.ranked_formulas(evidence)]

    def ranked_formulas(self, evidence: MassEvidence) -> list[tuple[FormulaHypothesis, float]]:
        """The formulas of `formulas`, each with its probability among the ranked candidates: the softmax of the
        ranker's scores (NaN for the towers' formulas when nothing was ranked). A confidence, not a calibrated chance:
        the ranker was fitted to order, not to predict. Example: scores 2.0, 0.5 and 0.1 give 0.73, 0.16 and 0.11."""
        towers = self.formula_selector.scored_formulas(evidence)
        towers_formulas = [(scored.formula, math.nan) for scored in towers]
        scored = self.scored_candidates(evidence, towers)
        if scored is None:
            return towers_formulas
        candidates, scores = scored
        ranked = [
            (candidates.formulas[row], probability)
            for row, probability in ranked_rows(candidates, scores, self.formula_ranker.probabilities(scores))
        ]
        if towers_formulas and ranked[0][0] != towers_formulas[0][0]:
            self.counts["changed"] += 1
        return ranked

    def scored_candidates(
        self, evidence: MassEvidence, towers: list[ScoredFormula] | None = None
    ) -> tuple[FormulaCandidates, np.ndarray] | None:
        """The molecule's candidate formulas with their features, and the ranker's score of each; None, counted, when
        it has no mass or no candidate or the ranking fails. `towers` are the towers' formulas when already read."""
        towers = self.formula_selector.scored_formulas(evidence) if towers is None else towers
        mass = molecule_mass(evidence, self.precursor_offsets, self.uncertainty) if evidence.spectra else None
        if mass is None:
            self.counts["without a mass"] += 1
            return None
        try:
            candidates = self.formula_feature_maker.candidates(evidence, mass, towers)
            scores = self.formula_ranker.scores(candidates.features)
        except Exception:
            logger.exception("the learned formulas failed for %s: the towers' kept", evidence.molecule_id)
            self.counts["failures"] += 1
            return None
        if not candidates.formulas:
            self.counts["no candidate"] += 1
            return None
        self.counts["molecules"] += 1
        return candidates, np.asarray(scores, dtype=np.float64)

    def log_summary(self) -> None:
        logger.info(
            "The learned formulas (offsets %+.2f and %+.2f ppm from %d molecules in both modes): %d molecules, %d led "
            "by another formula than the towers' first, %d without a mass, %d without a candidate and %d failures "
            "(the towers' kept)",
            self.precursor_offsets.positive_ppm,
            self.precursor_offsets.negative_ppm,
            self.precursor_offsets.pairs,
            self.counts["molecules"],
            self.counts["changed"],
            self.counts["without a mass"],
            self.counts["no candidate"],
            self.counts["failures"],
        )


def ranked_rows(
    candidates: FormulaCandidates, scores: np.ndarray, probabilities: np.ndarray | None = None
) -> list[tuple[int, float]]:
    """The candidates' rows, the ranker's best first (a tie to the formula's text), each with its probability: the
    ranker's (`BaseFormulaRanker.probabilities`), or the softmax share of the scores when none is given. Example:
    scores 2.0, 0.5 and 0.1 give the rows 0, 1, 2 with 0.73, 0.16 and 0.11."""
    order = sorted(
        range(len(candidates.formulas)),
        key=lambda row: (
            -float(np.nan_to_num(scores[row], nan=-np.inf)),
            hypothesis_formula(candidates.formulas[row]),
        ),
    )
    probabilities = softmax(scores) if probabilities is None else np.asarray(probabilities, dtype=np.float64)
    return [(row, float(probabilities[row])) for row in order]


class LearnedFormulaSelectorFactory(BaseFormulaSelectorFactory):
    """Makes the learned selector for each run, over the towers' selector the run's factory makes, with the run's
    precursor offsets (`PoolContext.precursor_offsets`)."""

    def __init__(
        self,
        formula_selector_factory: BaseFormulaSelectorFactory,
        formula_feature_maker: FormulaFeatureMaker,
        formula_ranker: BaseFormulaRanker,
        uncertainty: MassUncertaintyConfig,
    ):
        self.formula_selector_factory = formula_selector_factory
        self.formula_feature_maker = formula_feature_maker
        self.formula_ranker = formula_ranker
        self.uncertainty = uncertainty

    def selector(self, context: PoolContext) -> LearnedFormulaSelector:
        towers = self.formula_selector_factory.selector(context)
        if not isinstance(towers, BaseScoredFormulaSelector):
            raise TypeError("the learned formulas read the towers' scores: their selector must give them")
        return LearnedFormulaSelector(
            towers, self.formula_feature_maker, self.formula_ranker, context.precursor_offsets, self.uncertainty
        )
