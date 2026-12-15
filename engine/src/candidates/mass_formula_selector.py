
import logging
from collections import Counter

import numpy as np

from src.candidates.base import BaseFormulaPrior, BaseFormulaSelector, BaseFormulaSelectorFactory
from src.candidates.datamodels import MassEvidence, MassFormulaConfig, PoolContext
from src.chem.formula import FORMULA_ELEMENTS, FormulaEnumerator, formula_masses, formula_text
from src.decoder.datamodels import FormulaHypothesis
from src.spectra.element_signs import ElementSignReader

logger = logging.getLogger(__name__)

CHLORINE, BROMINE = FORMULA_ELEMENTS.index("Cl"), FORMULA_ELEMENTS.index("Br")


class MassFormulaSelector(BaseFormulaSelector):
    """The formulas of the molecule's mass within a window, the commonest in a corpus first, ahead of another
    selector's formulas, whose first keeps its place after the first `from_mass`."""

    def __init__(
        self,
        formula_selector: BaseFormulaSelector,
        formula_prior: BaseFormulaPrior | None,
        formula_enumerator: FormulaEnumerator,
        element_sign_reader: ElementSignReader,
        config: MassFormulaConfig,
    ):
        self.formula_selector = formula_selector
        # None when the counts' file is missing: every molecule then keeps the selector's formulas.
        self.formula_prior = formula_prior
        self.formula_enumerator = formula_enumerator
        self.element_sign_reader = element_sign_reader
        self.config = config
        # What the run did, summed over its molecules: read by `log_summary`.
        self.counts: Counter[str] = Counter()

    def formulas(self, evidence: MassEvidence) -> list[FormulaHypothesis]:
        selected = self.formula_selector.formulas(evidence)
        if not evidence.spectra:
            return selected
        if self.formula_prior is None:
            self.counts["without the formula counts"] += 1
            return selected
        try:
            chosen = self.chosen_formulas(evidence, selected)
        except Exception:
            logger.exception("the formulas from the mass failed for %s: the selector's kept", evidence.molecule_id)
            self.counts["failures"] += 1
            return selected
        self.counts["molecules"] += 1
        if chosen[: self.config.from_mass] != selected[: self.config.from_mass]:
            self.counts["changed"] += 1
        return chosen

    def chosen_formulas(self, evidence: MassEvidence, selected: list[FormulaHypothesis]) -> list[FormulaHypothesis]:
        """The hypotheses for the molecule of `evidence`, given the selector's `selected`."""
        neutral_mass = evidence.neutral_mass
        window = self.config.window_ppm
        within = [formula for formula in selected if _error_ppm(formula.exact_mass, neutral_mass) <= window]
        listed = self.listed_formulas(evidence)
        from_mass = _distinct(within, listed)
        if not from_mass:
            self.counts["none within the window"] += 1
            return selected
        leading = from_mass[: self.config.from_mass]
        selectors_first = [formula for formula in selected[:1] if formula not in leading]
        return _distinct(leading, selectors_first, from_mass, selected)

    def listed_formulas(self, evidence: MassEvidence) -> list[FormulaHypothesis]:
        """Every neutral formula of the element set within the window of the molecule's mass that R2 allows, the one
        more corpus structures have first."""
        neutral_mass = evidence.neutral_mass
        vectors = self.formula_enumerator.formulas_within(neutral_mass, self.config.window_ppm)
        if len(vectors) and self.element_sign_reader.signs(evidence.measured_spectra).chlorine_or_bromine:
            vectors = vectors[(vectors[:, CHLORINE] + vectors[:, BROMINE]) > 0]
        if not len(vectors):
            return []
        counts = self.formula_prior.structure_counts(vectors)
        errors = np.abs(formula_masses(vectors) - neutral_mass)
        texts = [formula_text(vector) for vector in vectors]
        order = sorted(range(len(vectors)), key=lambda row: (-counts[row], errors[row], texts[row]))
        return [FormulaHypothesis.of_formula_vector(vectors[row]) for row in order]

    def log_summary(self) -> None:
        logger.info(
            "The formulas from the mass (within %.3g ppm): %d molecules, %d with other leading formulas than the "
            "selector's, %d with none within the window (the selector's kept), %d failures and %d without the formula "
            "counts (the selector's kept)",
            self.config.window_ppm,
            self.counts["molecules"],
            self.counts["changed"],
            self.counts["none within the window"],
            self.counts["failures"],
            self.counts["without the formula counts"],
        )


class MassFormulaSelectorFactory(BaseFormulaSelectorFactory):
    """Makes the selector from the mass for each run, over the selector the run's factory makes."""

    def __init__(
        self,
        formula_selector_factory: BaseFormulaSelectorFactory,
        formula_prior: BaseFormulaPrior | None,
        formula_enumerator: FormulaEnumerator,
        element_sign_reader: ElementSignReader,
        config: MassFormulaConfig,
    ):
        self.formula_selector_factory = formula_selector_factory
        self.formula_prior = formula_prior
        self.formula_enumerator = formula_enumerator
        self.element_sign_reader = element_sign_reader
        self.config = config

    def selector(self, context: PoolContext) -> MassFormulaSelector:
        return MassFormulaSelector(
            self.formula_selector_factory.selector(context),
            self.formula_prior,
            self.formula_enumerator,
            self.element_sign_reader,
            self.config,
        )


def _error_ppm(mass: float, neutral_mass: float) -> float:
    return abs(mass - neutral_mass) / neutral_mass * 1e6


def _distinct(*lists: list[FormulaHypothesis]) -> list[FormulaHypothesis]:
    """The formulas of `lists` in order, each once."""
    return list(dict.fromkeys(formula for formulas in lists for formula in formulas))
