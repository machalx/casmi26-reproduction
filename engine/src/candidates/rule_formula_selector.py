
from collections.abc import Callable, Sequence

import numpy as np

from src.candidates.base import BaseFormulaPrior, BaseFormulaSelector, BaseFormulaSelectorFactory
from src.candidates.composition_formula_prior import CompositionFormulaPrior
from src.candidates.datamodels import FormulaRuleConfig, FormulaSignUse, MassEvidence, PoolContext
from src.candidates.formula_spectrum_scorer import FormulaSpectrumScorer
from src.candidates.pubchem_formula_prior import PubchemFormulaPrior
from src.candidates.repository.pubchem_structure_repository import PubchemStructureRepository
from src.chem.formula import FORMULA_ELEMENTS, FormulaEnumerator, formula_text
from src.decoder.datamodels import FormulaHypothesis
from src.spectra.datamodels import ElementSigns
from src.spectra.element_signs import ElementSignReader

CHLORINE, BROMINE = FORMULA_ELEMENTS.index("Cl"), FORMULA_ELEMENTS.index("Br")


class RuleFormulaSelector(BaseFormulaSelector):
    """The towers' first formulas, then the formulas of the molecule's mass the rules rank highest."""

    def __init__(
        self,
        tower_formula_selector: BaseFormulaSelector,
        formula_spectrum_scorer: FormulaSpectrumScorer,
        formula_enumerator: FormulaEnumerator,
        element_sign_reader: ElementSignReader,
        weighted_priors: Sequence[tuple[float, BaseFormulaPrior]],
        config: FormulaRuleConfig,
    ):
        self.tower_formula_selector = tower_formula_selector
        self.formula_spectrum_scorer = formula_spectrum_scorer
        self.formula_enumerator = formula_enumerator
        self.element_sign_reader = element_sign_reader
        # Each prior with its weight; without one every formula is as common as another.
        self.weighted_priors = tuple(weighted_priors)
        self.config = config

    def formulas(self, evidence: MassEvidence) -> list[FormulaHypothesis]:
        if not evidence.spectra:
            return []
        signs = self.element_sign_reader.signs(evidence.measured_spectra)
        # The towers' first are the first the signs allow.
        towers = self._by_signs(self.tower_formula_selector.formulas(evidence), signs)
        chosen = towers[: self.config.tower_formulas]
        seen = set(chosen)
        for formula in [*self.ranked_formulas(evidence, signs), *towers]:
            if formula not in seen:
                chosen.append(formula)
                seen.add(formula)
        return self._by_signs(chosen, signs)

    def ranked_formulas(self, evidence: MassEvidence, signs: ElementSigns) -> list[FormulaHypothesis]:
        """The neutral formulas of the molecule's mass the signs allow, the best by the rules first. A tie goes to
        the formula's text, not to the one nearer the mass: on the exam's public splits the precursor was computed
        from the true structure, and its mass error would name the answer."""
        if not evidence.spectra:
            return []
        formulas = self.formula_enumerator.formulas(evidence.neutral_mass)
        # Scoring a formula the signs drop anyway would cost time for nothing.
        filters = [test for use, test in self._sign_tests(signs) if use == FormulaSignUse.FILTER]
        formulas = formulas[[all(test(_element_counts(formula)) for test in filters) for formula in formulas]]
        if not len(formulas):
            return []
        scores = self.formula_spectrum_scorer.scores(evidence, formulas)
        totals = scores.explained - self.config.ways_weight * scores.log_ways
        for weight, formula_prior in self.weighted_priors:
            totals = totals + weight * np.log10(1 + formula_prior.structure_counts(formulas))
        order = sorted(range(len(formulas)), key=lambda row: (-totals[row], formula_text(formulas[row])))
        return self._by_signs([FormulaHypothesis.of_formula_vector(formulas[row]) for row in order], signs)

    def _by_signs(self, formulas: list[FormulaHypothesis], signs: ElementSigns) -> list[FormulaHypothesis]:
        """`formulas` as the signs and their uses leave them: a formula without an element a filter's sign names is
        dropped, and one without an element a prior's sign names moves after the others, in their own order."""
        tests = self._sign_tests(signs)
        filters = [test for use, test in tests if use == FormulaSignUse.FILTER]
        priors = [test for use, test in tests if use == FormulaSignUse.PRIOR]
        kept = [formula for formula in formulas if all(test(formula.element_counts) for test in filters)]
        preferred = [all(test(formula.element_counts) for test in priors) for formula in kept]
        return [formula for formula, first in zip(kept, preferred, strict=True) if first] + [
            formula for formula, first in zip(kept, preferred, strict=True) if not first
        ]

    def _sign_tests(self, signs: ElementSigns) -> list[tuple[FormulaSignUse, Callable[[dict[str, int]], bool]]]:
        """For each sign the spectra show, its use and the test a formula's element counts must pass."""
        tests: list[tuple[FormulaSignUse, Callable[[dict[str, int]], bool]]] = []
        if signs.chlorine_or_bromine and self.config.partner_use != FormulaSignUse.OFF:
            tests.append((self.config.partner_use, lambda counts: bool(counts.get("Cl", 0) or counts.get("Br", 0))))
        if signs.bromine and self.config.bromide_use != FormulaSignUse.OFF:
            tests.append((self.config.bromide_use, lambda counts: bool(counts.get("Br", 0))))
        return tests


def _element_counts(formula: np.ndarray) -> dict[str, int]:
    """A formula vector's halogens the signs ask about."""
    return {"Cl": int(formula[CHLORINE]), "Br": int(formula[BROMINE])}


class RuleFormulaSelectorFactory(BaseFormulaSelectorFactory):
    """Makes the selector by rules for each run: the towers' selector over the run's database, the heteroatoms'
    prior of the same database, and PubChem's prior without the structures the run treats as absent."""

    def __init__(
        self,
        tower_formula_selector_factory: BaseFormulaSelectorFactory,
        formula_spectrum_scorer: FormulaSpectrumScorer,
        formula_enumerator: FormulaEnumerator,
        element_sign_reader: ElementSignReader,
        pubchem_structure_repository: PubchemStructureRepository | None,
        config: FormulaRuleConfig,
    ):
        if config.pubchem_weight > 0 and pubchem_structure_repository is None:
            raise ValueError("the selector by rules was asked for PubChem's prior and given no PubChem table")
        self.tower_formula_selector_factory = tower_formula_selector_factory
        self.formula_spectrum_scorer = formula_spectrum_scorer
        self.formula_enumerator = formula_enumerator
        self.element_sign_reader = element_sign_reader
        self.pubchem_structure_repository = pubchem_structure_repository
        self.config = config

    def selector(self, context: PoolContext) -> RuleFormulaSelector:
        weighted_priors: list[tuple[float, BaseFormulaPrior]] = []
        if self.config.composition_weight > 0:
            # About three seconds for a database of 750,000 structures, once a run.
            prior = CompositionFormulaPrior.of_structures(context.structure_index.smiles)
            weighted_priors.append((self.config.composition_weight, prior))
        if self.config.pubchem_weight > 0 and self.pubchem_structure_repository is not None:
            prior = PubchemFormulaPrior(self.pubchem_structure_repository, context.absent_structures)
            weighted_priors.append((self.config.pubchem_weight, prior))
        return RuleFormulaSelector(
            self.tower_formula_selector_factory.selector(context),
            self.formula_spectrum_scorer,
            self.formula_enumerator,
            self.element_sign_reader,
            weighted_priors,
            self.config,
        )
