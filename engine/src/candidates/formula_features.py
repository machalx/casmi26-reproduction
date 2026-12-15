
import math
from collections.abc import Sequence

import numpy as np

from src.candidates.base import BaseFormulaPrior
from src.candidates.datamodels import (
    FormulaCandidates,
    FormulaRankingConfig,
    MassEvidence,
    MoleculeMass,
    ScoredFormula,
)
from src.candidates.formula_bit_fit_scorer import FormulaBitFitScorer
from src.candidates.formula_spectrum_scorer import FormulaSpectrumScorer
from src.candidates.heteroatom_pattern_counts import HeteroatomPatternCounts
from src.chem.adduct import PROTON
from src.chem.formula import CARBON, FORMULA_ELEMENTS, HYDROGEN, FormulaEnumerator, formula_masses, formula_vector
from src.chem.formula import twice_rings_plus_double_bonds as twice_rdbe
from src.decoder.datamodels import FormulaHypothesis
from src.spectra.element_signs import ElementSignReader

CHLORINE, BROMINE = FORMULA_ELEMENTS.index("Cl"), FORMULA_ELEMENTS.index("Br")
COUNTED_ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
FORMULA_FEATURES = (
    "error_ppm",
    "abs_error_ppm",
    "error_z",
    "error_place",
    "window_formulas",
    "log_corpus",
    "corpus_place",
    "log_database",
    "tower_score",
    "tower_place",
    "tower_gap",
    "tower_formulas",
    *(f"n_{symbol}" for symbol in COUNTED_ELEMENTS),
    "charge",
    "twice_rdbe",
    "hydrogens_per_carbon",
    "heteroatoms_per_carbon",
    "explained",
    "log_ways",
    "neutral_mass",
    "positive_spectra",
    "negative_spectra",
    "uncertainty_ppm",
    "run_spread_ppm",
    "mode_gap_ppm",
    "bit_fit",
    "bit_rows",
)

BIT_FIT_FEATURES = ("bit_fit", "bit_rows")
# The features the first rankers (`fr-dev10k-w3`) were fitted on, in their order.
FIRST_FORMULA_FEATURES = FORMULA_FEATURES[: FORMULA_FEATURES.index("uncertainty_ppm") + 1]


class FormulaFeatureMaker:
    """Lists a molecule's candidate formulas and reads their features (`FORMULA_FEATURES`). The share of the peaks a
    formula explains is remembered for the last molecule asked about, so a second window costs no second scoring."""

    def __init__(
        self,
        formula_prior: BaseFormulaPrior,
        formula_enumerator: FormulaEnumerator,
        element_sign_reader: ElementSignReader,
        formula_spectrum_scorer: FormulaSpectrumScorer,
        config: FormulaRankingConfig,
        heteroatom_patterns: HeteroatomPatternCounts | None = None,
        formula_bit_fit_scorer: FormulaBitFitScorer | None = None,
    ):
        if config.known_patterns_only and heteroatom_patterns is None:
            raise ValueError("the known heteroatom patterns are read from the corpus' pattern counts: none given")
        self.formula_prior = formula_prior
        self.formula_enumerator = formula_enumerator
        self.element_sign_reader = element_sign_reader
        self.formula_spectrum_scorer = formula_spectrum_scorer
        self.config = config
        self.heteroatom_patterns = heteroatom_patterns
        self.formula_bit_fit_scorer = formula_bit_fit_scorer
        self._scored_evidence: MassEvidence | None = None
        self._scored: dict[bytes, tuple[float, float]] = {}

    def candidates(
        self,
        evidence: MassEvidence,
        mass: MoleculeMass,
        towers: Sequence[ScoredFormula],
        window_ppm: float | None = None,
    ) -> FormulaCandidates:
        """The candidates within `window_ppm` (the config's when None) of the molecule's mass, with their features."""
        neutral_mass = mass.neutral_mass
        vectors = self.formula_enumerator.formulas_within(neutral_mass, window_ppm or self.config.window_ppm)
        if len(vectors) and self.element_sign_reader.signs(evidence.measured_spectra).chlorine_or_bromine:
            vectors = vectors[(vectors[:, CHLORINE] + vectors[:, BROMINE]) > 0]
        if len(vectors) and self.config.known_patterns_only:
            vectors = vectors[self.heteroatom_patterns.counts(vectors) > 0]
        window_formulas = len(vectors)
        counts = self.formula_prior.structure_counts(vectors) if len(vectors) else np.zeros(0, dtype=np.int64)
        if self.config.uncounted_by_explained:
            uncounted = self._best_uncounted(evidence, mass, vectors, counts)
        else:
            # Of the uncounted, the nearest in mass (`formulas_within` lists the nearest first).
            uncounted = np.flatnonzero(counts == 0)[: self.config.uncounted]
        kept = np.sort(np.concatenate([np.flatnonzero(counts > 0), uncounted]))
        listed = [FormulaHypothesis.of_formula_vector(vector) for vector in vectors[kept]]
        if self.config.cations and len(vectors):
            listed += self._cations(vectors)
        formulas = list(dict.fromkeys([*listed, *(scored.formula for scored in towers)]))
        tower_of = {scored.formula: (place, scored) for place, scored in enumerate(towers, start=1)}
        candidate_vectors = [_vector(formula) for formula in formulas]
        readable = [row for row, vector in enumerate(candidate_vectors) if vector is not None]
        matrix = np.zeros((len(formulas), len(FORMULA_ELEMENTS)), dtype=np.int64)
        for row in readable:
            matrix[row] = candidate_vectors[row]
        corpus = np.full(len(formulas), np.nan)
        explained = np.full(len(formulas), np.nan)
        log_ways = np.full(len(formulas), np.nan)

        # first rankers read neutral formulas only.
        charges = np.array([formula.charge for formula in formulas], dtype=np.int64)
        scored_rows = readable if self.config.cations else [row for row in readable if charges[row] == 0]
        if scored_rows:
            corpus[scored_rows] = self.formula_prior.structure_counts(matrix[scored_rows])
            if evidence.spectra:
                neutral = matrix[scored_rows].copy()
                neutral[:, HYDROGEN] -= charges[scored_rows]
                explained[scored_rows], log_ways[scored_rows] = self._explained(evidence, neutral)
        masses = np.array([formula.exact_mass for formula in formulas])
        if self.config.cations:
            masses = masses - charges * PROTON
        errors = (masses - neutral_mass) / neutral_mass * 1e6
        best_tower = towers[0].tower_score if towers else np.nan
        features = np.full((len(formulas), len(FORMULA_FEATURES)), np.nan)
        column = {name: position for position, name in enumerate(FORMULA_FEATURES)}
        features[:, column["error_ppm"]] = errors
        features[:, column["abs_error_ppm"]] = np.abs(errors)
        features[:, column["error_z"]] = np.abs(errors) / mass.uncertainty_ppm
        features[:, column["error_place"]] = _places(np.abs(errors))
        features[:, column["window_formulas"]] = window_formulas
        features[:, column["log_corpus"]] = np.log10(1 + corpus)
        features[:, column["corpus_place"]] = _places(-np.nan_to_num(corpus, nan=-1.0))
        for row, formula in enumerate(formulas):
            place, scored = tower_of.get(formula, (None, None))
            features[row, column["log_database"]] = math.log10(1 + (scored.structures if scored else 0))
            if scored is not None:
                features[row, column["tower_score"]] = scored.tower_score
                features[row, column["tower_place"]] = place
                features[row, column["tower_gap"]] = best_tower - scored.tower_score
        features[:, column["tower_formulas"]] = len(towers)
        for symbol in COUNTED_ELEMENTS:
            features[:, column[f"n_{symbol}"]] = matrix[:, FORMULA_ELEMENTS.index(symbol)]
        features[:, column["charge"]] = charges
        carbon_counts, hydrogen_counts = matrix[:, CARBON], matrix[:, HYDROGEN]
        carbons = np.maximum(carbon_counts, 1)
        heteroatoms = matrix.sum(axis=1) - carbon_counts - hydrogen_counts
        features[:, column["twice_rdbe"]] = twice_rdbe(matrix)
        features[:, column["hydrogens_per_carbon"]] = hydrogen_counts / carbons
        features[:, column["heteroatoms_per_carbon"]] = heteroatoms / carbons
        unreadable = [row for row in range(len(formulas)) if candidate_vectors[row] is None]
        element_columns = [column[name] for name in FORMULA_FEATURES if name.startswith("n_")]
        element_columns += [column["twice_rdbe"], column["hydrogens_per_carbon"], column["heteroatoms_per_carbon"]]
        features[np.ix_(unreadable, element_columns)] = np.nan
        features[:, column["explained"]] = explained
        features[:, column["log_ways"]] = log_ways
        features[:, column["neutral_mass"]] = neutral_mass
        features[:, column["positive_spectra"]] = mass.positive_spectra
        features[:, column["negative_spectra"]] = mass.negative_spectra
        features[:, column["uncertainty_ppm"]] = mass.uncertainty_ppm
        features[:, column["run_spread_ppm"]] = np.nan if mass.run_spread_ppm is None else mass.run_spread_ppm
        features[:, column["mode_gap_ppm"]] = np.nan if mass.mode_gap_ppm is None else mass.mode_gap_ppm
        if self.formula_bit_fit_scorer is not None and formulas:
            fits, rows = self.formula_bit_fit_scorer.fits(evidence, formulas)
            features[:, column["bit_fit"]], features[:, column["bit_rows"]] = relative_fits(fits, rows)
        return FormulaCandidates(formulas=formulas, features=features)

    def _best_uncounted(
        self, evidence: MassEvidence, mass: MoleculeMass, vectors: np.ndarray, counts: np.ndarray
    ) -> np.ndarray:
        """The rows of `vectors` of the uncounted formulas kept: of those within `uncounted_uncertainties` of the
        molecule's uncertainty, the nearest `uncounted_scored`, the `uncounted` best by the share of the peaks they
        explain (a tie to the nearer). Without a spectrum, the nearest."""
        if not len(vectors):
            return np.zeros(0, dtype=np.int64)
        errors = np.abs(formula_masses(vectors) - mass.neutral_mass) / mass.neutral_mass * 1e6
        limit = self.config.uncounted_uncertainties * mass.uncertainty_ppm
        near = np.flatnonzero((counts == 0) & (errors <= limit))[: self.config.uncounted_scored]
        if not len(near) or not evidence.spectra:
            return near[: self.config.uncounted]
        explained, _ = self._explained(evidence, vectors[near])
        # `near` is nearest first, so a stable sort keeps the nearer of two that explain as much.
        best = np.argsort(-explained, kind="stable")[: self.config.uncounted]
        return near[best]

    def _cations(self, vectors: np.ndarray) -> list[FormulaHypothesis]:
        """Each neutral formula of the window with a hydrogen more, as a cation, where a corpus structure has its
        atoms."""
        cations = vectors.copy()
        cations[:, HYDROGEN] += 1
        counted = cations[self.formula_prior.structure_counts(cations) > 0]
        return [FormulaHypothesis.of_formula_vector(vector).model_copy(update={"charge": 1}) for vector in counted]

    def _explained(self, evidence: MassEvidence, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The share of the peaks each neutral formula explains and its mean log2 ways, remembered for the molecule."""
        if evidence is not self._scored_evidence:
            self._scored_evidence, self._scored = evidence, {}
        keys = [vector.tobytes() for vector in np.asarray(vectors, dtype=np.int64)]
        missing = [row for row, key in enumerate(keys) if key not in self._scored]
        if missing:
            scores = self.formula_spectrum_scorer.scores(evidence, np.asarray(vectors)[missing])
            for row, share, ways in zip(missing, scores.explained, scores.log_ways, strict=True):
                self._scored[keys[row]] = (float(share), float(ways))
        found = np.array([self._scored[key] for key in keys], dtype=float).reshape(-1, 2)
        return found[:, 0], found[:, 1]


def relative_fits(fits: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    held = np.isfinite(fits)
    relative = fits - np.max(fits[held]) if held.any() else np.full(len(fits), np.nan)
    return relative, np.log10(1 + np.asarray(rows, dtype=np.float64))


def _vector(formula: FormulaHypothesis) -> np.ndarray | None:
    """A hypothesis as a formula vector; None for one of an element outside the formula vectors'."""
    try:
        return formula_vector({**formula.element_counts, "H": formula.hydrogens})
    except ValueError:
        return None


def _places(values: np.ndarray) -> np.ndarray:
    """Each value's place, 1 for the smallest; a tie shares the better place."""
    if not len(values):
        return np.zeros(0)
    order = np.sort(values)
    return np.searchsorted(order, values, side="left") + 1.0
