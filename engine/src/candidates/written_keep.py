
import math
from collections.abc import Mapping, Sequence

import numpy as np

from src.candidates.datamodels import WrittenEncoderKeepConfig, WrittenFormulaKeepConfig
from src.decoder.datamodels import WrittenStructure
from src.decoder.ensemble import DEFAULT_ZIPF_ALPHA, DEFAULT_ZIPF_C, zipf_calibrated

DEFAULT_BEAM_EXPONENT = 0.6
DEFAULT_MIN_BEAM_WIDTH = 12


def written_formulas[Formula](
    ranked: Sequence[tuple[Formula, float]], count: int, keep: WrittenFormulaKeepConfig | None
) -> list[tuple[Formula, float]]:
    """Of the ranked formulas (the likeliest first, each with its probability), the first `count`, less those under
    the keep rule's threshold and (when `cumulative_threshold` is set) past the nucleus cumulative probability cutoff;
    the first is always written, and a NaN probability passes. Example: probabilities 0.62, 0.30 and 0.05 at
    threshold 0.1 write the first two; 0.04, 0.03 and 0.02 write the first alone."""
    first = list(ranked[:count])
    if keep is None:
        return first
    if keep.threshold > 0.0:
        first = [
            (formula, probability)
            for place, (formula, probability) in enumerate(first)
            if place == 0 or math.isnan(probability) or probability >= keep.threshold
        ]
    if keep.cumulative_threshold is not None and len(first) > 1:
        kept: list[tuple[Formula, float]] = []
        cumulative = 0.0
        for place, (formula, probability) in enumerate(first):
            if place > 0 and cumulative >= keep.cumulative_threshold and not math.isnan(probability):
                break
            kept.append((formula, probability))
            if not math.isnan(probability):
                cumulative += max(probability, 0.0)
        return kept
    return first


def formula_beam_widths(probabilities: Sequence[float], keep: WrittenFormulaKeepConfig | None) -> list[int] | None:
    """Adaptive per-formula beam widths summing to at most `keep.beam_budget` via bounded Lagrange water-filling
    `B_j = clip(scale * P(f_j)^gamma, min_beam_width, max_beam_width)`. Returns None when `beam_budget` is unset."""
    if keep is None or keep.beam_budget is None or not probabilities:
        return None
    n = len(probabilities)
    budget = keep.beam_budget
    exponent = DEFAULT_BEAM_EXPONENT if keep.beam_exponent is None else keep.beam_exponent
    raw_min = DEFAULT_MIN_BEAM_WIDTH if keep.min_beam_width is None else keep.min_beam_width
    raw_max = budget if keep.max_beam_width is None else min(keep.max_beam_width, budget)
    lo = min(raw_min, raw_max, max(1, budget // n))
    hi = max(lo, raw_max)
    target_total = min(budget, n * hi)
    if any(not math.isfinite(p) for p in probabilities):
        weights = [1.0] * n
    else:
        weights = [max(p, keep.probability_floor) ** exponent for p in probabilities]

    fixed: dict[int, int] = {}
    free = list(range(n))
    while free:
        remaining = target_total - sum(fixed.values())
        w_sum = sum(weights[i] for i in free)
        if w_sum <= 0.0:
            ideals = {i: remaining / len(free) for i in free}
        else:
            ideals = {i: remaining * weights[i] / w_sum for i in free}
        below = [i for i in free if ideals[i] < lo]
        above = [i for i in free if ideals[i] > hi]
        if below:
            for i in below:
                fixed[i] = lo
            free = [i for i in free if i not in fixed]
            continue
        if above:
            for i in above:
                fixed[i] = hi
            free = [i for i in free if i not in fixed]
            continue
        floors = {i: max(lo, min(hi, math.floor(ideals[i]))) for i in free}
        leftover = remaining - sum(floors.values())
        order = sorted(free, key=lambda i: (-(ideals[i] - floors[i]), -weights[i], i))
        for i in order:
            if leftover <= 0:
                break
            if floors[i] < hi:
                floors[i] += 1
                leftover -= 1
        fixed.update(floors)
        break
    return [fixed[i] for i in range(n)]


def calibrated_written(
    written: Sequence[Sequence[WrittenStructure]], keep: WrittenFormulaKeepConfig | None
) -> list[list[WrittenStructure]]:
    """Apply optional score calibration (`keep.score_calibration == 'zipf'`) per formula before merging across
    formulas; no-op when unset or `'raw'`."""
    if keep is None or keep.score_calibration != "zipf":
        return [list(structures) for structures in written]
    c = DEFAULT_ZIPF_C if keep.zipf_c is None else keep.zipf_c
    alpha = DEFAULT_ZIPF_ALPHA if keep.zipf_alpha is None else keep.zipf_alpha
    return [zipf_calibrated(structures, c=c, alpha=alpha) for structures in written]


def formula_term(probability: float, keep: WrittenFormulaKeepConfig | None) -> float:
    """What a structure's formula adds to its log-probability: the weight times the log of the formula's probability
    (floored), 0 without a rule, at weight 0 or for a NaN probability. Example: weight 1 and 0.06 give -2.81."""
    if keep is None or keep.weight == 0.0 or math.isnan(probability):
        return 0.0
    return keep.weight * math.log(max(probability, keep.probability_floor))


def merge_formula_terms(probabilities: Sequence[float], keep: WrittenFormulaKeepConfig | None) -> list[float] | None:
    """Per-formula keep terms for `merged_written` when `keep.merge_by_total_score` is enabled, else None."""
    if keep is None or not keep.merge_by_total_score:
        return None
    return [formula_term(probability, keep) for probability in probabilities]


def merged_written(
    written: Sequence[Sequence[WrittenStructure]],
    probabilities: Sequence[float] | None = None,
    keep: WrittenFormulaKeepConfig | None = None,
    *,
    formula_terms: Sequence[float] | None = None,
) -> tuple[dict[str, float], dict[str, int]]:
    """The structures written for each formula (one list a formula, in the formulas' order), merged by SMILES at the     best log-probability, and the place (from 0) of the formula that wrote each at it."""
    best: dict[str, float] = {}
    place_of: dict[str, int] = {}
    if formula_terms is not None:
        if len(formula_terms) != len(written):
            raise ValueError(
                f"formula_terms length ({len(formula_terms)}) must match written formulas ({len(written)})"
            )
        terms = list(formula_terms)
    elif keep is not None and keep.merge_by_total_score and probabilities is not None:
        terms = [formula_term(probability, keep) for probability in probabilities]
    else:
        terms = None

    if terms is not None:
        best_total: dict[str, float] = {}
        for place, structures in enumerate(written):
            term = terms[place] if place < len(terms) else 0.0
            for structure in structures:
                total = structure.log_probability + term
                if total > best_total.get(structure.smiles, float("-inf")):
                    best_total[structure.smiles] = total
                    best[structure.smiles] = structure.log_probability
                    place_of[structure.smiles] = place
        return best, place_of

    for place, structures in enumerate(written):
        for structure in structures:
            if structure.log_probability > best.get(structure.smiles, float("-inf")):
                best[structure.smiles] = structure.log_probability
                place_of[structure.smiles] = place
    return best, place_of


def kept_order(best: Mapping[str, float], terms: Mapping[str, float] | None = None) -> list[str]:
    """The structures, the best first by log-probability plus each one's formula term (`formula_term`), a tie to the
    SMILES. Without terms (or all 0) it is the writer's own order, the most probable first."""
    if not terms:
        return sorted(best, key=lambda smiles: (-best[smiles], smiles))
    return sorted(best, key=lambda smiles: (-(best[smiles] + terms.get(smiles, 0.0)), smiles))


def fingerprint_order(writer_scores: np.ndarray, fingerprint_scores: np.ndarray | None) -> np.ndarray:
    """Return candidate indices, combining the two scores at equal within-molecule scale."""
    if fingerprint_scores is None or len(writer_scores) < 2:
        return np.arange(len(writer_scores))
    if fingerprint_scores.shape != writer_scores.shape:
        raise ValueError("Fingerprint and writer scores must describe the same candidates")
    if not np.isfinite(writer_scores).all() or not np.isfinite(fingerprint_scores).all():
        raise ValueError("Writer reranking requires finite scores")
    fingerprint_spread = fingerprint_scores.std()
    if fingerprint_spread == 0:
        return np.arange(len(writer_scores))
    combined = (fingerprint_scores - fingerprint_scores.mean()) / fingerprint_spread
    writer_spread = writer_scores.std()
    if writer_spread > 0:
        combined += (writer_scores - writer_scores.mean()) / writer_spread
    return np.argsort(-combined, kind="stable")


def within_molecule_z(values: np.ndarray) -> np.ndarray:
    """One signal over a molecule's structures as z-scores (the mean and the population deviation of its finite
    values); a structure without a finite value, and every structure of a signal that is constant or has fewer than
    two finite values, gets 0. Example: (1, 3, NaN) gives (-1, 1, 0)."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    z = np.zeros(len(values))
    if finite.sum() < 2:
        return z
    # A flat signal by equality, not by its deviation: the mean of equal floats can differ from them in the last bit.
    if np.ptp(values[finite]) == 0:
        return z
    z[finite] = (values[finite] - values[finite].mean()) / values[finite].std()
    return z


def combined_keep_order(signals: Sequence[np.ndarray]) -> np.ndarray:
    """The combined keeper's order (arm WK) of one molecule's structures, given in the keep order: their indices, the
    best first by the sum of each signal's `within_molecule_z`, equal sums in the given order. Every signal is one
    number a structure, higher is better. Example: keep scores (-2, -4, -6) and judge (0.1, 0.5, 0.3) sum to
    (0, 1.22, -1.22): the order is 1, 0, 2."""
    if not signals:
        raise ValueError("the combined keeper reads at least one signal")
    count = len(signals[0])
    if any(len(signal) != count for signal in signals):
        raise ValueError("every signal of the combined keeper scores the same structures")
    total = np.zeros(count)
    for signal in signals:
        total += within_molecule_z(signal)
    return np.argsort(-total, kind="stable")


def encoder_kept_order(
    ordered: Sequence[str], scores: Mapping[str, float], terms: Mapping[str, float] | None = None
) -> list[str]:
    terms = terms or {}
    kept_scores = [scores.get(smiles, math.nan) + terms.get(smiles, 0.0) for smiles in ordered]

    def sort_key(place: int) -> tuple[bool, float, int]:
        unscored = math.isnan(kept_scores[place])
        return unscored, 0.0 if unscored else -kept_scores[place], place

    return [ordered[place] for place in sorted(range(len(ordered)), key=sort_key)]


def keeper_terms(
    best: Mapping[str, float],
    place_of: Mapping[str, int],
    probabilities: Sequence[float],
    keeper: WrittenEncoderKeepConfig | None,
) -> dict[str, float]:
    """Each structure's terms beside the encoder's score in the keeper: `keeper.formula_weight` x log P(formula) (by
    `formula_term`) plus `keeper.writer_weight` x the writer's log-probability `best`; empty when both are 0.
    Example: weights 1 and 0.1, P 0.9 and a log-probability of -20: ln 0.9 - 2.0 = -2.11."""
    formula = structure_terms(place_of, probabilities, keeper.formula_keep if keeper is not None else None)
    writer_weight = keeper.writer_weight if keeper is not None else 0.0
    if not formula and writer_weight == 0.0:
        return {}
    return {smiles: formula.get(smiles, 0.0) + writer_weight * value for smiles, value in best.items()}


def structure_terms(
    place_of: Mapping[str, int], probabilities: Sequence[float], keep: WrittenFormulaKeepConfig | None
) -> dict[str, float]:
    """Each structure's formula term, from the place of the formula that wrote it and the written formulas'
    probabilities in their order; empty when no structure's term differs from 0."""
    terms = [formula_term(probability, keep) for probability in probabilities]
    if not any(terms):
        return {}
    return {smiles: terms[place] for smiles, place in place_of.items()}
