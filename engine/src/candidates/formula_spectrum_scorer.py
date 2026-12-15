
import numpy as np
from pydantic import ConfigDict

from src.candidates.datamodels import FormulaScoringConfig, MassEvidence
from src.chem.adduct import Adduct
from src.chem.formula import formula_vector
from src.chem.fragment_formula import FragmentExplainer
from src.common.datamodels import FrozenModel
from src.spectra.datamodels import Spectrum

# The shifts of a peak's heavier isotopes: one 13C, two 13C, 37Cl and 81Br.
ISOTOPE_SHIFTS = (1.0033548, 2.0067096, 1.9970499, 1.9979534)


class ScoredPeaks(FrozenModel):
    """The peaks of a molecule's spectra of one adduct that are scored, with their weights."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    adduct: Adduct
    mzs: np.ndarray
    weights: np.ndarray


class FormulaScores(FrozenModel):
    """For each formula scored: the share of the peaks' weight it explains, and the mean over the peaks it explains
    (by weight) of log2 of the number of its parts that do. 0 and 0 for a molecule without a peak to score."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    explained: np.ndarray
    log_ways: np.ndarray


class FormulaSpectrumScorer:
    """Scores neutral formulas by the share of a molecule's spectra their parts explain."""

    def __init__(self, fragment_explainer: FragmentExplainer, config: FormulaScoringConfig):
        self.fragment_explainer = fragment_explainer
        self.config = config

    def scores(self, evidence: MassEvidence, formulas: np.ndarray) -> FormulaScores:
        """The scores of `formulas` (formula vectors, one a row) against the measured spectra of `evidence`."""
        formulas = np.asarray(formulas, dtype=np.int64).reshape(-1, formula_vector({}).size)
        peak_groups = self.scored_peaks(evidence)
        total = sum(float(group.weights.sum()) for group in peak_groups)
        explained = np.zeros(len(formulas))
        weighted_log_ways = np.zeros(len(formulas))
        if total <= 0:
            return FormulaScores(explained=explained, log_ways=weighted_log_ways)
        for group in peak_groups:
            adduct_atoms = formula_vector(group.adduct.atom_change)
            for row, formula in enumerate(formulas):
                found = self.fragment_explainer.explanations(
                    formula + adduct_atoms,
                    group.adduct.charge,
                    group.mzs,
                    self.config.peak_tolerance_ppm,
                    self.config.peak_tolerance,
                    self.config.valid_parts_only,
                    self.config.loss_molecules,
                )
                credit = np.where(found.closed > 0, 1.0, np.where(found.radical > 0, self.config.radical_weight, 0.0))
                ways = np.where(found.closed > 0, found.closed, found.radical)
                explained[row] += float(group.weights @ credit)
                weighted_log_ways[row] += float((group.weights * credit) @ np.log2(np.maximum(ways, 1)))
        log_ways = np.divide(weighted_log_ways, explained, out=np.zeros_like(explained), where=explained > 0)
        return FormulaScores(explained=explained / total, log_ways=log_ways)

    def scored_peaks(self, evidence: MassEvidence) -> list[ScoredPeaks]:
        """The molecule's scored peaks, by adduct in the order the adducts first appear: the strongest `peaks` of
        all of them."""
        by_adduct: dict[str, tuple[Adduct, list[np.ndarray], list[np.ndarray]]] = {}
        for spectrum, adduct in zip(evidence.measured_spectra, evidence.adducts, strict=True):
            mzs, shares = self._spectrum_peaks(spectrum)
            entry = by_adduct.setdefault(adduct.name, (adduct, [], []))
            entry[1].append(mzs)
            entry[2].append(shares)
        merged = [
            (adduct, *self._merged(np.concatenate(mzs), np.concatenate(shares)))
            for adduct, mzs, shares in by_adduct.values()
        ]
        weights = (
            np.concatenate([shares for _, _, shares in merged]) ** self.config.intensity_power
            if merged
            else np.zeros(0)
        )
        # The strongest peaks over all adducts; a tie goes to the earlier peak, so the choice is deterministic.
        kept = np.zeros(len(weights), dtype=bool)
        kept[np.argsort(-weights, kind="stable")[: self.config.peaks]] = True
        groups, start = [], 0
        for adduct, mzs, _ in merged:
            chosen = kept[start : start + len(mzs)]
            if chosen.any():
                groups.append(
                    ScoredPeaks(adduct=adduct, mzs=mzs[chosen], weights=weights[start : start + len(mzs)][chosen])
                )
            start += len(mzs)
        return groups

    def _spectrum_peaks(self, spectrum: Spectrum) -> tuple[np.ndarray, np.ndarray]:
        """One spectrum's peaks below the precursor, sorted by m/z, each as a share of the largest peak, its heavier
        isotopes left out."""
        mzs = np.asarray(spectrum.mzs, dtype=np.float64)
        intensities = np.asarray(spectrum.intensities, dtype=np.float64)
        keep = np.isfinite(mzs) & np.isfinite(intensities) & (mzs > 0) & (intensities > 0)
        mzs, intensities = mzs[keep], intensities[keep]
        if not len(mzs):
            return mzs, intensities
        order = np.argsort(mzs, kind="stable")
        mzs, shares = mzs[order], intensities[order] / intensities.max()
        isotope = np.zeros(len(mzs), dtype=bool)
        if self.config.drop_isotope_peaks:
            for shift in ISOTOPE_SHIFTS:
                lowest = np.searchsorted(mzs, mzs - shift - self.config.isotope_tolerance, side="left")
                highest = np.searchsorted(mzs, mzs - shift + self.config.isotope_tolerance, side="right")
                for place in np.flatnonzero(highest > lowest):
                    parent = shares[lowest[place] : highest[place]].max()
                    isotope[place] |= parent >= self.config.isotope_parent_share * shares[place]
        below = mzs < spectrum.precursor_mz - self.config.precursor_window
        return mzs[below & ~isotope], shares[below & ~isotope]

    def _merged(self, mzs: np.ndarray, shares: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Peaks within `merge_tolerance_ppm` of their neighbour as one, at the m/z of its strongest and with its
        highest share."""
        if not len(mzs):
            return mzs, shares
        order = np.argsort(mzs, kind="stable")
        mzs, shares = mzs[order], shares[order]
        new_peak = np.r_[True, np.diff(mzs) > mzs[1:] * self.config.merge_tolerance_ppm * 1e-6]
        starts = np.flatnonzero(new_peak)
        merged_mzs, merged_shares = [], []
        for start, end in zip(starts, np.r_[starts[1:], len(mzs)], strict=True):
            strongest = start + int(np.argmax(shares[start:end]))
            merged_mzs.append(mzs[strongest])
            merged_shares.append(shares[strongest])
        return np.array(merged_mzs), np.array(merged_shares)
