
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from src.common.run_timer import NO_TIMER, RunTimer
from src.forward.base import BaseSpectrumPredictor
from src.forward.datamodels import (
    GENERATOR_ADDUCTS,
    GeneratedSpectrum,
    MatchConfig,
    PeakEvidence,
    SpectrumCondition,
    SpectrumPeaks,
)
from src.forward.match_score import MeasuredPeaks, landed_shares
from src.spectra.datamodels import Spectrum
from src.towers.base import BaseStructureScorer

_DIRECT_ADDUCTS = frozenset(GENERATOR_ADDUCTS)


def spectrum_condition(spectrum: Spectrum) -> SpectrumCondition:
    return SpectrumCondition(adduct=spectrum.adduct, acquisition=spectrum.acquisition)


def condition_scan_weights(
    conditions: Sequence[SpectrumCondition],
    peak_counts: Sequence[int],
    config: MatchConfig,
) -> tuple[np.ndarray, bool]:
    """Per-scan weights summing to 1.0 and whether the weighting reduces exactly to the legacy unweighted     condition-mean path (`np.mean([np.mean(values) for values in by_condition.values()])`)."""
    n_scans = len(conditions)
    if n_scans != len(peak_counts):
        raise ValueError(f"conditions ({n_scans}) and peak_counts ({len(peak_counts)}) must have the same length")
    if n_scans == 0:
        return np.zeros(0, dtype=np.float64), True

    cap = config.peak_weight_cap
    richness = (
        np.ones(n_scans, dtype=np.float64)
        if cap is None
        else np.minimum(np.asarray(peak_counts, dtype=np.float64), float(cap))
    )
    if np.any(richness <= 0.0):
        raise ValueError("voting spectra must have at least one cleaned peak")

    distinct: list[SpectrumCondition] = []
    cond_indices: dict[SpectrumCondition, list[int]] = {}
    for idx, condition in enumerate(conditions):
        if condition not in cond_indices:
            distinct.append(condition)
            cond_indices[condition] = []
        cond_indices[condition].append(idx)

    has_direct = any(condition.adduct in _DIRECT_ADDUCTS for condition in distinct)
    nd_weight = config.nondirect_condition_weight
    cond_weights = np.empty(len(distinct), dtype=np.float64)
    cond_mults = np.empty(len(distinct), dtype=np.float64)
    for c_idx, condition in enumerate(distinct):
        idxs = cond_indices[condition]
        mean_richness = float(richness[idxs].mean())
        mult = 1.0 if (nd_weight is None or not has_direct or condition.adduct in _DIRECT_ADDUCTS) else float(nd_weight)
        cond_mults[c_idx] = mult
        cond_weights[c_idx] = mean_richness * mult

    cond_total = float(cond_weights.sum())
    if cond_total <= 0.0:
        cond_shares = np.full(len(distinct), 1.0 / len(distinct), dtype=np.float64)
    else:
        cond_shares = cond_weights / cond_total

    weights = np.zeros(n_scans, dtype=np.float64)
    for c_idx, condition in enumerate(distinct):
        idxs = cond_indices[condition]
        local = richness[idxs]
        weights[idxs] = cond_shares[c_idx] * (local / float(local.sum()))

    is_legacy_unweighted = bool(
        (cap is None or float(np.ptp(richness)) == 0.0) and (nd_weight is None or float(np.ptp(cond_mults)) == 0.0)
    )
    return weights, is_legacy_unweighted


class ForwardMatchScorer(BaseStructureScorer):
    """Scores a structure by how well its predicted spectra match the measured ones."""

    def __init__(
        self,
        predictor: BaseSpectrumPredictor,
        config: MatchConfig,
        run_timer: RunTimer = NO_TIMER,
        fallback_predictor: BaseSpectrumPredictor | None = None,
    ):
        self.predictor = predictor
        self.config = config
        # Told the seconds of the generated spectra (`:network`) and of their match (`:match`), as parts of the

        self.run_timer = run_timer
        # Optional secondary predictor handling ONLY conditions unsupported by `self.predictor` (e.g. an all-adducts
        # network covering non-direct adducts without diluting the primary direct-ion predictor).
        self.fallback_predictor = fallback_predictor

    def _supports(self, condition: SpectrumCondition) -> bool:
        if self.predictor.supports(condition):
            return True
        return self.fallback_predictor is not None and self.fallback_predictor.supports(condition)

    def _voting_entries(self, spectra: Sequence[Spectrum]) -> list[tuple[Spectrum, SpectrumCondition, MeasuredPeaks]]:
        voting: list[tuple[Spectrum, SpectrumCondition, MeasuredPeaks]] = []
        for spectrum in spectra:
            condition = spectrum_condition(spectrum)
            measured = MeasuredPeaks.of(spectrum, self.config)
            if self._supports(condition) and not measured.empty:
                voting.append((spectrum, condition, measured))
        if self.config.nondirect_condition_weight == 0.0 and any(
            condition.adduct in _DIRECT_ADDUCTS for _, condition, _ in voting
        ):
            voting = [entry for entry in voting if entry[1].adduct in _DIRECT_ADDUCTS]
        return voting

    def _generate_for_conditions(
        self,
        structures: Sequence[str],
        conditions: Sequence[SpectrumCondition],
    ) -> list[list[GeneratedSpectrum | None]]:
        if self.fallback_predictor is None:
            return self.predictor.generated(structures, conditions)
        primary_pos: list[int] = []
        primary_conds: list[SpectrumCondition] = []
        fallback_pos: list[int] = []
        fallback_conds: list[SpectrumCondition] = []
        for idx, condition in enumerate(conditions):
            if self.predictor.supports(condition):
                primary_pos.append(idx)
                primary_conds.append(condition)
            else:
                fallback_pos.append(idx)
                fallback_conds.append(condition)
        if not fallback_conds:
            return self.predictor.generated(structures, conditions)
        if not primary_conds:
            return self.fallback_predictor.generated(structures, conditions)
        primary_gen = self.predictor.generated(structures, primary_conds)
        fallback_gen = self.fallback_predictor.generated(structures, fallback_conds)
        n_cond = len(conditions)
        merged: list[list[GeneratedSpectrum | None]] = []
        for row_p, row_f in zip(primary_gen, fallback_gen, strict=True):
            row: list[GeneratedSpectrum | None] = [None] * n_cond
            for local_i, global_i in enumerate(primary_pos):
                row[global_i] = row_p[local_i]
            for local_i, global_i in enumerate(fallback_pos):
                row[global_i] = row_f[local_i]
            merged.append(row)
        return merged

    def explained(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray | None:
        """Each structure's forward score; None when no spectrum can vote (a supported adduct and peaks left after
        the cleaning). A structure the predictor can't read scores 0."""
        return self.explained_by_peak(spectra, structures)[0]

    def voting_spectra(self, spectra: Sequence[Spectrum]) -> list[Spectrum]:
        """The spectra that can vote: of a condition the predictor (or `fallback_predictor`) supports, with peaks left
        after cleaning (excluding non-direct scans when `nondirect_condition_weight == 0.0` and direct scans vote)."""
        return [spectrum for spectrum, _, _ in self._voting_entries(spectra)]

    def scan_weights(self, spectra: Sequence[Spectrum]) -> np.ndarray | None:
        """Each voting spectrum's effective weight (summing to 1.0) in `explained`, in voting order; None when no
        spectrum can vote."""
        voting = self._voting_entries(spectra)
        if not voting:
            return None
        weights, _ = condition_scan_weights(
            [condition for _, condition, _ in voting],
            [len(measured.mzs) for _, _, measured in voting],
            self.config,
        )
        return weights

    def explained_by_peak(
        self, spectra: Sequence[Spectrum], structures: Sequence[str]
    ) -> tuple[np.ndarray | None, PeakEvidence | None]:
        voting = self._voting_entries(spectra)
        if not voting:
            return None, None
        # One generated spectrum a distinct condition.
        conditions: list[SpectrumCondition] = []
        position: dict[SpectrumCondition, int] = {}
        for _, condition, _ in voting:
            if condition not in position:
                position[condition] = len(conditions)
                conditions.append(condition)
        weights, is_legacy_unweighted = condition_scan_weights(
            [condition for _, condition, _ in voting],
            [len(measured.mzs) for _, _, measured in voting],
            self.config,
        )
        with self.run_timer.stage(":network"):
            generated = self._generate_for_conditions(structures, conditions)
        landed = [np.zeros((len(structures), len(measured.mzs))) for _, _, measured in voting]
        scores = np.zeros(len(structures))
        readable = np.zeros(len(structures), dtype=bool)
        with self.run_timer.stage(":match"):
            for index, row in enumerate(generated):
                if is_legacy_unweighted:
                    by_condition: dict[int, list[float]] = defaultdict(list)
                    for place, (_, condition, measured) in enumerate(voting):
                        spectrum = row[position[condition]]
                        if spectrum is not None:
                            readable[index] = True
                            landed[place][index] = landed_shares(measured, spectrum, self.config)
                        by_condition[position[condition]].append(
                            float(np.sqrt(measured.shares * landed[place][index]).sum())
                        )
                    scores[index] = float(np.mean([np.mean(values) for values in by_condition.values()]))
                else:
                    scan_matches = np.empty(len(voting), dtype=np.float64)
                    for place, (_, condition, measured) in enumerate(voting):
                        spectrum = row[position[condition]]
                        if spectrum is not None:
                            readable[index] = True
                            landed[place][index] = landed_shares(measured, spectrum, self.config)
                        scan_matches[place] = float(np.sqrt(measured.shares * landed[place][index]).sum())
                    scores[index] = float(scan_matches @ weights)
        evidence = PeakEvidence(
            spectra=tuple(
                SpectrumPeaks(
                    spectrum_id=spectrum.spectrum_id,
                    condition=condition,
                    precursor_mz=float(spectrum.precursor_mz),
                    mzs=measured.mzs,
                    shares=measured.shares,
                )
                for spectrum, condition, measured in voting
            ),
            landed=tuple(landed),
            generated=readable,
        )
        return scores, evidence

    def scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray:
        explained = self.explained(spectra, structures)
        return np.zeros(len(structures)) if explained is None else explained
