
import logging
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch

from src.candidates.datamodels import MassEvidence
from src.candidates.repository.derivative_fragments_repository import DerivativeFragmentsRepository
from src.common.run_timer import NO_TIMER, RunTimer
from src.round_trip_encoder.datamodels import SpectrumAggregation
from src.round_trip_encoder.fragment_leg import (
    formula_mass,
    one_bond_fragments,
    stored_one_bond_fragments,
    two_bond_fragments,
)
from src.round_trip_encoder.scorer import (
    MeanRoundTripScorer,
    RoundTripScorer,
    same_fragment_leg,
    same_structure_side,
)
from src.spectra.datamodels import Spectrum
from src.spectra.fragment_peaks import FULL_WEIGHT_PEAKS, fragment_peak_count

logger = logging.getLogger(__name__)

# What lifts the rescored structures over the rest: a whole score is a few tens at most (cos / 0.05 + the leg).
RESCORED_GAP = 1e6

DIRECT_ADDUCTS = frozenset(("[M+H]+", "[M-H]-"))


def _compatible_on_bits(
    target: object,
    source: object,
    precomputed_on_bits: Sequence[np.ndarray | None] | None,
) -> Sequence[np.ndarray | None] | None:
    """Reuse `precomputed_on_bits` across scorers only when their Morgan fingerprinters match `(radius, size)`."""
    if precomputed_on_bits is None:
        return None
    if target is source:
        return precomputed_on_bits
    fp_target = getattr(target, "structure_fingerprinter", None)
    fp_source = getattr(source, "structure_fingerprinter", None)
    if (
        fp_target is not None
        and fp_source is not None
        and fp_target.radius == fp_source.radius
        and fp_target.size == fp_source.size
    ):
        return precomputed_on_bits
    return None


def _readable_spectra(scorer: object, spectra: Sequence[Spectrum]) -> list[Spectrum]:
    adducts = getattr(scorer, "adducts", None)
    if adducts is None:
        return list(spectra)
    return [spectrum for spectrum in spectra if spectrum.adduct in adducts]


def _branch_raw_weight(scorer: object, spectra: Sequence[Spectrum]) -> tuple[float, int]:
    """Full-scan-equivalent weight and readable scan count for a routed spectrum branch.

    Under `SpectrumAggregation.MEAN` each readable scan weighs 1.0; under `PEAK_WEIGHTED` each readable scan weighs
    `min(fragment_peak_count, FULL_WEIGHT_PEAKS) / FULL_WEIGHT_PEAKS` in `[0, 1]`, keeping weights on one unit scale
    even if two routed scorers use different aggregations.
    """
    readable = _readable_spectra(scorer, spectra)
    count = len(readable)
    if count == 0:
        return 0.0, 0
    if getattr(scorer, "aggregation", SpectrumAggregation.MEAN) == SpectrumAggregation.PEAK_WEIGHTED:
        peak_sum = sum(min(fragment_peak_count(s.precursor_mz, s.mzs), FULL_WEIGHT_PEAKS) for s in readable)
        return float(peak_sum) / float(FULL_WEIGHT_PEAKS), count
    return float(count), count


def _combine_weighted_branches(n_structures: int, branches: Sequence[tuple[float, np.ndarray]]) -> np.ndarray:
    """Pointwise, NaN-safe weighted mean across routed spectrum branches (strictly candidate-set invariant)."""
    numerator = np.zeros(n_structures, dtype=np.float64)
    denominator = np.zeros(n_structures, dtype=np.float64)
    for weight, branch_scores in branches:
        if weight <= 0.0:
            continue
        finite = ~np.isnan(branch_scores)
        safe = np.where(finite, branch_scores, 0.0)
        numerator += weight * safe
        denominator += np.where(finite, weight, 0.0)
    out = np.full(n_structures, np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0.0)
    return out


class WindowAdmission(Protocol):
    """An optional admission policy sharing the native structure and measured spectrum inputs."""

    def measured_features(
        self, prepared: Sequence[Spectrum], measured: Sequence[Spectrum]
    ) -> tuple[np.ndarray, np.ndarray] | None: ...

    def ranked(
        self,
        scores: np.ndarray,
        candidate_vectors: torch.Tensor,
        smiles: Sequence[str],
        keys: np.ndarray,
        rows: np.ndarray | None,
        count: int,
        features: tuple[np.ndarray, np.ndarray],
    ) -> list[int]: ...


class RoundTripWindowScorer:
    """Scores the structures of PubChem's window by the round-trip encoder, its leg reading stored fragments; with a
    rescorer, its first structures by a two-bond encoder above the rest."""

    def __init__(
        self,
        derivative_fragments_repository: DerivativeFragmentsRepository | None,
        round_trip_scorer: RoundTripScorer,
        rescorer: RoundTripScorer | None = None,
        run_timer: RunTimer = NO_TIMER,
        fragments_name: str | None = None,
        rescore_first: int | None = None,
        rich_admission: WindowAdmission | None = None,
        direct_blend_scorer: RoundTripScorer | None = None,
        direct_blend_weight: float | None = None,
        nondirect_scorer: RoundTripScorer | MeanRoundTripScorer | None = None,
        per_spectrum_routing: bool = False,
        nondirect_scan_weight: float = 1.0,
    ):
        """`fragments_name`: PubChem's stored one-bond fragments in the table's row order (`pubchem-b1`); None cuts         them from each SMILES."""
        if fragments_name is not None and round_trip_scorer.has_leg and round_trip_scorer.fragment_bonds != 1:
            raise ValueError(
                f"the round-trip encoder's leg reads fragments by {round_trip_scorer.fragment_bonds} bonds: the "
                f"one-bond store {fragments_name!r} cannot feed it"
            )
        if fragments_name is not None and derivative_fragments_repository is None:
            raise ValueError("stored fragments are read through a derivative fragments repository: none was given")
        if (rescorer is None) != (rescore_first is None):
            raise ValueError("a rescorer orders the first rescore_first structures again: give both or neither")
        if rescorer is not None and not (rescorer.has_leg and rescorer.fragment_bonds == 2):
            raise ValueError("the rescorer is an encoder with the two-bond leg (train --fragment-bonds 2)")
        if rescorer is not None and rescorer.adducts != round_trip_scorer.adducts:
            raise ValueError("the rescorer reads other adducts than the first encoder: a structure's order would mix")
        if (direct_blend_scorer is None) != (direct_blend_weight is None):
            raise ValueError("direct_blend_scorer and direct_blend_weight are set together or not at all")
        if direct_blend_weight is not None and not (0.0 < direct_blend_weight <= 1.0):
            raise ValueError(f"direct_blend_weight must be in (0, 1], got {direct_blend_weight}")
        if not (0.0 <= nondirect_scan_weight <= 1.0):
            raise ValueError(f"nondirect_scan_weight must be in [0, 1], got {nondirect_scan_weight}")
        if nondirect_scan_weight != 1.0 and not per_spectrum_routing:
            raise ValueError("nondirect_scan_weight requires per_spectrum_routing=True")
        if direct_blend_scorer is not None:
            if rich_admission is not None:
                raise ValueError("direct_blend_scorer cannot be combined with rich_admission")
            if direct_blend_scorer.has_leg != round_trip_scorer.has_leg:
                raise ValueError("direct_blend_scorer must match round_trip_scorer.has_leg to blend on one scale")
            if direct_blend_scorer.has_leg and direct_blend_scorer.fragment_bonds != round_trip_scorer.fragment_bonds:
                raise ValueError("direct_blend_scorer must match round_trip_scorer.fragment_bonds")
            if not (direct_blend_scorer.adducts & DIRECT_ADDUCTS):
                raise ValueError("direct_blend_scorer must read at least one direct-ion adduct ([M+H]+ or [M-H]-)")
        if nondirect_scorer is not None:
            if rich_admission is not None:
                raise ValueError("nondirect_scorer cannot be combined with rich_admission")
            if nondirect_scorer.has_leg != round_trip_scorer.has_leg:
                raise ValueError("nondirect_scorer must match round_trip_scorer.has_leg to stay on one scale")
            if nondirect_scorer.has_leg and nondirect_scorer.fragment_bonds != round_trip_scorer.fragment_bonds:
                raise ValueError("nondirect_scorer must match round_trip_scorer.fragment_bonds")
        if per_spectrum_routing and rich_admission is not None and nondirect_scan_weight != 1.0:
            raise ValueError("per_spectrum_routing with nondirect_scan_weight cannot be combined with rich_admission")
        self.derivative_fragments_repository = derivative_fragments_repository
        self.round_trip_scorer = round_trip_scorer
        self.rescorer = rescorer
        self.run_timer = run_timer
        self.fragments_name = fragments_name
        self.rescore_first = rescore_first
        self.rich_admission = rich_admission
        self.direct_blend_scorer = direct_blend_scorer
        self.direct_blend_weight = float(direct_blend_weight) if direct_blend_weight is not None else None
        self.nondirect_scorer = nondirect_scorer
        self.per_spectrum_routing = bool(per_spectrum_routing)
        self.nondirect_scan_weight = float(nondirect_scan_weight)
        self._shared_direct_structure_side = direct_blend_scorer is not None and same_structure_side(
            round_trip_scorer, direct_blend_scorer
        )
        self._shared_direct_fragment_leg = self._shared_direct_structure_side and same_fragment_leg(
            round_trip_scorer, direct_blend_scorer
        )
        self._shared_nondirect_structure_side = nondirect_scorer is not None and same_structure_side(
            round_trip_scorer, nondirect_scorer
        )
        # Molecules rescored, and molecules the rescoring failed on (they keep the first encoder's order).
        self.counts: Counter[str] = Counter()

    @property
    def reads_rows(self) -> bool:
        """Whether a window's structures are scored with their table rows: the leg reads a store."""
        return self.fragments_name is not None and self.round_trip_scorer.has_leg

    def _score_one(
        self,
        scorer: RoundTripScorer | MeanRoundTripScorer,
        spectra: Sequence[Spectrum],
        structures: list[str],
        fragment_sets: Sequence[tuple] | None,
        formulas: Sequence[str | None] | None,
        precomputed_on_bits: Sequence[np.ndarray | None] | None,
        *,
        candidate_vectors: torch.Tensor | None = None,
    ) -> np.ndarray:
        can_use_candidate_vectors = isinstance(scorer, RoundTripScorer) and candidate_vectors is not None
        if can_use_candidate_vectors or (
            isinstance(scorer, RoundTripScorer | MeanRoundTripScorer) and precomputed_on_bits is not None
        ):
            parts = scorer.score_parts(
                spectra,
                structures,
                fragment_sets,
                formulas,
                **(
                    {"candidate_vectors": candidate_vectors}
                    if can_use_candidate_vectors
                    else {"precomputed_on_bits": precomputed_on_bits}
                ),
            )
            return np.asarray(parts["whole"] if scorer.has_leg else parts["cosine"], dtype=np.float64)
        return np.asarray(scorer.scores(spectra, structures, fragment_sets, formulas), dtype=np.float64)

    def _score_shared_direct_blend(
        self,
        spectra: Sequence[Spectrum],
        structures: list[str],
        fragment_sets: Sequence[tuple] | None,
        formulas: Sequence[str | None] | None,
        precomputed_on_bits: Sequence[np.ndarray | None] | None,
        *,
        candidate_vectors: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Bit-exact shared-`E_c` (and shared-`FragmentLeg` when weights match) two-path blend for direct-ion queries:
        encodes structures once and, when `fragment_leg` matches, runs fragment matching once for both scorers."""
        first_scorer = self.round_trip_scorer
        second_scorer = self.direct_blend_scorer
        assert second_scorer is not None and self.direct_blend_weight is not None
        if not structures:
            return np.zeros(0, dtype=np.float64)
        if first_scorer.has_leg:
            peaks1 = first_scorer.spectrum_peaks(spectra)
            z1 = None if peaks1 is None else peaks1[0]
        else:
            peaks1, z1 = None, first_scorer.spectrum_vectors(spectra)
        if z1 is None:
            return np.full(len(structures), np.nan, dtype=np.float64)

        vectors = (
            first_scorer.structure_vectors(structures, fragment_sets, formulas, precomputed_on_bits=precomputed_on_bits)
            if candidate_vectors is None
            else candidate_vectors
        )
        w = self.direct_blend_weight
        if self._shared_direct_fragment_leg and peaks1 is not None:
            peaks2 = second_scorer.spectrum_peaks(spectra)
            weights1 = first_scorer.spectrum_weights(spectra)
            cosines1 = vectors @ z1.T
            cosine1 = (
                cosines1.mean(dim=1).double().cpu().numpy()
                if weights1 is None
                else cosines1.double().cpu().numpy() @ weights1
            )
            if peaks2 is None:
                leg1 = first_scorer.leg_terms(peaks1, structures, fragment_sets, weights1)
                return np.asarray(cosine1 / first_scorer.network.config.identity_temperature + leg1, dtype=np.float64)
            weights2 = second_scorer.spectrum_weights(spectra)
            cosines2 = vectors @ peaks2[0].T
            cosine2 = (
                cosines2.mean(dim=1).double().cpu().numpy()
                if weights2 is None
                else cosines2.double().cpu().numpy() @ weights2
            )
            leg1, leg2 = first_scorer.leg_terms_shared_pair(
                peaks1, second_scorer, peaks2, structures, fragment_sets, weights1, weights2
            )
            first = np.asarray(cosine1 / first_scorer.network.config.identity_temperature + leg1, dtype=np.float64)
            second = np.asarray(cosine2 / second_scorer.network.config.identity_temperature + leg2, dtype=np.float64)
            return np.where(np.isnan(second), first, (1.0 - w) * first + w * second)

        parts1 = first_scorer.score_parts(spectra, structures, fragment_sets, formulas, candidate_vectors=vectors)
        first = np.asarray(parts1["whole"] if first_scorer.has_leg else parts1["cosine"], dtype=np.float64)
        parts2 = second_scorer.score_parts(spectra, structures, fragment_sets, formulas, candidate_vectors=vectors)
        second = np.asarray(parts2["whole"] if second_scorer.has_leg else parts2["cosine"], dtype=np.float64)
        return np.where(np.isnan(second), first, (1.0 - w) * first + w * second)

    def _score_direct_branch(
        self,
        spectra: Sequence[Spectrum],
        structure_list: list[str],
        fragment_sets: Sequence[tuple] | None,
        formulas: Sequence[str | None] | None,
        precomputed_on_bits: Sequence[np.ndarray | None] | None,
        bits_source: object,
        *,
        candidate_vectors: torch.Tensor | None = None,
    ) -> np.ndarray:
        primary_bits = _compatible_on_bits(self.round_trip_scorer, bits_source, precomputed_on_bits)
        if self.direct_blend_scorer is None or self.direct_blend_weight is None:
            return self._score_one(
                self.round_trip_scorer,
                spectra,
                structure_list,
                fragment_sets,
                formulas,
                primary_bits,
                candidate_vectors=candidate_vectors,
            )
        if self._shared_direct_structure_side:
            return self._score_shared_direct_blend(
                spectra,
                structure_list,
                fragment_sets,
                formulas,
                primary_bits,
                candidate_vectors=candidate_vectors,
            )
        first = self._score_one(
            self.round_trip_scorer,
            spectra,
            structure_list,
            fragment_sets,
            formulas,
            primary_bits,
            candidate_vectors=candidate_vectors,
        )
        if np.isnan(first).all():
            return first
        blend_bits = _compatible_on_bits(self.direct_blend_scorer, bits_source, precomputed_on_bits)
        second = self._score_one(self.direct_blend_scorer, spectra, structure_list, fragment_sets, formulas, blend_bits)
        w = self.direct_blend_weight
        return np.where(np.isnan(second), first, (1.0 - w) * first + w * second)

    def _score_per_spectrum(
        self,
        spectra: Sequence[Spectrum],
        structure_list: list[str],
        fragment_sets: Sequence[tuple] | None,
        formulas: Sequence[str | None] | None,
        precomputed_on_bits: Sequence[np.ndarray | None] | None,
        bits_source: object | None = None,
    ) -> np.ndarray:
        """Per-spectrum adduct routing with shared `E_c` caching and pointwise scan-weighted native-logit pooling."""
        if not structure_list:
            return np.zeros(0, dtype=np.float64)
        if not spectra:
            return np.full(len(structure_list), np.nan, dtype=np.float64)

        direct_spectra = [s for s in spectra if s.adduct in DIRECT_ADDUCTS]
        nondirect_spectra = [s for s in spectra if s.adduct not in DIRECT_ADDUCTS]
        # External callers (e.g. `PubchemEditCandidateGenerator`) supply bits in `round_trip_scorer`'s Morgan space;
        # `scores()` passes the exact scorer that produced `_fused_bits_and_formulas`.
        resolved_bits_source = self.round_trip_scorer if bits_source is None else bits_source

        # Single-branch fast paths (exact parity, zero overhead).
        if not nondirect_spectra:
            return self._score_direct_branch(
                direct_spectra, structure_list, fragment_sets, formulas, precomputed_on_bits, resolved_bits_source
            )
        if self.direct_blend_scorer is None and self.nondirect_scorer is None and self.nondirect_scan_weight == 1.0:
            primary_bits = _compatible_on_bits(self.round_trip_scorer, resolved_bits_source, precomputed_on_bits)
            return self._score_one(
                self.round_trip_scorer, spectra, structure_list, fragment_sets, formulas, primary_bits
            )
        if not direct_spectra and self.nondirect_scorer is None:
            primary_bits = _compatible_on_bits(self.round_trip_scorer, resolved_bits_source, precomputed_on_bits)
            return self._score_one(
                self.round_trip_scorer, nondirect_spectra, structure_list, fragment_sets, formulas, primary_bits
            )

        if self.nondirect_scorer is not None:
            nd_adducts = getattr(self.nondirect_scorer, "adducts", None)
            if nd_adducts is not None:
                nd_covered = [s for s in nondirect_spectra if s.adduct in nd_adducts]
                nd_fallback = [s for s in nondirect_spectra if s.adduct not in nd_adducts]
            else:
                nd_covered, nd_fallback = list(nondirect_spectra), []
        else:
            nd_covered, nd_fallback = [], list(nondirect_spectra)

        dir_raw_w, dir_count = _branch_raw_weight(self.round_trip_scorer, direct_spectra)
        nd_cov_raw_w, nd_cov_count = (
            _branch_raw_weight(self.nondirect_scorer, nd_covered)
            if self.nondirect_scorer is not None and nd_covered
            else (0.0, 0)
        )
        nd_fb_raw_w, nd_fb_count = _branch_raw_weight(self.round_trip_scorer, nd_fallback) if nd_fallback else (0.0, 0)
        total_raw_w = dir_raw_w + nd_cov_raw_w + nd_fb_raw_w
        if total_raw_w > 0.0:
            w_dir, w_nd_cov, w_nd_fb = dir_raw_w, nd_cov_raw_w, nd_fb_raw_w
        else:
            w_dir, w_nd_cov, w_nd_fb = float(dir_count), float(nd_cov_count), float(nd_fb_count)

        # Compute `round_trip_scorer` structure vectors at most once and share across every compatible branch.
        primary_vectors: torch.Tensor | None = None

        def get_primary_vectors() -> torch.Tensor | None:
            nonlocal primary_vectors
            if not isinstance(self.round_trip_scorer, RoundTripScorer):
                return None
            if primary_vectors is None:
                primary_bits = _compatible_on_bits(self.round_trip_scorer, resolved_bits_source, precomputed_on_bits)
                primary_vectors = self.round_trip_scorer.structure_vectors(
                    structure_list, fragment_sets, formulas, precomputed_on_bits=primary_bits
                )
            return primary_vectors

        scored_branches: list[tuple[float, np.ndarray]] = []
        has_finite_direct = False
        if direct_spectra and w_dir > 0.0:
            direct_scores = self._score_direct_branch(
                direct_spectra,
                structure_list,
                fragment_sets,
                formulas,
                precomputed_on_bits,
                resolved_bits_source,
                candidate_vectors=get_primary_vectors(),
            )
            if not np.isnan(direct_scores).all():
                has_finite_direct = True
                if self.nondirect_scan_weight == 0.0:
                    return direct_scores
                scored_branches.append((w_dir, direct_scores))

        nd_mult = self.nondirect_scan_weight if has_finite_direct else 1.0
        nd_zero_peak_fallback = (not has_finite_direct) and (w_nd_cov == 0.0) and (w_nd_fb == 0.0)

        if self.nondirect_scorer is not None and nd_covered:
            eff_w_nd_cov = float(nd_cov_count) if nd_zero_peak_fallback else w_nd_cov
            if eff_w_nd_cov > 0.0:
                if self._shared_nondirect_structure_side:
                    nd_scores = self._score_one(
                        self.nondirect_scorer,
                        nd_covered,
                        structure_list,
                        fragment_sets,
                        formulas,
                        None,
                        candidate_vectors=get_primary_vectors(),
                    )
                else:
                    nd_bits = _compatible_on_bits(self.nondirect_scorer, resolved_bits_source, precomputed_on_bits)
                    nd_scores = self._score_one(
                        self.nondirect_scorer, nd_covered, structure_list, fragment_sets, formulas, nd_bits
                    )
                if not np.isnan(nd_scores).all():
                    scored_branches.append((nd_mult * eff_w_nd_cov, nd_scores))
                else:
                    fb_raw, fb_cnt = _branch_raw_weight(self.round_trip_scorer, nd_covered)
                    fb_w = (
                        float(fb_cnt)
                        if (nd_zero_peak_fallback or (fb_raw == 0.0 and not has_finite_direct and w_nd_fb == 0.0))
                        else fb_raw
                    )
                    if fb_cnt > 0 and fb_w > 0.0:
                        fb_scores = self._score_one(
                            self.round_trip_scorer,
                            nd_covered,
                            structure_list,
                            fragment_sets,
                            formulas,
                            None,
                            candidate_vectors=get_primary_vectors(),
                        )
                        if not np.isnan(fb_scores).all():
                            scored_branches.append((nd_mult * fb_w, fb_scores))

        if nd_fallback:
            eff_w_nd_fb = (
                float(nd_fb_count) if (nd_zero_peak_fallback or (w_nd_fb == 0.0 and not scored_branches)) else w_nd_fb
            )
            if eff_w_nd_fb > 0.0:
                fb_scores = self._score_one(
                    self.round_trip_scorer,
                    nd_fallback,
                    structure_list,
                    fragment_sets,
                    formulas,
                    None,
                    candidate_vectors=get_primary_vectors(),
                )
                if not np.isnan(fb_scores).all():
                    scored_branches.append((nd_mult * eff_w_nd_fb, fb_scores))

        if not scored_branches:
            return np.full(len(structure_list), np.nan, dtype=np.float64)
        if len(scored_branches) == 1:
            return scored_branches[0][1]
        return _combine_weighted_branches(len(structure_list), scored_branches)

    def score_with_inputs(
        self,
        spectra: Sequence[Spectrum],
        structures: Sequence[str],
        fragment_sets: Sequence[tuple] | None = None,
        formulas: Sequence[str | None] | None = None,
        *,
        precomputed_on_bits: Sequence[np.ndarray | None] | None = None,
    ) -> np.ndarray:
        structure_list = list(structures)
        if self.per_spectrum_routing:
            return self._score_per_spectrum(spectra, structure_list, fragment_sets, formulas, precomputed_on_bits)
        has_direct = any(s.adduct in DIRECT_ADDUCTS for s in spectra)
        if not has_direct:
            if self.nondirect_scorer is not None:
                nondirect = self._score_one(
                    self.nondirect_scorer, spectra, structure_list, fragment_sets, formulas, precomputed_on_bits
                )
                if not np.isnan(nondirect).all():
                    return nondirect
            return self._score_one(
                self.round_trip_scorer, spectra, structure_list, fragment_sets, formulas, precomputed_on_bits
            )
        if self.direct_blend_scorer is None or self.direct_blend_weight is None:
            return self._score_one(
                self.round_trip_scorer, spectra, structure_list, fragment_sets, formulas, precomputed_on_bits
            )
        if self._shared_direct_structure_side:
            return self._score_shared_direct_blend(
                spectra, structure_list, fragment_sets, formulas, precomputed_on_bits
            )
        first = self._score_one(
            self.round_trip_scorer, spectra, structure_list, fragment_sets, formulas, precomputed_on_bits
        )
        if np.isnan(first).all():
            return first
        second = self._score_one(
            self.direct_blend_scorer, spectra, structure_list, fragment_sets, formulas, precomputed_on_bits
        )
        w = self.direct_blend_weight
        return np.where(np.isnan(second), first, (1.0 - w) * first + w * second)

    def _bits_source_for_spectra(self, spectra: Sequence[Spectrum]) -> RoundTripScorer | MeanRoundTripScorer:
        has_direct = any(s.adduct in DIRECT_ADDUCTS for s in spectra)
        return (
            self.nondirect_scorer if (not has_direct and self.nondirect_scorer is not None) else self.round_trip_scorer
        )

    def _fused_bits_and_formulas(
        self, spectra: Sequence[Spectrum], structures: Sequence[str]
    ) -> tuple[list[np.ndarray | None] | None, list[str | None] | None]:
        """When reading stored fragments, parse each SMILES once with RDKit (in `MorganWorkerPool` when active) to
        obtain both Morgan bits and Hill formulas for `fragment_sets` and `structure_vectors`."""
        active = self._bits_source_for_spectra(spectra)
        fingerprinter = getattr(active, "structure_fingerprinter", None)
        if fingerprinter is None or not hasattr(fingerprinter, "on_bits_and_formulas"):
            return None, None
        return fingerprinter.on_bits_and_formulas(structures)

    def scores(
        self, spectra: Sequence[Spectrum], structures: Sequence[str], rows: np.ndarray | None = None
    ) -> np.ndarray:
        """The encoder's whole score of each structure; NaN for all without a spectrum of the encoder's adducts.
        `rows`: each structure's row in PubChem's table (-1 for none), read when `reads_rows`. With a rescorer, the
        first `rescore_first` by that score carry the rescorer's whole score and the rest theirs less
        `RESCORED_GAP`: every rescored structure stands above every other."""
        fragment_sets = None
        precomputed_on_bits = None
        formulas = None
        bits_source = None
        if self.reads_rows and rows is not None:
            bits_source = self._bits_source_for_spectra(spectra)
            precomputed_on_bits, formulas = self._fused_bits_and_formulas(spectra, structures)
            fragment_sets = self.fragment_sets(structures, np.asarray(rows, dtype=np.int64), formulas=formulas)
        if self.per_spectrum_routing:
            first_scores = self._score_per_spectrum(
                spectra, list(structures), fragment_sets, formulas, precomputed_on_bits, bits_source=bits_source
            )
        else:
            first_scores = self.score_with_inputs(
                spectra, structures, fragment_sets, formulas, precomputed_on_bits=precomputed_on_bits
            )
        if self.rescorer is None or np.isnan(first_scores).all():
            return first_scores
        return self.rescored(spectra, structures, first_scores)

    def _cosine_one(
        self, scorer: RoundTripScorer | MeanRoundTripScorer, spectra: Sequence[Spectrum], structures: list[str]
    ) -> np.ndarray | None:
        if isinstance(scorer, MeanRoundTripScorer):
            return scorer.cosine_scores(spectra, structures)
        if not isinstance(scorer, RoundTripScorer) or scorer.network.config.fragment_input:
            return None
        z = scorer.spectrum_vectors(spectra)
        if z is None:
            return np.full(len(structures), np.nan, dtype=np.float64)
        if not structures:
            return np.zeros(0, dtype=np.float64)
        vectors = scorer.structure_vectors(structures)
        weights = scorer.spectrum_weights(spectra)
        cosines = vectors @ z.T
        if weights is None:
            return np.asarray(cosines.mean(dim=1).double().cpu().numpy(), dtype=np.float64)
        return np.asarray(cosines.double().cpu().numpy() @ weights, dtype=np.float64)

    def cosine_scores(self, spectra: Sequence[Spectrum], structures: Sequence[str]) -> np.ndarray | None:
        """Fast cosine-only pre-filter score (skips per-SMILES `one_bond_fragments` cutting) respecting direct/nondirect
        routing. Returns None if an active encoder requires fragment inputs inside `structure_vectors`."""
        structure_list = list(structures)
        if not structure_list:
            return np.zeros(0, dtype=np.float64)
        has_direct = any(s.adduct in DIRECT_ADDUCTS for s in spectra)
        if not has_direct:
            if self.nondirect_scorer is not None:
                nondirect = self._cosine_one(self.nondirect_scorer, spectra, structure_list)
                if nondirect is None:
                    return None
                if not np.isnan(nondirect).all():
                    return nondirect
            return self._cosine_one(self.round_trip_scorer, spectra, structure_list)
        first = self._cosine_one(self.round_trip_scorer, spectra, structure_list)
        if first is None or np.isnan(first).all():
            return first
        if self.direct_blend_scorer is None or self.direct_blend_weight is None:
            return first
        if self._shared_direct_structure_side:
            if self.direct_blend_scorer.network.config.fragment_input:
                return None
            z2 = self.direct_blend_scorer.spectrum_vectors(spectra)
            if z2 is None:
                return first
            vectors = self.round_trip_scorer.structure_vectors(structure_list)
            z1 = self.round_trip_scorer.spectrum_vectors(spectra)
            if z1 is None:
                return np.full(len(structure_list), np.nan, dtype=np.float64)
            w1 = self.round_trip_scorer.spectrum_weights(spectra)
            w2 = self.direct_blend_scorer.spectrum_weights(spectra)
            c1 = vectors @ z1.T
            c2 = vectors @ z2.T
            first = np.asarray(
                c1.mean(dim=1).double().cpu().numpy() if w1 is None else c1.double().cpu().numpy() @ w1,
                dtype=np.float64,
            )
            second = np.asarray(
                c2.mean(dim=1).double().cpu().numpy() if w2 is None else c2.double().cpu().numpy() @ w2,
                dtype=np.float64,
            )
            w = self.direct_blend_weight
            return np.where(np.isnan(second), first, (1.0 - w) * first + w * second)
        second = self._cosine_one(self.direct_blend_scorer, spectra, structure_list)
        if second is None:
            return None
        w = self.direct_blend_weight
        return np.where(np.isnan(second), first, (1.0 - w) * first + w * second)

    def whole_and_graph_vectors(
        self, spectra: Sequence[Spectrum], structures: Sequence[str], rows: np.ndarray | None
    ) -> tuple[np.ndarray, torch.Tensor]:
        """Compute native scores and expose the graph vectors from that same full-window pass."""
        native = self.round_trip_scorer
        if self.reads_rows and rows is not None:
            on_bits, formulas = self._fused_bits_and_formulas(spectra, structures)
            stored = self.fragment_sets(structures, rows, formulas=formulas)
        else:
            on_bits, formulas, stored = None, None, None
        vectors = native.structure_vectors(structures, stored, formulas, precomputed_on_bits=on_bits)
        scores = native.score_parts(spectra, structures, stored, formulas, candidate_vectors=vectors)["whole"]
        return scores, vectors

    def scores_and_rich_admissions(
        self,
        evidence: MassEvidence,
        structures: list[str],
        keys: np.ndarray,
        rows: np.ndarray | None,
        count: int,
    ) -> tuple[np.ndarray, list[int] | None]:
        """Only the corrected admission list changes. Always return the native score on its original scale."""
        features = (
            self.rich_admission.measured_features(evidence.spectra, evidence.measured_spectra)
            if self.rich_admission is not None
            else None
        )
        if features is None:
            return self.scores(evidence.spectra, structures, rows), None
        scores, vectors = self.whole_and_graph_vectors(evidence.spectra, structures, rows)
        return scores, self.rich_admission.ranked(scores, vectors, structures, keys, rows, count, features)

    def rescored(self, spectra: Sequence[Spectrum], structures: Sequence[str], first_scores: np.ndarray) -> np.ndarray:
        """`first_scores` with their first `rescore_first` (NaN left out) ordered again by the rescorer, above the
        rest. A rescoring that fails keeps `first_scores` (logged and counted: a run never stops on one molecule)."""
        readable = np.flatnonzero(~np.isnan(first_scores))
        first = readable[np.argsort(-first_scores[readable], kind="stable")][: self.rescore_first]
        chosen = [structures[place] for place in first.tolist()]
        try:
            with self.run_timer.stage(":two-bond-cut"):
                fragment_sets = [two_bond_fragments(smiles) for smiles in chosen]
            with self.run_timer.stage(":two-bond", on_gpu=True):
                second = np.asarray(self.rescorer.scores(spectra, chosen, fragment_sets), dtype=np.float64)
        except Exception:
            self.counts["molecules the two-bond rescoring failed on"] += 1
            logger.exception("The two-bond rescoring failed: the window keeps the one-bond encoder's order")
            return first_scores
        self.counts["molecules rescored"] += 1
        self.counts["structures rescored"] += len(first)
        scores = first_scores - RESCORED_GAP
        # A structure the rescorer cannot read stays below the rescored ones, in the first order.
        scores[first] = np.where(np.isnan(second), first_scores[first] - RESCORED_GAP, second)
        return scores

    def fragment_sets(
        self,
        structures: Sequence[str],
        rows: np.ndarray,
        formulas: Sequence[str | None] | None = None,
    ) -> list[tuple[np.ndarray, float]]:
        """Each structure's one-bond fragment masses (Da) and its neutral formula's mass: the store's by its row, cut
        from the SMILES for a structure without one (row -1). When `formulas` are supplied from `on_bits_and_formulas`,
        avoids re-parsing every SMILES with RDKit."""
        stored = rows >= 0
        repo = self.derivative_fragments_repository
        if hasattr(repo, "row_masses"):
            read = iter(repo.row_masses(self.fragments_name, rows[stored]))
        else:
            read = iter(entry[0] for entry in repo.rows(self.fragments_name, rows[stored]))
        if formulas is None:
            return [
                stored_one_bond_fragments(smiles, next(read)) if has_row else one_bond_fragments(smiles)
                for smiles, has_row in zip(structures, stored, strict=True)
            ]
        return [
            stored_one_bond_fragments(
                smiles,
                next(read),
                mass=formula_mass(formula) if formula else float("nan"),
            )
            if has_row
            else one_bond_fragments(smiles)
            for smiles, has_row, formula in zip(structures, stored, formulas, strict=True)
        ]

    def log_summary(self) -> None:
        if self.rescorer is None:
            return
        rescored = self.counts["molecules rescored"]
        logger.info(
            "The two-bond rescoring over %d molecules: %.0f structures a molecule on average; %d molecules it failed "
            "on (they kept the one-bond order)",
            rescored,
            self.counts["structures rescored"] / max(rescored, 1),
            self.counts["molecules the two-bond rescoring failed on"],
        )
