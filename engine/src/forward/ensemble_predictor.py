
from collections import defaultdict
from collections.abc import Iterable, Sequence

import numpy as np
from pydantic import ConfigDict

from src.common.datamodels import FrozenModel
from src.forward.base import BaseSpectrumPredictor
from src.forward.datamodels import (
    GENERATOR_ADDUCTS,
    GeneratedSpectrum,
    MatchConfig,
    PeakEvidence,
    SpectrumCondition,
    SpectrumPeaks,
)
from src.forward.forward_scorer import condition_scan_weights
from src.forward.match_score import MeasuredPeaks, landed_shares, merged_channels
from src.forward.predictor import FragmentGeneratorPredictor
from src.spectra.datamodels import Spectrum

_DIRECT_ADDUCTS = frozenset(GENERATOR_ADDUCTS)


def supporting_member_indices(member_adducts: Sequence[Sequence[str]], adduct: str) -> tuple[int, ...]:
    """Indices of ensemble members whose supported adducts include `adduct`, in member order.

    Shared by `MeanSpectrumPredictor` and `RecordMaker` so adduct masking has a single source of truth.
    """
    return tuple(index for index, adducts in enumerate(member_adducts) if adduct in adducts)


def mean_spectrum(spectra: Sequence[GeneratedSpectrum | None]) -> GeneratedSpectrum | None:
    """The mean of the generated spectra that exist: ions of one m/z as one, each member's shares weighing alike.
    None when no member generated one."""
    found = [spectrum for spectrum in spectra if spectrum is not None]
    if not found:
        return None
    return merged_channels(
        np.concatenate([spectrum.mzs for spectrum in found]),
        np.concatenate([spectrum.shares / len(found) for spectrum in found]),
    )


class EnsemblePeakResult(FrozenModel):
    """Single-pass ensemble match output: ensemble scalar scores, ensemble peak evidence, per-member scalar scores,
    and per-candidate min / spread across the members that support at least one voting spectrum."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    scores: np.ndarray | None
    evidence: PeakEvidence | None
    member_scores: tuple[np.ndarray | None, ...]
    min_scores: np.ndarray | None
    spread_scores: np.ndarray | None


class MeanSpectrumPredictor(BaseSpectrumPredictor):
    """The mean of its members' generated spectra. A spectrum can vote when any member supports its condition; each
    condition averages strictly across the members that support it (e.g. direct-ion members on `[M+H]+`/`[M-H]-` and
    all-adduct members across all 10 charge-carrier adducts)."""

    def __init__(self, members: Sequence[FragmentGeneratorPredictor]):
        if len(members) < 2:
            raise ValueError("an ensemble has at least two members")
        if len({member.network.config.max_bonds for member in members}) != 1:
            raise ValueError("the members break a different number of bonds: they cannot share a fragment set")
        self.members = tuple(members)
        self._member_adducts = tuple(
            tuple(getattr(member, "adducts", member.network.config.adducts)) for member in self.members
        )

    @property
    def member_adducts(self) -> tuple[tuple[str, ...], ...]:
        return self._member_adducts

    def supports(self, condition: SpectrumCondition) -> bool:
        return bool(supporting_member_indices(self._member_adducts, condition.adduct))

    def prepare(self, structures: Iterable[str], workers: int) -> None:
        """Make the features of `structures` ahead, once: the members read the same fragment sets."""
        structures = list(structures)
        first = self.members[0]
        first.prepare(structures, workers)
        first_cache = getattr(first, "_feature_cache", None)
        for other in self.members[1:]:
            if first_cache is not None and getattr(other, "_feature_cache", None) is first_cache:
                continue
            other.add_features(first.known_features(structures))

    def clear_features(self) -> None:
        for member in self.members:
            member.clear_features()

    def remember_prepared(self, prepared: Sequence) -> None:
        """Reuse `CandidateFeatures` already computed by `StructurePreparer` across ensemble members."""
        self.members[0].remember_prepared(prepared)

    def member_generated(
        self, structures: Sequence[str], conditions: Sequence[SpectrumCondition]
    ) -> list[list[list[GeneratedSpectrum | None]]]:
        """Run each member once with shared `CandidateFeatures`, returning `[member][structure][condition]`."""
        first_cache = getattr(self.members[0], "_feature_cache", None)
        all_shared = first_cache is not None and all(
            getattr(member, "_feature_cache", None) is first_cache for member in self.members
        )
        if all_shared:
            return [member.generated(structures, conditions) for member in self.members]
        shared = self.members[0].known_features(structures)
        by_member: list[list[list[GeneratedSpectrum | None]]] = []
        for member in self.members:
            if shared:
                member.add_features(shared)
            by_member.append(member.generated(structures, conditions))
            shared.update(member.known_features(structures))
        return by_member

    def generated(
        self, structures: Sequence[str], conditions: Sequence[SpectrumCondition]
    ) -> list[list[GeneratedSpectrum | None]]:
        by_member = self.member_generated(structures, conditions)
        active_by_col = [supporting_member_indices(self._member_adducts, condition.adduct) for condition in conditions]
        return [
            [mean_spectrum([by_member[m][row][col] for m in active_by_col[col]]) for col in range(len(conditions))]
            for row in range(len(structures))
        ]


def ensemble_explained_by_peak(
    predictor: MeanSpectrumPredictor,
    config: MatchConfig,
    spectra: Sequence[Spectrum],
    structures: Sequence[str],
) -> EnsemblePeakResult:
    """Compute ensemble scores, ensemble `PeakEvidence`, per-member scalar scores, and co-supporting-member
    `min`/`spread` in a single `member_generated` pass (bit-exact with independent `ForwardMatchScorer` calls,
    sharing `condition_scan_weights` when `MatchConfig` weighting is active)."""
    voting: list[tuple[Spectrum, SpectrumCondition, MeasuredPeaks]] = []
    for spectrum in spectra:
        condition = SpectrumCondition(adduct=spectrum.adduct, acquisition=spectrum.acquisition)
        measured = MeasuredPeaks.of(spectrum, config)
        if predictor.supports(condition) and not measured.empty:
            voting.append((spectrum, condition, measured))
    if config.nondirect_condition_weight == 0.0 and any(
        condition.adduct in _DIRECT_ADDUCTS for _, condition, _ in voting
    ):
        voting = [entry for entry in voting if entry[1].adduct in _DIRECT_ADDUCTS]
    n_members = len(predictor.members)
    if not voting:
        return EnsemblePeakResult(
            scores=None,
            evidence=None,
            member_scores=(None,) * n_members,
            min_scores=None,
            spread_scores=None,
        )

    conditions: list[SpectrumCondition] = []
    position: dict[SpectrumCondition, int] = {}
    for _, condition, _ in voting:
        if condition not in position:
            position[condition] = len(conditions)
            conditions.append(condition)

    weights, is_legacy_unweighted = condition_scan_weights(
        [condition for _, condition, _ in voting],
        [len(measured.mzs) for _, _, measured in voting],
        config,
    )

    by_member = predictor.member_generated(structures, conditions)
    active_by_col = [supporting_member_indices(predictor.member_adducts, condition.adduct) for condition in conditions]
    n_struct = len(structures)

    # Ensemble match + PeakEvidence (identical arithmetic to `ForwardMatchScorer.explained_by_peak`).
    landed = [np.zeros((n_struct, len(measured.mzs))) for _, _, measured in voting]
    scores = np.zeros(n_struct)
    readable = np.zeros(n_struct, dtype=bool)
    for index in range(n_struct):
        ens_row = [
            mean_spectrum([by_member[m][index][col] for m in active_by_col[col]]) for col in range(len(conditions))
        ]
        if is_legacy_unweighted:
            by_condition: dict[int, list[float]] = defaultdict(list)
            for place, (_, condition, measured) in enumerate(voting):
                spectrum = ens_row[position[condition]]
                if spectrum is not None:
                    readable[index] = True
                    landed[place][index] = landed_shares(measured, spectrum, config)
                by_condition[position[condition]].append(float(np.sqrt(measured.shares * landed[place][index]).sum()))
            scores[index] = float(np.mean([np.mean(values) for values in by_condition.values()]))
        else:
            scan_matches = np.empty(len(voting), dtype=np.float64)
            for place, (_, condition, measured) in enumerate(voting):
                spectrum = ens_row[position[condition]]
                if spectrum is not None:
                    readable[index] = True
                    landed[place][index] = landed_shares(measured, spectrum, config)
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

    # Per-member scalar scores (bit-exact with `ForwardMatchScorer(member, config).explained`) and per-condition
    # member scores so `min_scores`/`spread_scores` compare strictly members co-supporting the same condition.
    member_scores_list: list[np.ndarray | None] = []
    supporting_arrays: list[np.ndarray] = []
    member_cond_scores: dict[tuple[int, int], np.ndarray] = {}
    scans_by_col: list[list[int]] = [[] for _ in range(len(conditions))]
    for place, (_, condition, _) in enumerate(voting):
        scans_by_col[position[condition]].append(place)
    col_shares = np.array([float(weights[places].sum()) for places in scans_by_col], dtype=np.float64)

    for m_idx, member_adducts in enumerate(predictor.member_adducts):
        m_entries = [
            (place, condition, measured)
            for place, (_, condition, measured) in enumerate(voting)
            if condition.adduct in member_adducts
        ]
        if not m_entries:
            member_scores_list.append(None)
            continue
        m_weights, m_legacy = condition_scan_weights(
            [condition for _, condition, _ in m_entries],
            [len(measured.mzs) for _, _, measured in m_entries],
            config,
        )
        m_scores = np.zeros(n_struct)
        m_generated = by_member[m_idx]
        m_cols = sorted({position[condition] for _, condition, _ in m_entries})
        for col in m_cols:
            member_cond_scores[(m_idx, col)] = np.zeros(n_struct, dtype=np.float64)
        for index in range(n_struct):
            scan_vals = np.empty(len(m_entries), dtype=np.float64)
            m_by_cond: dict[int, list[tuple[int, float]]] = defaultdict(list)
            for local_i, (place, condition, measured) in enumerate(m_entries):
                col = position[condition]
                spectrum = m_generated[index][col]
                if spectrum is not None:
                    m_landed = landed_shares(measured, spectrum, config)
                    val = float(np.sqrt(measured.shares * m_landed).sum())
                else:
                    val = 0.0
                scan_vals[local_i] = val
                m_by_cond[col].append((place, val))
            if m_legacy:
                m_scores[index] = float(np.mean([np.mean([val for _, val in items]) for items in m_by_cond.values()]))
            else:
                m_scores[index] = float(scan_vals @ m_weights)
            for col, items in m_by_cond.items():
                col_w_sum = col_shares[col]
                if col_w_sum > 0.0:
                    member_cond_scores[(m_idx, col)][index] = float(
                        sum(weights[place] * val for place, val in items) / col_w_sum
                    )
                else:
                    member_cond_scores[(m_idx, col)][index] = float(np.mean([val for _, val in items]))
        member_scores_list.append(m_scores)
        supporting_arrays.append(m_scores)

    # When every voting condition is covered by the exact same set of members (homogeneous 2-FG/3-FG ensembles),
    # compute min/spread directly across supporting member scores (preserving bit-exact legacy behavior).
    # When conditions have heterogeneous member support (e.g. `fallback_adducts_network` on mixed direct + non-direct
    # molecules), compute min/spread strictly over members co-supporting each condition and weight by condition share.
    if len({active_by_col[col] for col in range(len(conditions))}) == 1:
        stacked = np.stack(supporting_arrays, axis=0)  # [M_supporting, C]
        min_scores = stacked.min(axis=0)
        spread_scores = stacked.max(axis=0) - min_scores
    else:
        min_scores = np.zeros(n_struct, dtype=np.float64)
        spread_scores = np.zeros(n_struct, dtype=np.float64)
        for col in range(len(conditions)):
            active = active_by_col[col]
            col_stack = np.stack([member_cond_scores[(m_idx, col)] for m_idx in active], axis=0)
            col_min = col_stack.min(axis=0)
            col_spread = col_stack.max(axis=0) - col_min
            min_scores += col_shares[col] * col_min
            spread_scores += col_shares[col] * col_spread
    return EnsemblePeakResult(
        scores=scores,
        evidence=evidence,
        member_scores=tuple(member_scores_list),
        min_scores=min_scores,
        spread_scores=spread_scores,
    )


def peak_evidence_spectra_compatible(first: PeakEvidence, second: PeakEvidence) -> bool:
    """Whether two `PeakEvidence` batches share identical voting spectra shapes and IDs."""
    if len(first.spectra) != len(second.spectra) or len(first.landed) != len(second.landed):
        return False
    return all(
        a.spectrum_id == b.spectrum_id and a.mzs.shape == b.mzs.shape and la.shape[1] == lb.shape[1]
        for a, b, la, lb in zip(first.spectra, second.spectra, first.landed, second.landed, strict=True)
    )


def stitch_peak_evidence(
    hit_evidence: PeakEvidence,
    miss_evidence: PeakEvidence,
    hit_rows: Sequence[int | None],
    miss_rows: Sequence[int | None],
) -> PeakEvidence | None:
    """Combine cached `hit_evidence` rows and newly evaluated `miss_evidence` rows in target order."""
    if not peak_evidence_spectra_compatible(hit_evidence, miss_evidence):
        return None
    k = len(hit_rows)
    hit_pos = [i for i, row in enumerate(hit_rows) if row is not None]
    hit_src = [row for row in hit_rows if row is not None]
    miss_pos = [i for i, row in enumerate(miss_rows) if row is not None]
    miss_src = [row for row in miss_rows if row is not None]
    landed = []
    for h_arr, m_arr in zip(hit_evidence.landed, miss_evidence.landed, strict=True):
        out = np.zeros((k, h_arr.shape[1]), dtype=np.float64)
        if hit_pos:
            out[hit_pos] = h_arr[hit_src]
        if miss_pos:
            out[miss_pos] = m_arr[miss_src]
        landed.append(out)
    generated = np.zeros(k, dtype=bool)
    if hit_pos:
        generated[hit_pos] = hit_evidence.generated[hit_src]
    if miss_pos:
        generated[miss_pos] = miss_evidence.generated[miss_src]
    return PeakEvidence(spectra=hit_evidence.spectra, landed=tuple(landed), generated=generated)


def stitch_vector(
    hit_arr: np.ndarray,
    miss_arr: np.ndarray,
    hit_rows: Sequence[int | None],
    miss_rows: Sequence[int | None],
) -> np.ndarray:
    """Combine 1D `hit_arr` and `miss_arr` entries aligned by `(hit_rows, miss_rows)`."""
    out = np.zeros(len(hit_rows), dtype=np.float64)
    hit_pos = [i for i, row in enumerate(hit_rows) if row is not None]
    hit_src = [row for row in hit_rows if row is not None]
    miss_pos = [i for i, row in enumerate(miss_rows) if row is not None]
    miss_src = [row for row in miss_rows if row is not None]
    if hit_pos:
        out[hit_pos] = hit_arr[hit_src]
    if miss_pos:
        out[miss_pos] = miss_arr[miss_src]
    return out


def _slice_ensemble_rows(res: EnsemblePeakResult, rows: Sequence[int | None]) -> EnsemblePeakResult | None:
    if res.scores is None or any(r is None for r in rows):
        return None
    idx = [int(r) for r in rows]  # type: ignore[arg-type]
    ev = res.evidence
    sliced_ev = (
        PeakEvidence(
            spectra=ev.spectra,
            landed=tuple(arr[idx] for arr in ev.landed),
            generated=ev.generated[idx],
        )
        if ev is not None
        else None
    )
    return EnsemblePeakResult(
        scores=res.scores[idx],
        evidence=sliced_ev,
        member_scores=tuple(m[idx] if m is not None else None for m in res.member_scores),
        min_scores=res.min_scores[idx] if res.min_scores is not None else None,
        spread_scores=res.spread_scores[idx] if res.spread_scores is not None else None,
    )


def stitch_ensemble_peak_results(
    hit_res: EnsemblePeakResult | None,
    miss_res: EnsemblePeakResult | None,
    hit_rows: Sequence[int | None],
    miss_rows: Sequence[int | None],
) -> EnsemblePeakResult | None:
    """Combine two `EnsemblePeakResult` batches into one bit-exact `EnsemblePeakResult` without re-scoring hits."""
    if hit_res is None or hit_res.scores is None:
        return (
            _slice_ensemble_rows(miss_res, miss_rows)
            if miss_res is not None and all(r is None for r in hit_rows)
            else None
        )
    if miss_res is None or miss_res.scores is None:
        return _slice_ensemble_rows(hit_res, hit_rows) if all(r is None for r in miss_rows) else None
    if len(hit_res.member_scores) != len(miss_res.member_scores):
        return None
    ev: PeakEvidence | None = None
    if hit_res.evidence is not None and miss_res.evidence is not None:
        ev = stitch_peak_evidence(hit_res.evidence, miss_res.evidence, hit_rows, miss_rows)
        if ev is None:
            return None
    scores = stitch_vector(hit_res.scores, miss_res.scores, hit_rows, miss_rows)
    member_scores = tuple(
        stitch_vector(h_m, m_m, hit_rows, miss_rows) if (h_m is not None and m_m is not None) else None
        for h_m, m_m in zip(hit_res.member_scores, miss_res.member_scores, strict=True)
    )
    min_scores = (
        stitch_vector(hit_res.min_scores, miss_res.min_scores, hit_rows, miss_rows)
        if (hit_res.min_scores is not None and miss_res.min_scores is not None)
        else None
    )
    spread_scores = (
        stitch_vector(hit_res.spread_scores, miss_res.spread_scores, hit_rows, miss_rows)
        if (hit_res.spread_scores is not None and miss_res.spread_scores is not None)
        else None
    )
    return EnsemblePeakResult(
        scores=scores,
        evidence=ev,
        member_scores=member_scores,
        min_scores=min_scores,
        spread_scores=spread_scores,
    )
