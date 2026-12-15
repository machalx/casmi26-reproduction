"""Apply the learned correction to the selector's first 25 (or 50) eligible connectivity keys."""

from collections.abc import Collection, Sequence
from typing import Any

import lightgbm as lgb
import numpy as np

from src.candidates.b_downstream import DownstreamCalibration, eligible_query, selector_contest, selector_reordered
from src.candidates.base import BaseRankingStage
from src.candidates.datamodels import Candidate, RankedList, ReferenceReadings, StageContext
from src.candidates.ranking_shortlist import DEPTH, reordered_shortlist, shortlist_positions
from src.candidates.reference_readings import ReferenceReader
from src.candidates.selector_rank_correction import (
    EVIDENCE,
    GUARD_SCORE_CUTOFF,
    WIDE_COMPOSITE_SETS,
    WIDE_V3_SETS,
    WIDE_V4_5_SETS,
    WIDE_V4_FAMILY_SETS,
    WIDE_V5_SETS,
    rank_features,
    rank_features_for,
)
from src.candidates.spectral_library import SpectralLibrary
from src.candidates.wide_v4_features import (
    WideV4CompositeRuntime,
    WideV4CompositeSpec,
    WideV4ShortlistInputs,
    peak_evidence_prec_excl_net,
    wide_v4_5_feature_matrix,
    wide_v4_feature_matrix,
)
from src.candidates.wide_v5_features import (
    WideV5CompositeRuntime,
    WideV5CompositeSpec,
    WideV5ShortlistInputs,
    wide_v5_feature_matrix,
)
from src.chem.connectivity_key import ConnectivityKeyer
from src.forward.datamodels import MatchConfig, PeakEvidence
from src.forward.ensemble_predictor import MeanSpectrumPredictor, ensemble_explained_by_peak
from src.spectra.datamodels import Spectrum
from src.spectra.peak_cleaning import PeakCleaner
from src.spectra.same_measurement import MirrorCopyRule

SELECTOR_RANK_CORRECTION_STAGE = "selector-rank-correction"
_DIRECT_ADDUCTS = frozenset(("[M+H]+", "[M-H]-"))


def _fg_member_indices(member_names: Sequence[str] | None, member_count: int) -> tuple[int, int]:
    """Resolve `(fg_np_index, fg_gen_index)` by ensemble member name when available, else positional `(0, 1)`."""
    if not member_names or len(member_names) < member_count:
        return 0, 1
    np_idx = next((i for i, name in enumerate(member_names[:member_count]) if "-np" in name), None)
    gen_idx = next((i for i, name in enumerate(member_names[:member_count]) if "-general" in name), None)
    if np_idx is not None and gen_idx is not None and np_idx != gen_idx:
        return np_idx, gen_idx
    return 0, 1


def _slice_peak_evidence(evidence: PeakEvidence, indices: Sequence[int]) -> PeakEvidence:
    """Slice cached full-pool `PeakEvidence` to the exact shortlist candidate order."""
    idx = list(indices)
    return PeakEvidence(
        spectra=evidence.spectra,
        landed=tuple(np.asarray(arr[idx], dtype=np.float64) for arr in evidence.landed),
        generated=np.asarray(evidence.generated[idx], dtype=bool),
    )


def _peak_evidence_spectra_compatible(first: PeakEvidence, second: PeakEvidence) -> bool:
    if len(first.spectra) != len(second.spectra) or len(first.landed) != len(second.landed):
        return False
    return all(
        a.spectrum_id == b.spectrum_id and a.mzs.shape == b.mzs.shape and la.shape[1] == lb.shape[1]
        for a, b, la, lb in zip(first.spectra, second.spectra, first.landed, second.landed, strict=True)
    )


def _stitch_peak_evidence(
    hit_evidence: PeakEvidence,
    miss_evidence: PeakEvidence,
    hit_rows: Sequence[int | None],
    miss_rows: Sequence[int | None],
) -> PeakEvidence | None:
    """Combine cached hit rows and freshly computed miss rows (e.g. Pass-2 regioisomers) in shortlist order."""
    if not _peak_evidence_spectra_compatible(hit_evidence, miss_evidence):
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


def _stitch_vector(
    hit_arr: np.ndarray,
    miss_arr: np.ndarray,
    hit_rows: Sequence[int | None],
    miss_rows: Sequence[int | None],
) -> np.ndarray:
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


class SelectorRankCorrectionStage(BaseRankingStage):
    def __init__(
        self,
        keyer: ConnectivityKeyer,
        model: lgb.Booster,
        training_keys: Collection[str] = (),
        evidence: Sequence[str] = EVIDENCE,
        downstream: DownstreamCalibration | None = None,
        evidence_set: str | None = None,
        models: Sequence[lgb.Booster] | None = None,
        shortlist_depth: int = DEPTH,
        *,
        composite_spec: WideV4CompositeSpec | None = None,
        composite_v5_spec: WideV5CompositeSpec | None = None,
        selector_orderer: Any = None,
        forward_scorer: Any = None,
        forward_member_names: Sequence[str] | None = None,
        rtr_d2z_scorer: Any = None,
        base_rte_scorer: Any = None,
        structure_judge: Any = None,
    ):
        super().__init__(SELECTOR_RANK_CORRECTION_STAGE)
        self.keyer = keyer
        self.model = model
        self.models = tuple(models) if models else (model,)
        self.training_keys = frozenset(training_keys)
        # The scores the model's row reads (`FittedRankCorrection.evidence`): S61's four, or the wide row's seven.
        self.evidence = tuple(evidence)
        self.evidence_set = evidence_set
        self.downstream = downstream
        self.shortlist_depth = shortlist_depth
        self.composite_runtime = WideV4CompositeRuntime(composite_spec) if composite_spec is not None else None
        self.composite_v5_runtime = WideV5CompositeRuntime(composite_v5_spec) if composite_v5_spec is not None else None
        self.selector_orderer = selector_orderer
        self.forward_scorer = forward_scorer
        self.forward_member_names = tuple(forward_member_names) if forward_member_names is not None else None
        self.rtr_d2z_scorer = rtr_d2z_scorer
        self.base_rte_scorer = base_rte_scorer
        self.structure_judge = structure_judge
        self._reference_reader: ReferenceReader | None = None
        self._peak_cleaner: PeakCleaner | None = None
        self._analog_generator: Any = None

    @property
    def needs_reference_reader(self) -> bool:
        return self.evidence_set in WIDE_COMPOSITE_SETS

    @property
    def needs_analog_generator(self) -> bool:
        if self.evidence_set in WIDE_V4_5_SETS:
            return True
        return (
            self.evidence_set in WIDE_V5_SETS
            and self.composite_v5_runtime is not None
            and self.composite_v5_runtime.spec.requires_analog_max
        )

    def bind_analog_generator(self, analog_generator: Any) -> None:
        """Bind the run's `AnalogCandidateGenerator` for cached top-50 `MoleculeAnalogs` (`wide-v4.5`)."""
        self._analog_generator = analog_generator

    def bind_spectral_library(
        self,
        spectral_library: SpectralLibrary,
        measured_references: dict[str, Spectrum],
        cosine_tolerance: float,
        peak_cleaner: PeakCleaner | None = None,
        *,
        peak_weight_readings: bool = False,
    ) -> None:
        """Bind the run's already-loaded spectral library for live top-50 `ReferenceReadings` (`wide-v4`)."""
        self._reference_reader = ReferenceReader(
            spectral_library,
            cosine_tolerance,
            MirrorCopyRule(),
            measured_references,
            peak_weight_readings=peak_weight_readings,
        )
        self._peak_cleaner = peak_cleaner

    def _extract_fg_members(
        self, member_scores: Sequence[np.ndarray | None]
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        fg_np, fg_gen = None, None
        if len(member_scores) >= 2:
            np_idx, gen_idx = _fg_member_indices(self.forward_member_names, len(member_scores))
            if member_scores[np_idx] is not None:
                fg_np = np.asarray(member_scores[np_idx], dtype=np.float64)
            if member_scores[gen_idx] is not None:
                fg_gen = np.asarray(member_scores[gen_idx], dtype=np.float64)
        return fg_np, fg_gen

    def _forward_peak_inputs(
        self,
        spectra: Sequence[Spectrum],
        smiles_list: Sequence[str],
        context: StageContext,
    ) -> tuple[
        PeakEvidence | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        """Resolve shortlist `PeakEvidence`, per-member scores, and precision/excl-net signals.

        Reuses per-query cached results from `pool/fragment-judge` when available for the exact same scorer and
        spectra (0 duplicate 2-FG/3-FG forward passes on Pass-1 and `D50`/`D100`), computing only cache-miss SMILES
        (e.g. newly hydrated Pass-2 regioisomers or `catalog_pool` additions) and stitching into exact shortlist order.
        """
        if self.forward_scorer is None or not spectra or not smiles_list:
            return None, None, None, None, None
        predictor = getattr(self.forward_scorer, "predictor", None)
        cfg = getattr(self.forward_scorer, "config", None) or MatchConfig()
        is_ensemble = isinstance(predictor, MeanSpectrumPredictor) and len(predictor.members) >= 2

        cached_ev = getattr(context, "forward_peak_evidence", None)
        cached_scores = getattr(context, "forward_peak_scores", None)
        cached_members = getattr(context, "forward_member_scores", None)
        cached_index = getattr(context, "forward_smiles_index", None)
        cached_scorer_id = getattr(context, "forward_scorer_id", None)
        cached_spectra = getattr(context, "forward_spectra", None)

        spectra_match = (
            cached_spectra is not None
            and len(cached_spectra) == len(spectra)
            and all(a is b for a, b in zip(cached_spectra, spectra, strict=True))
        )
        members_ok = (not is_ensemble) or (cached_members is not None and len(cached_members) == len(predictor.members))
        if (
            cached_ev is not None
            and cached_scores is not None
            and cached_index is not None
            and cached_scorer_id == id(self.forward_scorer)
            and spectra_match
            and members_ok
        ):
            hit_rows = [cached_index.get(s) for s in smiles_list]
            if all(row is not None for row in hit_rows):
                idx = [int(row) for row in hit_rows if row is not None]
                sub_scores = np.asarray(cached_scores[idx], dtype=np.float64)
                sub_ev = _slice_peak_evidence(cached_ev, idx)
                if is_ensemble:
                    sub_members = tuple(
                        np.asarray(m[idx], dtype=np.float64) if m is not None else None for m in cached_members
                    )
                    fg_np, fg_gen = self._extract_fg_members(sub_members)
                else:
                    fg_np, fg_gen = sub_scores, None
                fg_pred_prec_new, fg_excl_net_new = peak_evidence_prec_excl_net(sub_scores, sub_ev)
                return sub_ev, fg_np, fg_gen, fg_pred_prec_new, fg_excl_net_new

            if any(row is not None for row in hit_rows):
                miss_smiles: list[str] = []
                miss_lookup: dict[str, int] = {}
                miss_rows: list[int | None] = []
                for smi, hit_row in zip(smiles_list, hit_rows, strict=True):
                    if hit_row is not None:
                        miss_rows.append(None)
                    else:
                        if smi not in miss_lookup:
                            miss_lookup[smi] = len(miss_smiles)
                            miss_smiles.append(smi)
                        miss_rows.append(miss_lookup[smi])

                if is_ensemble:
                    miss_res = ensemble_explained_by_peak(predictor, cfg, spectra, miss_smiles)
                    if (
                        miss_res.scores is not None
                        and miss_res.evidence is not None
                        and len(miss_res.member_scores) == len(cached_members)
                    ):
                        stitched_ev = _stitch_peak_evidence(cached_ev, miss_res.evidence, hit_rows, miss_rows)
                        if stitched_ev is not None:
                            sub_scores = _stitch_vector(cached_scores, miss_res.scores, hit_rows, miss_rows)
                            stitched_members = tuple(
                                _stitch_vector(h_m, m_m, hit_rows, miss_rows)
                                if (h_m is not None and m_m is not None)
                                else None
                                for h_m, m_m in zip(cached_members, miss_res.member_scores, strict=True)
                            )
                            fg_np, fg_gen = self._extract_fg_members(stitched_members)
                            fg_pred_prec_new, fg_excl_net_new = peak_evidence_prec_excl_net(sub_scores, stitched_ev)
                            return stitched_ev, fg_np, fg_gen, fg_pred_prec_new, fg_excl_net_new
                elif hasattr(self.forward_scorer, "explained_by_peak"):
                    miss_sc, miss_ev = self.forward_scorer.explained_by_peak(spectra, miss_smiles)
                    if miss_sc is not None and miss_ev is not None:
                        stitched_ev = _stitch_peak_evidence(cached_ev, miss_ev, hit_rows, miss_rows)
                        if stitched_ev is not None:
                            sub_scores = _stitch_vector(
                                cached_scores, np.asarray(miss_sc, dtype=np.float64), hit_rows, miss_rows
                            )
                            fg_pred_prec_new, fg_excl_net_new = peak_evidence_prec_excl_net(sub_scores, stitched_ev)
                            return stitched_ev, sub_scores, None, fg_pred_prec_new, fg_excl_net_new

        # Fallback: score the full shortlist fresh (e.g. uncached replay, custom scorer, or unit tests).
        if is_ensemble:
            ens_res = ensemble_explained_by_peak(predictor, cfg, spectra, smiles_list)
            peak_evidence = ens_res.evidence
            fg_np, fg_gen = self._extract_fg_members(ens_res.member_scores)
            fg_pred_prec_new, fg_excl_net_new = peak_evidence_prec_excl_net(ens_res.scores, peak_evidence)
            return peak_evidence, fg_np, fg_gen, fg_pred_prec_new, fg_excl_net_new
        if hasattr(self.forward_scorer, "explained_by_peak"):
            sc, peak_evidence = self.forward_scorer.explained_by_peak(spectra, smiles_list)
            fg_np = np.asarray(sc, dtype=np.float64) if sc is not None else None
            fg_pred_prec_new, fg_excl_net_new = peak_evidence_prec_excl_net(fg_np, peak_evidence)
            return peak_evidence, fg_np, None, fg_pred_prec_new, fg_excl_net_new
        return None, None, None, None, None

    def _wide_v4_inputs(self, candidates, context: StageContext) -> WideV4ShortlistInputs:
        """Collect all top-50/100 shortlist runtime signals for `wide-v4` (`< 20 ms/mol`, zero extra GPU loads)."""
        k = len(candidates)
        spectra = context.evidence.spectra

        # 1. Unmasked `(raw_selector_score, spectral_selector_score, peak_reader_score)` over full pool for parity!
        raw_sel = np.full(k, np.nan, dtype=np.float64)
        spec_sel = np.full(k, np.nan, dtype=np.float64)
        pr_sel = np.full(k, np.nan, dtype=np.float64)
        if self.selector_orderer is not None and hasattr(self.selector_orderer, "unmasked_components"):
            pool = context.pool
            pool_raw, pool_spec, pool_pr = self.selector_orderer.unmasked_components(pool)
            pool_idx_by_key = {(c.structure_key, c.smiles): i for i, c in enumerate(pool)}
            for i, cand in enumerate(candidates):
                pi = pool_idx_by_key.get((cand.structure_key, cand.smiles))
                if pi is not None:
                    raw_sel[i] = pool_raw[pi]
                    spec_sel[i] = pool_spec[pi]
                    pr_sel[i] = pool_pr[pi]
        else:
            pr_sel = np.asarray([float(c.selector_score or 0.0) for c in candidates], dtype=np.float64)

        # 2. Per-member 2-FG/3-FG + PeakEvidence (sliced from `pool/fragment-judge` cache when available).
        smiles_list = [c.smiles for c in candidates]
        peak_evidence, fg_np, fg_gen, fg_pred_prec_new, fg_excl_net_new = self._forward_peak_inputs(
            spectra, smiles_list, context
        )

        # 3. `rtr-d2z` scores on ONLY the top-50 finalists (and base `rte-1b-all` on non-direct queries so
        #    `rtr_minus_rte_z` reflects `rtr-d2z - rte-1b-all` instead of `rtr-d2z - rtr-d2z == 0`)!
        rtr_d2z = None
        base_rte = None
        if self.rtr_d2z_scorer is not None and spectra:
            rtr_d2z = np.asarray(self.rtr_d2z_scorer.scores(spectra, smiles_list), dtype=np.float64)
            if self.base_rte_scorer is not None and not any(s.adduct in _DIRECT_ADDUCTS for s in spectra):
                base_rte = np.asarray(self.base_rte_scorer.scores(spectra, smiles_list), dtype=np.float64)

        # 4. Soft `ReferenceReadings` on ONLY finalists with `library_score > 0` (`< 0.5 ms/mol`)!
        rr_map: dict[str, ReferenceReadings] = {}
        if self._reference_reader is not None and spectra:
            ref_cands = [
                Candidate(
                    structure_key=c.structure_key,
                    smiles=c.smiles,
                    score=float(c.library_score or 0.0),
                    mass_error_ppm=float(c.mass_error_ppm),
                )
                for c in candidates
                if c.library_score is not None and c.library_score > 0.0
            ]
            if ref_cands:
                compared = (
                    spectra if self._peak_cleaner is None else tuple(self._peak_cleaner.clean(s) for s in spectra)
                )
                for rr in self._reference_reader.readings(compared, ref_cands):
                    rr_map[rr.structure_key] = rr

        # 5. Opt-in cached non-NP `MoleculeAnalogs` (`wide-v4.5`, zero extra spectrum searches).
        molecule_analogs = None
        structure_fingerprinter = None
        if self.needs_analog_generator and self._analog_generator is not None and spectra:
            pooled_fn = getattr(self._analog_generator, "pooled_analogs", None)
            if pooled_fn is not None:
                molecule_analogs = pooled_fn(context.evidence)
            structure_fingerprinter = getattr(self._analog_generator, "structure_fingerprinter", None)

        return WideV4ShortlistInputs(
            raw_selector_score=raw_sel,
            spectral_selector_score=spec_sel,
            peak_reader_score=pr_sel,
            spectra=spectra,
            peak_evidence=peak_evidence,
            fg_np_score=fg_np,
            fg_gen_score=fg_gen,
            fg_pred_prec_new=fg_pred_prec_new,
            fg_excl_net_new=fg_excl_net_new,
            rtr_d2z_score=rtr_d2z,
            base_rte_score=base_rte,
            reference_readings=rr_map,
            molecule_analogs=molecule_analogs,
            structure_fingerprinter=structure_fingerprinter,
        )

    def contest(self, ranking: RankedList, context: StageContext):
        """The exact first distinct eligible `shortlist_depth` (25 or 50), log positions and margins."""
        entries = ranking.in_order
        positions = list(shortlist_positions(ranking, context, self.keyer, depth=self.shortlist_depth).values())
        candidates = [entries[i].pooled for i in positions]
        if len(positions) < 2 or any(candidate is None for candidate in candidates):
            return (), np.empty(0), np.empty(0)
        if self.evidence_set in WIDE_V5_SETS and self.composite_v5_runtime is not None:
            v4_inputs = self._wide_v4_inputs(candidates, context)
            smiles_list = [c.smiles for c in candidates]
            spectra = context.evidence.spectra
            judge_spec_scores = None
            judge_formula_scores = None
            judge_n_tokens = None
            if (
                self.structure_judge is not None
                and spectra
                and hasattr(self.structure_judge, "spectrum_log_probabilities")
            ):
                sp_mat = np.asarray(
                    self.structure_judge.spectrum_log_probabilities(spectra, smiles_list), dtype=np.float64
                )
                if sp_mat.ndim == 2 and sp_mat.shape == (len(spectra) + 1, len(candidates)):
                    judge_spec_scores = sp_mat[:-1]
                    judge_formula_scores = sp_mat[-1]
                if hasattr(self.structure_judge, "_sequence"):
                    judge_n_tokens = np.asarray(
                        [
                            float(len(seq[0])) if (seq := self.structure_judge._sequence(smi)) is not None else np.nan
                            for smi in smiles_list
                        ],
                        dtype=np.float64,
                    )
            v5_inputs = WideV5ShortlistInputs(
                **{field: getattr(v4_inputs, field) for field in WideV4ShortlistInputs.model_fields},
                judge_spec_scores=judge_spec_scores,
                judge_formula_scores=judge_formula_scores,
                judge_n_tokens=judge_n_tokens,
            )
            full_mat, l_top3, l_few = wide_v5_feature_matrix(candidates, v5_inputs)
            scores = self.composite_v5_runtime.score_shortlist(full_mat, smiles_list, l_top3, l_few)
            return positions, np.zeros(len(positions), dtype=np.float64), scores
        if self.evidence_set in WIDE_V4_FAMILY_SETS and self.composite_runtime is not None:
            v4_inputs = self._wide_v4_inputs(candidates, context)
            if self.evidence_set in WIDE_V4_5_SETS:
                full_mat, l_top3, l_few = wide_v4_5_feature_matrix(candidates, v4_inputs)
            else:
                full_mat, l_top3, l_few = wide_v4_feature_matrix(candidates, v4_inputs)
            smiles_list = [c.smiles for c in candidates]
            scores = self.composite_runtime.score_shortlist(full_mat, smiles_list, l_top3, l_few)
            # Composite scores already incorporate `-log_place` before within-molecule z-normalization.
            return positions, np.zeros(len(positions), dtype=np.float64), scores
        if self.evidence_set in WIDE_V3_SETS:
            selector_scores = [entries[i].score for i in positions]
            guard_led = [
                bool(score is not None and np.isfinite(score) and score >= GUARD_SCORE_CUTOFF)
                for score in selector_scores
            ]
            features = rank_features_for(
                candidates,
                self.evidence_set,
                selector_scores=selector_scores,
                guard_led=guard_led,
            )
        elif self.evidence_set is not None:
            features = rank_features_for(candidates, self.evidence_set)
        else:
            features = rank_features(candidates, self.evidence)
        margins = np.mean([m.predict(features, raw_score=True, num_threads=1) for m in self.models], axis=0)
        return positions, features[:, 0], margins

    @staticmethod
    def corrected(ranking, contest, scale=1.0):
        positions, log_places, margins = contest
        if not len(positions):
            return ranking
        order = np.argsort(-(scale * margins - log_places), kind="stable")
        return reordered_shortlist(ranking, positions, order)

    def _staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        contest = self.contest(ranking, context)
        stock = self.corrected(ranking, contest)
        if self.downstream is None:
            return stock
        positions = shortlist_positions(stock, context, self.keyer)
        leader = stock.in_order[next(iter(positions.values()))].pooled if positions else None
        if not eligible_query(context, leader.library_score if leader is not None else None):
            return stock
        adjusted = ranking
        if self.downstream.selector_weights is not None:
            slots, features = selector_contest(ranking, context, self.keyer)
            adjusted = selector_reordered(ranking, slots, features, self.downstream.selector_weights)
        if adjusted is not ranking:
            contest = self.contest(adjusted, context)
        return self.corrected(adjusted, contest, self.downstream.margin_scale)
