"""Apply the learned correction to the selector's first 25 (or 50) eligible connectivity keys."""

from collections.abc import Collection, Sequence
from typing import Any

import lightgbm as lgb
import numpy as np

from src.candidates.astra_vote import RetrievalSignals
from src.candidates.b_downstream import DownstreamCalibration, eligible_query, selector_contest, selector_reordered
from src.candidates.base import BaseRankingStage
from src.candidates.datamodels import Candidate, RankedList, ReferenceReadings, StageContext
from src.candidates.neon_fusion import NeonRetrievalSignals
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
    WIDE_V6_SETS,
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
from src.candidates.wide_v6_arbitrator import WideV6ArbitratorRuntime, WideV6ArbitratorSpec
from src.chem.connectivity_key import ConnectivityKeyer
from src.forward.datamodels import MatchConfig, PeakEvidence
from src.forward.ensemble_predictor import (
    MeanSpectrumPredictor,
    ensemble_explained_by_peak,
    stitch_peak_evidence,
    stitch_vector,
)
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


def extract_judge_multi_scan_inputs(
    structure_judge: Any,
    spectra: Sequence[Spectrum],
    smiles_list: Sequence[str],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Extract `(judge_spec_scores, judge_formula_scores, judge_n_tokens)` for `wide-v5` / `wide-v6`."""
    judge_spec_scores = None
    judge_formula_scores = None
    judge_n_tokens = None
    if not smiles_list or structure_judge is None or not spectra:
        return judge_spec_scores, judge_formula_scores, judge_n_tokens
    if hasattr(structure_judge, "spectrum_log_probabilities"):
        sp_mat = np.asarray(structure_judge.spectrum_log_probabilities(spectra, smiles_list), dtype=np.float64)
        if sp_mat.ndim == 2 and sp_mat.shape == (len(spectra) + 1, len(smiles_list)):
            judge_spec_scores = sp_mat[:-1]
            judge_formula_scores = sp_mat[-1]
    if hasattr(structure_judge, "_sequence"):
        judge_n_tokens = np.asarray(
            [
                float(len(seq[0])) if (seq := structure_judge._sequence(smi)) is not None else np.nan
                for smi in smiles_list
            ],
            dtype=np.float64,
        )
    return judge_spec_scores, judge_formula_scores, judge_n_tokens


def _prec_excl_net(
    scores: np.ndarray | None,
    evidence: PeakEvidence | None,
    expected_len: int | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return `(fg_pred_prec_new, fg_excl_net_new)` or `(None, None)` when forward scoring abstained or mismatched."""
    if scores is None or (expected_len is not None and len(scores) != expected_len):
        return None, None
    fg_pred_prec_new, fg_excl_net_new = peak_evidence_prec_excl_net(scores, evidence)
    if expected_len is not None and (len(fg_pred_prec_new) != expected_len or len(fg_excl_net_new) != expected_len):
        return None, None
    return fg_pred_prec_new, fg_excl_net_new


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
        wide_v6_spec: WideV6ArbitratorSpec | None = None,
        wide_v6_requires_analog_max: bool = False,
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
        self.wide_v6_runtime = WideV6ArbitratorRuntime(wide_v6_spec) if wide_v6_spec is not None else None
        self.wide_v6_requires_analog_max = bool(
            wide_v6_requires_analog_max or (wide_v6_spec is not None and wide_v6_spec.requires_analog_max)
        )
        self.selector_orderer = selector_orderer
        self.forward_scorer = forward_scorer
        self.forward_member_names = tuple(forward_member_names) if forward_member_names is not None else None
        self.rtr_d2z_scorer = rtr_d2z_scorer
        self.base_rte_scorer = base_rte_scorer
        self.structure_judge = structure_judge
        self._reference_reader: ReferenceReader | None = None
        self._peak_cleaner: PeakCleaner | None = None
        self._analog_generator: Any = None
        self.last_gate_weight: float | None = None
        self.last_arm_r_molecule_id: str | None = None
        self.last_vote_signals: dict[str, RetrievalSignals] = {}
        self.last_neon_r_signals: dict[str, NeonRetrievalSignals] = {}
        self.last_arm_r_scores: dict[tuple[str, str], tuple[float, float]] = {}
        self.last_arm_r_g_v5: float = 0.0
        self.last_arm_r_max_lib: float = 0.0

    @property
    def needs_reference_reader(self) -> bool:
        return self.evidence_set in WIDE_COMPOSITE_SETS

    @property
    def needs_analog_generator(self) -> bool:
        if self.evidence_set in WIDE_V4_5_SETS:
            return True
        if self.evidence_set in WIDE_V6_SETS:
            return self.wide_v6_requires_analog_max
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
                fg_pred_prec_new, fg_excl_net_new = _prec_excl_net(sub_scores, sub_ev, len(smiles_list))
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
                        stitched_ev = stitch_peak_evidence(cached_ev, miss_res.evidence, hit_rows, miss_rows)
                        if stitched_ev is not None:
                            sub_scores = stitch_vector(cached_scores, miss_res.scores, hit_rows, miss_rows)
                            stitched_members = tuple(
                                stitch_vector(h_m, m_m, hit_rows, miss_rows)
                                if (h_m is not None and m_m is not None)
                                else None
                                for h_m, m_m in zip(cached_members, miss_res.member_scores, strict=True)
                            )
                            fg_np, fg_gen = self._extract_fg_members(stitched_members)
                            fg_pred_prec_new, fg_excl_net_new = _prec_excl_net(
                                sub_scores, stitched_ev, len(smiles_list)
                            )
                            return stitched_ev, fg_np, fg_gen, fg_pred_prec_new, fg_excl_net_new
                elif hasattr(self.forward_scorer, "explained_by_peak"):
                    miss_sc, miss_ev = self.forward_scorer.explained_by_peak(spectra, miss_smiles)
                    if miss_sc is not None and miss_ev is not None:
                        stitched_ev = stitch_peak_evidence(cached_ev, miss_ev, hit_rows, miss_rows)
                        if stitched_ev is not None:
                            sub_scores = stitch_vector(
                                cached_scores, np.asarray(miss_sc, dtype=np.float64), hit_rows, miss_rows
                            )
                            fg_pred_prec_new, fg_excl_net_new = _prec_excl_net(
                                sub_scores, stitched_ev, len(smiles_list)
                            )
                            return stitched_ev, sub_scores, None, fg_pred_prec_new, fg_excl_net_new

        # Fallback: score the full shortlist fresh (e.g. uncached replay, custom scorer, or unit tests).
        if is_ensemble:
            ens_res = ensemble_explained_by_peak(predictor, cfg, spectra, smiles_list)
            peak_evidence = ens_res.evidence
            fg_np, fg_gen = self._extract_fg_members(ens_res.member_scores)
            fg_pred_prec_new, fg_excl_net_new = _prec_excl_net(ens_res.scores, peak_evidence, len(smiles_list))
            return peak_evidence, fg_np, fg_gen, fg_pred_prec_new, fg_excl_net_new
        if hasattr(self.forward_scorer, "explained_by_peak"):
            sc, peak_evidence = self.forward_scorer.explained_by_peak(spectra, smiles_list)
            fg_np = np.asarray(sc, dtype=np.float64) if sc is not None else None
            fg_pred_prec_new, fg_excl_net_new = _prec_excl_net(fg_np, peak_evidence, len(smiles_list))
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

    def wide_v5_inputs(self, candidates, context: StageContext) -> WideV5ShortlistInputs:
        """Collect all top-K shortlist runtime signals for `wide-v5` and `wide-v6_R`."""
        v4_inputs = self._wide_v4_inputs(candidates, context)
        smiles_list = [c.smiles for c in candidates]
        judge_spec_scores, judge_formula_scores, judge_n_tokens = extract_judge_multi_scan_inputs(
            self.structure_judge, context.evidence.spectra, smiles_list
        )
        return WideV5ShortlistInputs(
            **{field: getattr(v4_inputs, field) for field in WideV4ShortlistInputs.model_fields},
            judge_spec_scores=judge_spec_scores,
            judge_formula_scores=judge_formula_scores,
            judge_n_tokens=judge_n_tokens,
        )

    def contest(self, ranking: RankedList, context: StageContext):
        """The exact first distinct eligible `shortlist_depth` (25, 40, or 50), log positions and margins."""
        self.last_gate_weight = None
        self.last_neon_r_signals = {}
        entries = ranking.in_order
        positions = list(shortlist_positions(ranking, context, self.keyer, depth=self.shortlist_depth).values())
        candidates = [entries[i].pooled for i in positions]
        if not positions or any(candidate is None for candidate in candidates):
            return (), np.empty(0), np.empty(0)
        if self.evidence_set in WIDE_V6_SETS and self.wide_v6_runtime is not None:
            v5_inputs = self.wide_v5_inputs(candidates, context)
            ckey_by_smiles = {cand.smiles: (self.keyer.key(cand.smiles) or cand.structure_key) for cand in candidates}
            scored_r = self.wide_v6_runtime.score_arm_r(candidates, v5_inputs, connectivity_key_of=ckey_by_smiles)
            g_v5 = float(scored_r["g_v5"])
            max_lib = float(scored_r["max_lib"])
            self.last_gate_weight = g_v5
            mol_id = context.evidence.molecule_id
            self.last_arm_r_molecule_id = mol_id
            # Clear prior pass cache so Pass-2 seat-pinning can never mix Pass-1 and Pass-2 z-normalized scores.
            self.last_arm_r_scores = {}
            self.last_vote_signals = scored_r.get("vote_signals", {})
            self.last_neon_r_signals = scored_r.get("neon_r_signals", {})
            for cand, sc1, sr in zip(scored_r["clean_r"], scored_r["s_c1_clean"], scored_r["s_r_clean"], strict=True):
                ck = ckey_by_smiles.get(cand.smiles) or cand.structure_key
                self.last_arm_r_scores[(ck, cand.smiles)] = (float(sc1), float(sr))
            self.last_arm_r_g_v5 = g_v5
            self.last_arm_r_max_lib = max_lib
            if len(positions) < 2:
                return (), np.empty(0), np.empty(0)
            p_r_clean = scored_r["p_r_clean"]
            margins = np.full(len(positions), -1e9, dtype=np.float64)
            # Assign scores ordered identically to `r_perm` (preserving probabilities and canonical ties).
            r_perm = scored_r["r_perm"]
            if len(set(p_r_clean.tolist())) < len(p_r_clean):
                for rank_pos, clean_idx in enumerate(r_perm):
                    orig_pos = scored_r["clean_r_indices"][clean_idx]
                    margins[orig_pos] = float(len(r_perm) - rank_pos)
            else:
                for clean_idx, orig_pos in enumerate(scored_r["clean_r_indices"]):
                    margins[orig_pos] = float(p_r_clean[clean_idx])
            return positions, np.zeros(len(positions), dtype=np.float64), margins
        if len(positions) < 2:
            return (), np.empty(0), np.empty(0)
        if self.evidence_set in WIDE_V5_SETS and self.composite_v5_runtime is not None:
            v5_inputs = self.wide_v5_inputs(candidates, context)
            smiles_list = [c.smiles for c in candidates]
            full_mat, l_top3, l_few = wide_v5_feature_matrix(candidates, v5_inputs)
            scores = self.composite_v5_runtime.score_shortlist(full_mat, smiles_list, l_top3, l_few)
            self.last_gate_weight = self.composite_v5_runtime.last_gate_weight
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
