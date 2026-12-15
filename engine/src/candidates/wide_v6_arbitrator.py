
from __future__ import annotations

import json
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from pydantic import ConfigDict, Field, model_validator
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdMolDescriptors
from scipy.optimize import minimize

from src.candidates.astra_vote import AstraVote, AstraVoteSpec, retrieval_signals
from src.candidates.cross_arm_d_ranker import (
    BeamCandidateProvenance,
    CrossArmDRankerSpec,
    _peak_metrics_vs_base,
)
from src.candidates.datamodels import (
    DecoderShareConfig,
    FragmentShareConfig,
    PooledCandidate,
    PoolGroupConfig,
    PoolGroupName,
    PoolOrder,
    TowersTerm,
    World,
)
from src.candidates.dual_arm_fusion import (
    DEFAULT_CBW_ECHO_TAN,
    DEFAULT_DEFER_MAX_PER_CLUSTER,
    DEFAULT_DEFER_THRESHOLD,
    DEFAULT_FALSIFY_DELTA_DEC_NET,
    DEFAULT_FALSIFY_DELTA_FG,
    DEFAULT_FALSIFY_DELTA_RTE,
    DEFAULT_TIER0_GV5_THRESHOLD,
    DEFAULT_TIER0_MAX_D_SEATS,
    DEFAULT_TIER0_MAX_LIB_THRESHOLD,
    DEFAULT_TIER1_PIN_R,
    DEFAULT_TIER2_INSURANCE_R,
    DEFAULT_TIER2_TOP_D_SLOTS,
    ArmCandidate,
    BeamEntry,
    CandidateSpectralScores,
    CbwSeed,
    FalsificationVerdict,
    StrictOrthogonalFalsificationGate,
    UnfilteredBeamStats,
    compute_pc_rte_fg_tan,
    is_cbw_echo_knockoff,
    max_cbw_tanimoto,
    morgan2_fingerprint,
    morgan2_tanimoto,
    non_destructive_cluster_defer,
)
from src.candidates.listwise_bagging import subsample_query_groups
from src.candidates.neon_fusion import (
    NeonArmDSignals,
    NeonFusionRuntime,
    NeonFusionSpec,
    neon_arm_d_signals,
    neon_retrieval_signals,
)
from src.candidates.option_z_repair import (
    OptionZPostBeamRepairer,
    OptionZRepairConfig,
    OptionZRepairResult,
    Stage2BaseScores,
)
from src.candidates.selector_features import TermsOrder
from src.candidates.selector_rank_correction import _formula_group_arrays
from src.candidates.wide_v5_features import (
    WIDE_V5_DOCFREE_COLS,
    WIDE_V5_FORMULA_RANKER_COLS,
    WIDE_V5_WRITER_COLS,
    WideV5ShortlistInputs,
    _affine_stats_v5,
    _canonical_tie_key,
    _mean_finite_arrays,
    _peak_evidence_features_canonical,
    _safe_affine_std,
    filter_active_ranking_groups,
    mrr_listwise_softmax_fobj,
    wide_v5_feature_matrix,
)
from src.common.datamodels import FrozenModel
from src.forward.datamodels import PeakEvidence
from src.forward.ensemble_predictor import EnsemblePeakResult
from src.spectra.datamodels import Spectrum

WIDE_V6_SCHEMA_VERSION = 6

# Target make-up M3 = (20% references, 27% catalog [database + pubchem], 53% nowhere).
M3_CLASS_MIX: tuple[float, float, float] = (0.20, 0.27, 0.53)
MAX_ARBITRATOR_PRIOR_SHIFT_NATS = 0.30

ArmDScorer = Callable[
    [Sequence[PooledCandidate], Sequence[PooledCandidate], "WideV6DInputs"],
    Sequence[float] | np.ndarray,
]


class DualArmArbitratorConfig(FrozenModel):
    """Opt-in serving configuration for `wide-v6` Dual-Arm Arbitrator + Phase-3 `R_cross_only` (`S111`)."""

    astra_batch: Literal[1, 2, 3, 4, 5, 6] | None = None
    # S118 keeps member evidence and aligns formula ranks across the non-analog writers.
    align_writer_signals: bool = Field(default=False, exclude_if=lambda flag: not flag)
    late_retrieval_judges: bool = Field(default=False, exclude_if=lambda flag: not flag)
    stable_reserve: bool = Field(default=False, exclude_if=lambda flag: not flag)
    enable_beam_pubchem_rescue: bool = True
    enable_r_cross_only: bool = True
    r_cross_only_config: OptionZRepairConfig = Field(default_factory=lambda: R_cross_only_config())
    arm_r_cap: int = Field(default=40, ge=1, le=200)
    arm_d_cap: int = Field(default=30, ge=1, le=200)
    top_k: int = Field(default=25, ge=1, le=70)
    protected_catalog_top_k: int = Field(default=25, ge=1, le=70)
    cbw_echo_tanimoto: float = DEFAULT_CBW_ECHO_TAN
    defer_threshold: float = DEFAULT_DEFER_THRESHOLD
    defer_max_per_cluster: int = DEFAULT_DEFER_MAX_PER_CLUSTER
    # Retained for S110-S114 settings_fingerprint compatibility; live crossover mass filtering uses
    # `dual_arm_packet.written_mass_tolerance_ppm` (`written.generator.mass_tolerance_ppm`).
    written_mass_tolerance_ppm: float = Field(default=15.0, gt=0.0)

    # Default None keeps all S1-S115 profile `settings_fingerprint`s 100% bit-exact immutable.
    writer_relocations_top_k: int | None = Field(default=None, ge=1, le=50, exclude_if=lambda value: value is None)
    writer_relocations_cap: int | None = Field(default=None, ge=1, le=200, exclude_if=lambda value: value is None)
    writer_relocations_max_lib: float | None = Field(
        default=None, ge=0.0, le=1.0, exclude_if=lambda value: value is None
    )
    # Optional extra echo-free decoder judges as `(alias, network_name)` pairs scored on the shortlisted
    # Arm-R + Arm-D union right before `NeonFusionRuntime.apply(...)` (`S116`). Default `None` leaves
    # `S1-S115` settings fingerprints bit-exact unchanged.
    extra_judge_networks: tuple[tuple[str, str], ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def extra_judge_network_names(self) -> tuple[str, ...]:
        """Release names of configured extra arbitrator judges (empty when unset)."""
        if self.extra_judge_networks is None:
            return ()
        return tuple(network_name for _, network_name in self.extra_judge_networks)

    @model_validator(mode="after")
    def _validate_extra_judge_networks(self) -> DualArmArbitratorConfig:
        if self.late_retrieval_judges and (
            self.astra_batch != 5 or tuple(a for a, _ in self.extra_judge_networks or ()) != ("disc", "rtr10")
        ):
            raise ValueError("Late retrieval requires the B12 path and the disc and rtr10 judges")
        if self.extra_judge_networks is None:
            return self
        if not self.extra_judge_networks:
            raise ValueError("extra_judge_networks must be None or a non-empty tuple of (alias, network_name) pairs")
        seen_aliases: set[str] = set()
        seen_networks: set[str] = set()
        for alias, network_name in self.extra_judge_networks:
            if not alias.strip() or not network_name.strip():
                raise ValueError("extra_judge_networks entries must have non-empty alias and network_name")
            if alias in seen_aliases:
                raise ValueError(f"extra_judge_networks names alias {alias!r} twice")
            if network_name in seen_networks:
                raise ValueError(f"extra_judge_networks names network {network_name!r} twice")
            seen_aliases.add(alias)
            seen_networks.add(network_name)
        return self


# ---------------------------------------------------------------------------
# 1. PoolSelector_R Helpers
# ---------------------------------------------------------------------------

ARM_R_GROUPS: tuple[PoolGroupName, ...] = (
    PoolGroupName.PUBCHEM,
    PoolGroupName.EDITS,
    PoolGroupName.REGIOISOMERS,
    PoolGroupName.PUBCHEM_EDITS,
)
ALLOWED_ARM_R_WORLDS: frozenset[World] = frozenset({World.REFERENCES, World.DATABASE, World.PUBCHEM})
ARM_R_GROUP_FLAG_COLS: tuple[str, ...] = (
    "is_database",
    "is_pubchem",
    "is_edits",
    "is_regioisomer",
    "is_pubchem_edit",
)


def build_arm_r_terms_order(
    *,
    order: PoolOrder = PoolOrder.CONFIDENT_LIBRARY_THEN_ANALOG_AND_TOWERS,
    library_confidence: float = 0.8,
    tower_weight: float = 0.5,
    decoder_weight: float = 0.1,
    decoder_temperature: float = 4.0,
    decoder_formula_share: float = 1.0,
    fragment_weight: float | None = 0.3,
    pubchem_penalty: float = 0.15,
    pubchem_kept: int = 300,
    edits_penalty: float = 0.10,
    regioisomers_penalty: float = 0.10,
    pubchem_edits_penalty: float = 0.10,
    extra_terms: tuple[str, ...] = (),
    towers_term: TowersTerm = TowersTerm.TOWERS,
    pool_groups: Sequence[PoolGroupConfig] | None = None,
) -> TermsOrder:
    """Build a `PoolSelector_R` `TermsOrder` with `DecoderShareConfig(temperature=4.0)`, zero `WRITTEN`,
    and explicit non-collapsed `REGIOISOMERS` & `PUBCHEM_EDITS` group configs."""
    if pool_groups is None:
        groups: tuple[PoolGroupConfig, ...] = (
            PoolGroupConfig(name=PoolGroupName.PUBCHEM, penalty=pubchem_penalty, judged_apart=True, kept=pubchem_kept),
            PoolGroupConfig(name=PoolGroupName.EDITS, penalty=edits_penalty),
            PoolGroupConfig(name=PoolGroupName.REGIOISOMERS, penalty=regioisomers_penalty),
            PoolGroupConfig(name=PoolGroupName.PUBCHEM_EDITS, penalty=pubchem_edits_penalty),
        )
    else:
        groups = tuple(pool_groups)
        names = {g.name for g in groups}
        if PoolGroupName.WRITTEN in names:
            raise ValueError("PoolSelector_R TermsOrder cannot include PoolGroupName.WRITTEN")
        missing = [g for g in (PoolGroupName.REGIOISOMERS, PoolGroupName.PUBCHEM_EDITS) if g not in names]
        if missing:
            raise ValueError(
                f"PoolSelector_R TermsOrder must explicitly separate {[g.value for g in missing]} from EDITS"
            )

    decoder_share = DecoderShareConfig(
        weight=decoder_weight,
        temperature=decoder_temperature,
        formula_share=decoder_formula_share,
    )
    fragment_share = (
        FragmentShareConfig(weight=fragment_weight, groups=(), term="plain") if fragment_weight is not None else None
    )
    settings: dict[str, Any] = {
        "library_confidence": library_confidence,
        "tower_weight": tower_weight,
        "decoder_share": decoder_share,
        "pool_groups": groups,
        "fragment_share": fragment_share,
    }
    return TermsOrder.of(order, settings, extra_terms=extra_terms, towers_term=towers_term)


def _is_labelled_pool(obj: Any) -> bool:
    return (
        not isinstance(obj, PooledCandidate)
        and hasattr(obj, "molecule_world")
        and hasattr(obj, "true_world")
        and hasattr(obj, "features")
    )


def _validate_arm_r_labelled_pool(pool: Any) -> None:
    if pool.molecule_world not in ALLOWED_ARM_R_WORLDS or pool.true_world not in ALLOWED_ARM_R_WORLDS:
        raise ValueError(
            "PoolSelector_R fitting is DATABASE U PUBCHEM only; refused LabelledPool with "
            f"molecule_world={pool.molecule_world!r}, true_world={pool.true_world!r}"
        )


def filter_arm_r_candidates(
    candidates: Sequence[PooledCandidate] | Sequence[Any] | Any,
    *,
    true_world: World | None = None,
    molecule_world: World | None = None,
    true_keys: AbstractSet[str] = frozenset(),
) -> Any:
    """Strip pure `WRITTEN`-only decoys (`groups == frozenset({PoolGroupName.WRITTEN})`) from Arm R candidates,
    and refuse any `LabelledPool` or `World.NOWHERE` / `WRITTEN`-truth pool passed to `PoolSelector_R` fitting."""
    if molecule_world is not None and molecule_world not in ALLOWED_ARM_R_WORLDS:
        raise ValueError(
            f"PoolSelector_R fitting is DATABASE U PUBCHEM only; refused molecule_world={molecule_world!r}"
        )
    if true_world is not None and true_world not in ALLOWED_ARM_R_WORLDS:
        raise ValueError(f"PoolSelector_R fitting is DATABASE U PUBCHEM only; refused true_world={true_world!r}")

    if _is_labelled_pool(candidates):
        from src.candidates.selector_fit import LabelledPool

        if isinstance(candidates, LabelledPool):
            _validate_arm_r_labelled_pool(candidates)
            return candidates

    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise TypeError("filter_arm_r_candidates expects a sequence of PooledCandidate/LabelledPool or a LabelledPool")

    items = list(candidates)
    if items and _is_labelled_pool(items[0]):
        for pool in items:
            _validate_arm_r_labelled_pool(pool)
        return items

    kept: list[PooledCandidate] = []
    for cand in items:
        if not isinstance(cand, PooledCandidate):
            raise TypeError(f"expected PooledCandidate or LabelledPool, got {type(cand).__name__}")
        if cand.structure_key in true_keys and PoolGroupName.WRITTEN in cand.groups:
            raise ValueError(
                f"PoolSelector_R fitting refuses WRITTEN truth candidate {cand.structure_key!r} "
                "(DATABASE U PUBCHEM only)"
            )
        if cand.groups == frozenset({PoolGroupName.WRITTEN}):
            continue
        kept.append(cand)
    return kept


# ---------------------------------------------------------------------------
# 2. Quota Union & Phase-3 R_cross_only Integration
# ---------------------------------------------------------------------------


def _default_connectivity_key(candidate: Any) -> str:
    if isinstance(candidate, PooledCandidate):
        return candidate.structure_key
    if hasattr(candidate, "connectivity_key"):
        return str(candidate.connectivity_key)
    if hasattr(candidate, "key"):
        return str(candidate.key)
    if hasattr(candidate, "structure_key"):
        return str(candidate.structure_key)
    raise TypeError(f"cannot infer connectivity key from {type(candidate).__name__}")


def _resolve_key_fn(
    connectivity_key_of: Callable[[Any], str] | Mapping[str, str] | None,
) -> Callable[[Any], str]:
    if connectivity_key_of is None:
        return _default_connectivity_key
    if isinstance(connectivity_key_of, Mapping):
        mapping = connectivity_key_of

        def _from_map(cand: Any) -> str:
            smi = getattr(cand, "smiles", None)
            if smi and smi in mapping:
                return str(mapping[smi])
            return _default_connectivity_key(cand)

        return _from_map
    return connectivity_key_of


def _is_pure_written_cand(cand: Any) -> bool:
    if isinstance(cand, PooledCandidate):
        return cand.groups == frozenset({PoolGroupName.WRITTEN})
    if isinstance(cand, ArmCandidate):
        return cand.arm == "D"
    return False


class QuotaUnion(FrozenModel):
    """Deduplicated `Top-40 Arm R` U `Top-30 Arm D` (`<= 70` unique CKs, preserving Arm-R priority)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    arm_r: tuple[Any, ...]
    arm_d: tuple[Any, ...]
    candidates: tuple[Any, ...]
    connectivity_keys: tuple[str, ...]
    arm_d_mask: tuple[bool, ...]

    @property
    def arm_r_keys(self) -> frozenset[str]:
        return frozenset(k for k, is_d in zip(self.connectivity_keys, self.arm_d_mask, strict=True) if not is_d)

    @property
    def arm_d_keys(self) -> frozenset[str]:
        return frozenset(k for k, is_d in zip(self.connectivity_keys, self.arm_d_mask, strict=True) if is_d)


def assemble_quota_union(
    arm_r_candidates: Sequence[Any],
    arm_d_candidates: Sequence[Any],
    connectivity_key_of: Callable[[Any], str] | Mapping[str, str] | None = None,
    *,
    arm_r_cap: int = 40,
    arm_d_cap: int = 30,
) -> QuotaUnion:
    """Assemble deduplicated `Top-40 Arm R` U `Top-30 Arm D` (`<= 70` unique CKs), stripping any pure `WRITTEN`
    decoys from Arm R and preserving Arm-R priority on connectivity-key collisions."""
    if arm_r_cap < 0 or arm_d_cap < 0:
        raise ValueError("arm_r_cap and arm_d_cap must be >= 0")
    key_fn = _resolve_key_fn(connectivity_key_of)

    kept_r: list[Any] = []
    keys_r: list[str] = []
    seen_r: set[str] = set()
    for cand in arm_r_candidates:
        if len(kept_r) >= arm_r_cap:
            break
        if _is_pure_written_cand(cand):
            continue
        ck = key_fn(cand)
        if not ck or ck in seen_r:
            continue
        seen_r.add(ck)
        kept_r.append(cand)
        keys_r.append(ck)

    kept_d: list[Any] = []
    keys_d: list[str] = []
    seen_d: set[str] = set()
    for cand in arm_d_candidates:
        if len(kept_d) >= arm_d_cap:
            break
        ck = key_fn(cand)
        if not ck or ck in seen_r or ck in seen_d:
            continue
        seen_d.add(ck)
        kept_d.append(cand)
        keys_d.append(ck)

    candidates = (*kept_r, *kept_d)
    connectivity_keys = (*keys_r, *keys_d)
    arm_d_mask = (*(False for _ in kept_r), *(True for _ in kept_d))
    return QuotaUnion(
        arm_r=tuple(kept_r),
        arm_d=tuple(kept_d),
        candidates=candidates,
        connectivity_keys=connectivity_keys,
        arm_d_mask=arm_d_mask,
    )


def build_beam_provenance(
    wr1_beam: Sequence[BeamEntry],
    fp4_beam: Sequence[BeamEntry],
    pre_stats: UnfilteredBeamStats,
    zipf_sorted_entries: Sequence[BeamEntry],
    *,
    connectivity_key_of: Callable[[Any], str] | Mapping[str, str] | None = None,
    base_arm_d_ordered: Sequence[Any] = (),
) -> dict[str, BeamCandidateProvenance]:
    """Assemble permutation-invariant per-connectivity-key `BeamCandidateProvenance` from `ENS(wr1+fp4)` beams.

    When `base_arm_d_ordered` (already catalog-excluded, mass-filtered, cluster-deferred Arm D) is passed,
    numbers `ens_zipf_rank` strictly `1..len(base_arm_d_ordered)` to match `step3`/`step4` training semantics."""
    key_fn = _resolve_key_fn(connectivity_key_of)

    def _per_member(beam: Sequence[BeamEntry]) -> tuple[dict[str, int], dict[str, float]]:
        f_ranks: dict[str, int] = {}
        f_probs: dict[str, float] = {}
        seen_by_form: dict[str, set[str]] = {}
        for pos, entry in enumerate(beam, start=1):
            ck = key_fn(entry)
            if not ck:
                continue
            form = entry.formula or ""
            seen_f = seen_by_form.setdefault(form, set())
            if ck not in seen_f:
                seen_f.add(ck)
                rk = len(seen_f) if entry.formula is not None else int(entry.rank or pos)
                if ck not in f_ranks or rk < f_ranks[ck]:
                    f_ranks[ck] = rk
            if entry.formula_prob is not None and math.isfinite(float(entry.formula_prob)):
                f_probs[ck] = max(f_probs.get(ck, float(entry.formula_prob)), float(entry.formula_prob))
        return f_ranks, f_probs

    wr1_f_rk, wr1_f_prob = _per_member(wr1_beam)
    fp4_f_rk, fp4_f_prob = _per_member(fp4_beam)

    ens_zipf_rk: dict[str, int] = {}
    if base_arm_d_ordered:
        for cand in base_arm_d_ordered:
            ck = key_fn(cand)
            if not ck or ck in ens_zipf_rk:
                continue
            ens_zipf_rk[ck] = len(ens_zipf_rk) + 1
    else:
        for entry in zipf_sorted_entries:
            ck = key_fn(entry)
            if not ck or ck in ens_zipf_rk:
                continue
            ens_zipf_rk[ck] = len(ens_zipf_rk) + 1

    # Include any structure keys present on pre_stats even if `zipf_sorted_entries` didn't enumerate them first.
    all_cks: set[str] = set(ens_zipf_rk) | set(wr1_f_rk) | set(fp4_f_rk)
    for pos, skey in enumerate(pre_stats.unfiltered_keys, start=1):
        if not base_arm_d_ordered:
            ens_zipf_rk.setdefault(skey, pos)
        all_cks.add(skey)

    skey_to_ck: dict[str, str] = {}
    for entry in (*zipf_sorted_entries, *wr1_beam, *fp4_beam):
        ck = key_fn(entry)
        if ck and entry.key:
            skey_to_ck.setdefault(entry.key, ck)

    wr1_cks = {skey_to_ck.get(k, k) for k in pre_stats.wr1_keys} | set(wr1_f_rk)
    fp4_cks = {skey_to_ck.get(k, k) for k in pre_stats.fp4_keys} | set(fp4_f_rk)

    out: dict[str, BeamCandidateProvenance] = {}
    for ck in all_cks:
        fp = wr1_f_prob.get(ck)
        if fp is None:
            fp = fp4_f_prob.get(ck, math.nan)
        out[ck] = BeamCandidateProvenance(
            in_wr1=(ck in wr1_cks),
            in_fp4=(ck in fp4_cks),
            ens_zipf_rank=ens_zipf_rk.get(ck, 999),
            wr1_formula_rank=wr1_f_rk.get(ck, 999),
            fp4_formula_rank=fp4_f_rk.get(ck, 999),
            formula_prob=float(fp),
        )
    return out


def R_cross_only_config() -> OptionZRepairConfig:
    """Phase-3 `R_cross_only` Option-Z configuration: crossover-only (`beam10 x pool15`, `<= 100`),
    zero Regio/AttReloc decoys, and zero Stage-2 RTE Winner's Curse (`stage2_rte_weight=0.0`)."""
    return OptionZRepairConfig(
        enable_regioisomers=False,
        enable_attachment_relocations=False,
        enable_crossover=True,
        crossover_beam_k=10,
        crossover_pool_k=15,
        crossover_max_total=100,
        stage2_rte_weight=0.0,
    )


class RCrossOnlyMergeResult(FrozenModel):
    """Merged Arm-D pool after running Phase-3 `R_cross_only` (`beam10 x pool15`) crossover."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    merged_candidates: tuple[Any, ...]
    crossover_candidates: tuple[Any, ...]
    is_crossover: tuple[bool, ...]
    stage2_pure_untouched: tuple[float, ...]
    stage2_fg_pred_prec: tuple[float, ...]
    stage2_fg_excl_net: tuple[float, ...]
    stage2_fg_members: tuple[tuple[float, float], ...] = ()
    stage2_fg_idf_cosine: tuple[float, ...] = ()
    stage2_fg_min_scan: tuple[float, ...] = ()
    stage2_score: tuple[float, ...] = ()
    cross_frag_balance: tuple[float, ...] = ()
    beam10: tuple[str, ...]
    pool15: tuple[str, ...]
    repair_result: OptionZRepairResult

    def to_wide_v6_d_inputs(
        self,
        *,
        spectra: Sequence[Spectrum] = (),
        peak_evidence: PeakEvidence | None = None,
        rtr_d2z_score: np.ndarray | None = None,
        judge_spec_scores: np.ndarray | None = None,
        judge_formula_scores: np.ndarray | None = None,
        judge_n_tokens: np.ndarray | None = None,
        writer_seq_score: np.ndarray | None = None,
        cbw_seeds: Sequence[CbwSeed] = (),
        r_star_dec_net: float | None = None,
        d_star_smiles: str | None = None,
    ) -> WideV6DInputs:
        """Convert this `R_cross_only` merge result directly into aligned `WideV6DInputs` for `wide-v6_D`."""
        return WideV6DInputs(
            spectra=spectra,
            peak_evidence=peak_evidence,
            fg_pred_prec=np.asarray(self.stage2_fg_pred_prec, dtype=np.float64),
            fg_excl_net=np.asarray(self.stage2_fg_excl_net, dtype=np.float64),
            fg_idf_cosine=(
                np.asarray(self.stage2_fg_idf_cosine, dtype=np.float64)
                if len(self.stage2_fg_idf_cosine) == len(self.merged_candidates)
                else None
            ),
            fg_min_scan=(
                np.asarray(self.stage2_fg_min_scan, dtype=np.float64)
                if len(self.stage2_fg_min_scan) == len(self.merged_candidates)
                else None
            ),
            rtr_d2z_score=rtr_d2z_score,
            judge_spec_scores=judge_spec_scores,
            judge_formula_scores=judge_formula_scores,
            judge_n_tokens=judge_n_tokens,
            writer_seq_score=writer_seq_score,
            is_crossover=np.asarray(self.is_crossover, dtype=bool),
            stage2_pure_untouched=np.asarray(self.stage2_pure_untouched, dtype=np.float64),
            stage2_cross_score=(
                np.asarray(self.stage2_score, dtype=np.float64)
                if len(self.stage2_score) == len(self.merged_candidates)
                else None
            ),
            cross_frag_balance=(
                np.asarray(self.cross_frag_balance, dtype=np.float64)
                if len(self.cross_frag_balance) == len(self.merged_candidates)
                else None
            ),
            pool15_smiles=self.pool15,
            cbw_seeds=cbw_seeds,
            r_star_dec_net=r_star_dec_net,
            d_star_smiles=d_star_smiles,
        )


class _CapturingCrossRanker:
    """Zero-overhead pass-through capturing `CrossCandidateInput` peak metrics from `stage2_audit_untouched`."""

    def __init__(self, inner: Any):
        self._inner = inner
        self.fg_members: dict[str, tuple[float, float]] = {}
        self.fg_idf_cosine: dict[str, float] = {}
        self.fg_min_scan: dict[str, float] = {}

    def score_candidates(self, candidates: Sequence[Any]) -> np.ndarray:
        for item in candidates:
            ck = item.connectivity_key
            self.fg_members[ck] = (getattr(item, "fg_np", math.nan), getattr(item, "fg_gen", math.nan))
            if math.isfinite(item.fg_idf_cosine):
                self.fg_idf_cosine[ck] = float(item.fg_idf_cosine)
            if math.isfinite(item.fg_min_scan):
                self.fg_min_scan[ck] = float(item.fg_min_scan)
        return self._inner.score_candidates(candidates)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _enrich_pooled_from_audit(cand: PooledCandidate, aud: Any) -> PooledCandidate:
    if aud is None:
        return cand
    update: dict[str, Any] = {}
    if cand.fragment_explanation is None and aud.fg_score is not None:
        update["fragment_explanation"] = float(aud.fg_score)
    if cand.tower_score is None and math.isfinite(aud.rte_score):
        update["tower_score"] = float(aud.rte_score)
    if cand.fingerprint_separation_score is None and aud.fp_sep_score is not None:
        update["fingerprint_separation_score"] = float(aud.fp_sep_score)
    if cand.decoder_score is None and aud.dec_spectra is not None:
        update["decoder_score"] = float(aud.dec_spectra)
    if cand.decoder_formula_score is None and aud.dec_formula is not None:
        update["decoder_formula_score"] = float(aud.dec_formula)
    return cand.model_copy(update=update) if update else cand


def run_r_cross_only_on_arm_d(
    spectra: Sequence[Spectrum],
    arm_d_candidates: Sequence[Any],
    arm_r_candidates: Sequence[Any],
    repairer: OptionZPostBeamRepairer,
    *,
    connectivity_key_of: Callable[[Any], str] | Mapping[str, str] | None = None,
    exclude_keys: Collection[str] = (),
    falsification_ref_smiles: str | None = None,
    config: OptionZRepairConfig | None = None,
    precomputed_base_by_smiles: Mapping[str, Stage2BaseScores] | None = None,
    precomputed_base_ens: tuple[Sequence[str], EnsemblePeakResult] | None = None,
    beam_provenance: Mapping[str, BeamCandidateProvenance] | None = None,
    stage1_candidate_filter: Callable[[Sequence[Any]], Sequence[Any]] | None = None,
    extra_stage1_provider: Callable[[Collection[str]], Sequence[Any]] | None = None,
) -> RCrossOnlyMergeResult:
    """Run Phase-3 `R_cross_only` (`beam10 x pool15`) via `OptionZPostBeamRepairer` and merge surviving
    `crossover` candidates cleanly into Arm D (deduped by connectivity key against Arm R and base Arm D).

    `pool15` is `[c.smiles for c in arm_r_candidates[:15]]` WITHOUT excluding `database` empty-group rows.
    """
    cfg = config or R_cross_only_config()
    key_fn = _resolve_key_fn(connectivity_key_of)

    clean_arm_r = [c for c in arm_r_candidates if not _is_pure_written_cand(c)]
    arm_r_cks: set[str] = set()
    for c in clean_arm_r:
        ck = key_fn(c)
        if ck:
            arm_r_cks.add(ck)

    base_dedup: list[tuple[str, Any]] = []
    seen_base: set[str] = set()
    for cand in arm_d_candidates:
        ck = key_fn(cand)
        if not ck or ck in arm_r_cks or ck in seen_base:
            continue
        seen_base.add(ck)
        base_dedup.append((ck, cand))

    beam10 = tuple(cand.smiles for _, cand in base_dedup[: cfg.crossover_beam_k])
    pool15 = tuple(c.smiles for c in clean_arm_r[: cfg.crossover_pool_k])

    if not base_dedup:
        empty_res = OptionZRepairResult()
        return RCrossOnlyMergeResult(
            merged_candidates=(),
            crossover_candidates=(),
            is_crossover=(),
            stage2_pure_untouched=(),
            stage2_fg_pred_prec=(),
            stage2_fg_excl_net=(),
            beam10=beam10,
            pool15=pool15,
            repair_result=empty_res,
        )

    active_repairer = (
        repairer
        if repairer.config == cfg
        else OptionZPostBeamRepairer(
            rte_scorer=repairer.rte_scorer,
            fg_predictor=repairer.fg_predictor,
            ws_judge=repairer.ws_judge,
            fp_sep_scorer=repairer.fp_sep_scorer,
            fg_config=repairer.fg_config,
            config=cfg,
            keyer=repairer.keyer,
            fingerprinter=repairer.fingerprinter,
            cross_ranker=repairer.cross_ranker,
        )
    )

    all_exclude = set(exclude_keys) | arm_r_cks
    base_pairs = [(ck, cand.smiles) for ck, cand in base_dedup]
    orig_ranker = getattr(active_repairer, "cross_ranker", None)
    capturer = _CapturingCrossRanker(orig_ranker) if orig_ranker is not None else None
    if capturer is not None:
        active_repairer.cross_ranker = capturer  # type: ignore[assignment]
    try:
        repair_result = active_repairer.repair_molecule(
            spectra,
            base_candidates=base_pairs,
            arm_d_smiles=beam10,
            pool_smiles=pool15,
            exclude_keys=all_exclude,
            falsification_ref_smiles=falsification_ref_smiles,
            beam_provenance=beam_provenance,
            precomputed_base_by_smiles=precomputed_base_by_smiles,
            precomputed_base_ens=precomputed_base_ens,
            stage1_candidate_filter=stage1_candidate_filter,
            extra_stage1_provider=extra_stage1_provider,
        )
    finally:
        if capturer is not None:
            active_repairer.cross_ranker = orig_ranker

    audited_by_ck = {item.connectivity_key: item for item in repair_result.audited}
    stage1_frag_bal = {
        item.candidate.connectivity_key: item.candidate.cross_frag_balance for item in repair_result.stage1_top
    }
    uses_arm_cand = isinstance(base_dedup[0][1], ArmCandidate)

    merged: list[Any] = []
    crossover_only: list[Any] = []
    is_cross_flags: list[bool] = []
    stage2_untouched: list[float] = []
    stage2_prec: list[float] = []
    stage2_excl: list[float] = []
    stage2_members: list[tuple[float, float]] = []
    stage2_idf: list[float] = []
    stage2_min_scan: list[float] = []
    stage2_scores: list[float] = []
    cross_frag_balances: list[float] = []
    seen_merged: set[str] = set(all_exclude)

    for ck, cand in base_dedup:
        seen_merged.add(ck)
        aud = audited_by_ck.get(ck)
        merged_cand = _enrich_pooled_from_audit(cand, aud) if isinstance(cand, PooledCandidate) else cand
        merged.append(merged_cand)
        is_cross_flags.append(False)
        stage2_untouched.append(float(aud.pure_untouched_score) if aud is not None else math.nan)
        stage2_prec.append(float(aud.fg_pred_prec) if (aud is not None and aud.fg_pred_prec is not None) else math.nan)
        stage2_excl.append(float(aud.fg_excl_net) if (aud is not None and aud.fg_excl_net is not None) else math.nan)
        if capturer is not None:
            stage2_members.append(capturer.fg_members.get(ck, (math.nan, math.nan)))
        stage2_idf.append(capturer.fg_idf_cosine.get(ck, math.nan) if capturer is not None else math.nan)
        stage2_min_scan.append(capturer.fg_min_scan.get(ck, math.nan) if capturer is not None else math.nan)
        stage2_scores.append(float(aud.stage2_score) if aud is not None else math.nan)
        cross_frag_balances.append(math.nan)

    for aud in repair_result.audited:
        if aud.source == "base":
            continue
        ck = aud.connectivity_key
        if not ck or ck in seen_merged:
            continue
        seen_merged.add(ck)
        if uses_arm_cand:
            new_cand: Any = ArmCandidate(
                key=ck,
                smiles=aud.smiles,
                arm="D",
                score=float(aud.stage2_score),
                fg2=float(aud.fg_score) if aud.fg_score is not None else math.nan,
                rte=float(aud.rte_score),
                dec_net=float(aud.dec_net) if aud.dec_net is not None else math.nan,
                fp4_score=float(aud.dec_net) if aud.dec_net is not None else None,
                source=aud.source,
            )
        else:
            new_cand = PooledCandidate(
                structure_key=ck,
                smiles=aud.smiles,
                mass_error_ppm=0.0,
                tower_score=float(aud.rte_score),
                fingerprint_separation_score=float(aud.fp_sep_score) if aud.fp_sep_score is not None else None,
                fragment_explanation=float(aud.fg_score) if aud.fg_score is not None else None,
                decoder_score=float(aud.dec_spectra) if aud.dec_spectra is not None else None,
                decoder_formula_score=float(aud.dec_formula) if aud.dec_formula is not None else None,
                groups=frozenset({PoolGroupName.WRITTEN}),
            )
        merged.append(new_cand)
        crossover_only.append(new_cand)
        is_cross_flags.append(True)
        stage2_untouched.append(float(aud.pure_untouched_score))
        stage2_prec.append(float(aud.fg_pred_prec) if aud.fg_pred_prec is not None else math.nan)
        stage2_excl.append(float(aud.fg_excl_net) if aud.fg_excl_net is not None else math.nan)
        if capturer is not None:
            stage2_members.append(capturer.fg_members.get(ck, (math.nan, math.nan)))
        stage2_idf.append(capturer.fg_idf_cosine.get(ck, math.nan) if capturer is not None else math.nan)
        stage2_min_scan.append(capturer.fg_min_scan.get(ck, math.nan) if capturer is not None else math.nan)
        stage2_scores.append(float(aud.stage2_score))
        f_bal = stage1_frag_bal.get(ck)
        cross_frag_balances.append(float(f_bal) if f_bal is not None else math.nan)

    return RCrossOnlyMergeResult(
        merged_candidates=tuple(merged),
        crossover_candidates=tuple(crossover_only),
        is_crossover=tuple(is_cross_flags),
        stage2_pure_untouched=tuple(stage2_untouched),
        stage2_fg_pred_prec=tuple(stage2_prec),
        stage2_fg_excl_net=tuple(stage2_excl),
        stage2_fg_members=tuple(stage2_members),
        stage2_fg_idf_cosine=tuple(stage2_idf) if (capturer is not None and capturer.fg_idf_cosine) else (),
        stage2_fg_min_scan=tuple(stage2_min_scan) if (capturer is not None and capturer.fg_min_scan) else (),
        stage2_score=tuple(stage2_scores),
        cross_frag_balance=tuple(cross_frag_balances),
        beam10=beam10,
        pool15=pool15,
        repair_result=repair_result,
    )


# ---------------------------------------------------------------------------
# 3. wide-v6_R (Arm R Specialist)
# ---------------------------------------------------------------------------

_V6_R_EXCLUDED_COLS: frozenset[str] = frozenset(
    (*WIDE_V5_WRITER_COLS, *WIDE_V5_FORMULA_RANKER_COLS, "written", "pubchem", "edits")
)


def _build_wide_v6_r_cols() -> tuple[str, ...]:
    cols: list[str] = []
    for col in WIDE_V5_DOCFREE_COLS:
        if col == "edits":
            cols.extend(ARM_R_GROUP_FLAG_COLS)
        elif col in _V6_R_EXCLUDED_COLS:
            continue
        else:
            cols.append(col)
    return tuple(cols)


WIDE_V6_R_COLS: tuple[str, ...] = _build_wide_v6_r_cols()
WIDE_V6_R_COL_SET = frozenset(WIDE_V6_R_COLS)
_V6_R_COL_INDEX = {name: i for i, name in enumerate(WIDE_V6_R_COLS)}
_V5_DOCFREE_NAME_TO_IDX = {name: i for i, name in enumerate(WIDE_V5_DOCFREE_COLS)}
_V6_R_PASSTHROUGH_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (_V6_R_COL_INDEX[col], _V5_DOCFREE_NAME_TO_IDX[col]) for col in WIDE_V6_R_COLS if col not in ARM_R_GROUP_FLAG_COLS
)

# Module-level schema invariant assertions.
assert len(WIDE_V6_R_COLS) == len(WIDE_V6_R_COL_SET), "duplicate columns in WIDE_V6_R_COLS"
assert not any("writer" in c or "written" in c or "fr_" in c for c in WIDE_V6_R_COLS)

_POOLED_WRITER_RESET: dict[str, Any] = {
    "writer_beam_rank": None,
    "writer_keep_score": None,
    "writer_member_share": None,
    "writer_seq_score": None,
    "writer_seq_rank": None,
    "writer_zipf_weight": None,
    "in_wr1": None,
    "in_fp4": None,
    "arm_d_rank": None,
    "cbw_max_tan": None,
    "is_cbw_echo": None,
    "rho_novel_cat": None,
    "n_raw_beam": None,
    "top1_in_cat": None,
    "pc_rte_fg_tan": None,
}

_V5_INPUT_WRITER_FR_RESET: dict[str, Any] = {
    "writer_beam_rank": None,
    "writer_keep_score": None,
    "formula_ranker_prob": None,
    "formula_ranker_rank": None,
    "formula_ranker_is_mass_error_free": False,
}


def wide_v6_r_feature_matrix(
    arm_r_candidates: Sequence[PooledCandidate],
    v5_inputs: WideV5ShortlistInputs,
) -> tuple[np.ndarray, float, float]:
    """Compute `[K, len(WIDE_V6_R_COLS)]` pure Arm-R feature matrix + `(leader_top3_covered, leader_few_pairs)`.

    Enforces ZERO writer/written and ZERO `fr_*` inputs regardless of what `PooledCandidate` or `v5_inputs` carry,
    guarantees exact `0.0` change under writer perturbations / `-everything` memorization, and explicitly separates
    `is_database`, `is_pubchem`, `is_edits`, `is_regioisomer`, and `is_pubchem_edit`.
    """
    k = len(arm_r_candidates)
    if k == 0:
        return np.empty((0, len(WIDE_V6_R_COLS)), dtype=np.float64), 0.0, 0.0

    clean_cands: list[PooledCandidate] = []
    explicit_flags = np.zeros((k, len(ARM_R_GROUP_FLAG_COLS)), dtype=np.float64)
    for i, cand in enumerate(arm_r_candidates):
        if cand.groups == frozenset({PoolGroupName.WRITTEN}):
            raise ValueError(
                f"arm_r_candidates[{i}] ({cand.structure_key!r}) is a pure WRITTEN-only decoy; "
                "call filter_arm_r_candidates first"
            )
        clean_groups = cand.groups - {PoolGroupName.WRITTEN}
        clean_cands.append(cand.model_copy(update={**_POOLED_WRITER_RESET, "groups": clean_groups}))
        is_db = (len(clean_groups) == 0) or (PoolGroupName.DATABASE in clean_groups)
        explicit_flags[i, 0] = 1.0 if is_db else 0.0
        explicit_flags[i, 1] = 1.0 if PoolGroupName.PUBCHEM in clean_groups else 0.0
        explicit_flags[i, 2] = 1.0 if PoolGroupName.EDITS in clean_groups else 0.0
        explicit_flags[i, 3] = 1.0 if PoolGroupName.REGIOISOMERS in clean_groups else 0.0
        explicit_flags[i, 4] = 1.0 if PoolGroupName.PUBCHEM_EDITS in clean_groups else 0.0

    clean_inputs = v5_inputs.model_copy(update=_V5_INPUT_WRITER_FR_RESET)
    v5_mat, leader_top3, leader_few = wide_v5_feature_matrix(clean_cands, clean_inputs)

    out = np.full((k, len(WIDE_V6_R_COLS)), np.nan, dtype=np.float64)
    for dst_idx, src_idx in _V6_R_PASSTHROUGH_PAIRS:
        out[:, dst_idx] = v5_mat[:, src_idx]
    for offset, flag_col in enumerate(ARM_R_GROUP_FLAG_COLS):
        out[:, _V6_R_COL_INDEX[flag_col]] = explicit_flags[:, offset]
    return out, leader_top3, leader_few


# ---------------------------------------------------------------------------
# 4. wide-v6_D (True Doc-Free Arm D Specialist)
# ---------------------------------------------------------------------------

WIDE_V6_D_COLS: tuple[str, ...] = (
    # Fragment / FG2 + 3-FG physics
    "fragment_explanation",
    "fg_pred_prec",
    "fg_excl_net",
    "fg_z",
    "fg_gap",
    "fg_delta_max_r",
    "fg_delta_r_star",
    # Tower / RTE / rtr-d2z
    "tower_score",
    "rtr_d2z",
    "rtr_minus_rte_z",
    "rte_z",
    "rte_gap",
    "rte_delta_max_r",
    # Fingerprint separation
    "fingerprint_separation_score",
    "fp_sep_z",
    "fp_sep_gap",
    # Echo-free ws-fp4 decoder judge (incorporating `dec_spectra` vs `dec_net` de-noising)
    "dec_net",
    "decoder_score",
    "decoder_formula_score",
    "dec_spec_z",
    "dec_spec_gap",
    "dec_formula_z",
    "dec_spec_minus_net_z",
    "dec_net_per_heavy",
    "dec_net_per_tok",
    "j_spec_min_z",
    "j_spec_std_z",
    "j_spec_range_norm",
    "dec_net_z",
    "dec_net_gap",
    "dec_net_delta_r_star",
    # Orthogonal multi-modal agreement
    "quad_agree_z",
    "quad_rte_sep_fg_dec_z",
    "penta_with_rtr_z",
    # Sequence-only unfiltered beam & Stage-2 R_cross_only signals
    "seq_z",
    "seq_gap_norm",
    "writer_seq_inv_rank",
    "writer_zipf_weight",
    "writer_member_share",
    "in_wr1",
    "in_fp4",
    "both_writers",
    "cbw_max_tan",
    "is_cbw_echo",
    "is_crossover",
    "d_fg_vs_base_max",
    "d_decs_vs_base_max",
    "stage2_pure_untouched_z",
    "stage2_cross_score_z",
    # Query-agnostic structural / context features
    "tan_to_r_star",
    "tan_to_d_star",
    "rdkit_heavy_atoms",
    "rdkit_ring_count",
    "rdkit_aromatic_rings",
)
WIDE_V6_D_COL_SET = frozenset(WIDE_V6_D_COLS)
_V6_D_COL_INDEX = {name: i for i, name in enumerate(WIDE_V6_D_COLS)}

# Module-level schema invariant assertions for Arm D hard bans.
assert len(WIDE_V6_D_COLS) == len(WIDE_V6_D_COL_SET), "duplicate columns in WIDE_V6_D_COLS"
for _col in WIDE_V6_D_COLS:
    assert "documentation" not in _col
    assert "natural" not in _col and "likeness" not in _col
    assert "mass_error" not in _col and "ppm" not in _col
    assert "writer_keep" not in _col and "writer_beam" not in _col
    assert "fr_" not in _col


class WideV6DInputs(FrozenModel):
    """Optional shortlist-aligned auxiliary signals for `wide_v6_d_feature_matrix`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spectra: Sequence[Spectrum] = ()
    peak_evidence: PeakEvidence | None = None
    fg_pred_prec: np.ndarray | None = None
    fg_excl_net: np.ndarray | None = None
    fg_idf_cosine: np.ndarray | None = None
    fg_min_scan: np.ndarray | None = None
    rtr_d2z_score: np.ndarray | None = None
    judge_spec_scores: np.ndarray | None = None
    judge_formula_scores: np.ndarray | None = None
    judge_n_tokens: np.ndarray | None = None
    writer_seq_score: np.ndarray | None = None
    is_crossover: np.ndarray | Sequence[bool] | None = None
    stage2_pure_untouched: np.ndarray | None = None
    stage2_cross_score: np.ndarray | None = None
    cross_frag_balance: np.ndarray | None = None
    pool15_smiles: Sequence[str] = ()
    fg_np: np.ndarray | None = None
    fg_gen: np.ndarray | None = None
    cbw_seeds: Sequence[CbwSeed] = ()
    r_star_dec_net: float | None = None
    d_star_smiles: str | None = None


@lru_cache(maxsize=250_000)
def _cached_rdkit_struct_stats(smiles: str) -> tuple[float, float, float]:
    """Fork-safe pure-float RDKit descriptor cache `(heavy_atoms, ring_count, aromatic_rings)`."""
    if not smiles:
        return math.nan, math.nan, math.nan
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return math.nan, math.nan, math.nan
        return (
            float(mol.GetNumHeavyAtoms()),
            float(rdMolDescriptors.CalcNumRings(mol)),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        )


def _cand_fg2(cand: Any) -> float:
    if isinstance(cand, ArmCandidate):
        return float(cand.fg2)
    v = getattr(cand, "fragment_explanation", None)
    return float(v) if v is not None else math.nan


def _cand_rte(cand: Any) -> float:
    if isinstance(cand, ArmCandidate):
        return float(cand.rte)
    v = getattr(cand, "tower_score", None)
    if v is not None:
        return float(v)
    rt = getattr(cand, "round_trip_score", None)
    return float(rt) * 0.05 if rt is not None else math.nan


def _cand_dec_net(cand: Any) -> float:
    if isinstance(cand, ArmCandidate):
        return float(cand.dec_net)
    gs = getattr(cand, "decoder_score", None)
    gf = getattr(cand, "decoder_formula_score", None)
    if gs is not None and gf is not None and math.isfinite(gs) and math.isfinite(gf):
        return float(gs - gf)
    return math.nan


def _cand_lib(cand: Any) -> float:
    v = getattr(cand, "library_score", None)
    return float(v) if v is not None else math.nan


def _check_v6_d_len(
    arr: np.ndarray | Sequence[bool] | None,
    k: int,
    name: str,
    *,
    dtype: Any = np.float64,
) -> np.ndarray | None:
    if arr is None:
        return None
    out = np.asarray(arr, dtype=dtype)
    if len(out) != k:
        raise ValueError(f"WideV6DInputs.{name} length {len(out)} does not match {k} Arm-D candidates")
    return out


def _z_and_gap(arr: np.ndarray, f_arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Within-Arm-D z-score (via `_affine_stats_v5`) and raw gap `val - max(val)`."""
    z = _affine_stats_v5(arr, f_arrays, with_margin=False)[0]
    gap = np.full(len(arr), np.nan, dtype=np.float64)
    fin = np.isfinite(arr)
    if fin.any():
        gap[fin] = arr[fin] - float(np.max(arr[fin]))
    return z, gap


def _d_delta_base_max(arr: np.ndarray, base_mask: np.ndarray) -> np.ndarray:
    """Difference `arr - max(arr[base_mask])` for finite entries (`np.nan` if non-finite or no base finite)."""
    out = np.full(len(arr), np.nan, dtype=np.float64)
    all_fin = np.isfinite(arr)
    base_fin = base_mask & all_fin
    if not all_fin.any() or not base_fin.any():
        return out
    base_max = float(np.max(arr[base_fin]))
    out[all_fin] = arr[all_fin] - base_max
    return out


def wide_v6_d_feature_matrix(
    arm_d_candidates: Sequence[PooledCandidate],
    arm_r_candidates: Sequence[PooledCandidate] = (),
    inputs: WideV6DInputs | None = None,
) -> np.ndarray:
    """Compute `[K, len(WIDE_V6_D_COLS)]` true doc-free, NaturalLikeness-free, mass-error-free feature matrix
    for Arm-D candidates (`Top-30 + R_cross_only`) relative to Arm R (`r_star`, `max_R`) and within Arm D."""
    k = len(arm_d_candidates)
    mat = np.full((k, len(WIDE_V6_D_COLS)), np.nan, dtype=np.float64)
    if k == 0:
        return mat

    inp = inputs or WideV6DInputs()
    smiles_list = [c.smiles for c in arm_d_candidates]
    f_arrays = _formula_group_arrays(smiles_list)

    # Reference values from Arm R (r_star = arm_r_candidates[0], max_R over Arm R).
    r_star = arm_r_candidates[0] if arm_r_candidates else None
    r_fg_vals = [v for v in (_cand_fg2(c) for c in arm_r_candidates) if math.isfinite(v)]
    r_rte_vals = [v for v in (_cand_rte(c) for c in arm_r_candidates) if math.isfinite(v)]
    max_r_fg = max(r_fg_vals) if r_fg_vals else math.nan
    max_r_rte = max(r_rte_vals) if r_rte_vals else math.nan
    r_star_fg = _cand_fg2(r_star) if r_star is not None else math.nan
    if inp.r_star_dec_net is not None and math.isfinite(inp.r_star_dec_net):
        r_star_dec_net = float(inp.r_star_dec_net)
    elif r_star is not None:
        r_star_dec_net = _cand_dec_net(r_star)
    else:
        r_star_dec_net = math.nan

    # 1. FG2 & 3-FG physics.
    fg = np.asarray([_cand_fg2(c) for c in arm_d_candidates], dtype=np.float64)
    fg_prec_in = _check_v6_d_len(inp.fg_pred_prec, k, "fg_pred_prec")
    fg_excl_in = _check_v6_d_len(inp.fg_excl_net, k, "fg_excl_net")
    if fg_prec_in is None or fg_excl_in is None:
        lnd = _peak_evidence_features_canonical(inp.peak_evidence, arm_d_candidates, f_arrays)
        fg_prec = fg_prec_in if fg_prec_in is not None else lnd["fg_pred_prec"]
        fg_excl = fg_excl_in if fg_excl_in is not None else (lnd["fg_excl_gain"] - lnd["fg_excl_loss"])
    else:
        fg_prec = fg_prec_in
        fg_excl = fg_excl_in
    fg_z, fg_gap = _z_and_gap(fg, f_arrays)
    fg_delta_max_r = fg - max_r_fg if math.isfinite(max_r_fg) else np.full(k, np.nan, dtype=np.float64)
    fg_delta_r_star = fg - r_star_fg if math.isfinite(r_star_fg) else np.full(k, np.nan, dtype=np.float64)

    # 2. Tower / RTE / rtr-d2z.
    rte = np.asarray([_cand_rte(c) for c in arm_d_candidates], dtype=np.float64)
    rtr_in = _check_v6_d_len(inp.rtr_d2z_score, k, "rtr_d2z_score")
    rtr = rtr_in if rtr_in is not None else np.full(k, np.nan, dtype=np.float64)
    rte_z, rte_gap = _z_and_gap(rte, f_arrays)
    rtr_z = _affine_stats_v5(rtr, f_arrays, with_margin=False)[0]
    rtr_minus_rte_z = rtr_z - rte_z
    rte_delta_max_r = rte - max_r_rte if math.isfinite(max_r_rte) else np.full(k, np.nan, dtype=np.float64)

    # 3. Fingerprint separation.
    fp_sep = np.asarray(
        [
            np.nan if c.fingerprint_separation_score is None else float(c.fingerprint_separation_score)
            for c in arm_d_candidates
        ],
        dtype=np.float64,
    )
    fp_sep_z, fp_sep_gap = _z_and_gap(fp_sep, f_arrays)

    # 4. Echo-free ws-fp4 multi-scan decoder judge.
    if inp.judge_spec_scores is not None:
        spec_mat = np.asarray(inp.judge_spec_scores, dtype=np.float64)
        if spec_mat.ndim == 1:
            spec_mat = spec_mat[None, :]
        if spec_mat.shape[1] != k:
            raise ValueError(f"judge_spec_scores width {spec_mat.shape[1]} != {k}")
        sc = np.full(k, np.nan, dtype=np.float64)
        mn = np.full(k, np.nan, dtype=np.float64)
        mx = np.full(k, np.nan, dtype=np.float64)
        sd = np.full(k, np.nan, dtype=np.float64)
        for i in range(k):
            col = spec_mat[:, i]
            vals = col[np.isfinite(col)]
            if len(vals):
                sc[i] = float(vals.mean())
                mn[i] = float(vals.min())
                mx[i] = float(vals.max())
                sd[i] = float(vals.std()) if len(vals) > 1 else 0.0
    else:
        sc = np.asarray(
            [np.nan if c.decoder_score is None else float(c.decoder_score) for c in arm_d_candidates],
            dtype=np.float64,
        )
        mn = sc.copy()
        mx = sc.copy()
        sd = np.where(np.isfinite(sc), 0.0, np.nan)

    if inp.judge_formula_scores is not None:
        fs = _check_v6_d_len(inp.judge_formula_scores, k, "judge_formula_scores")
        assert fs is not None
    else:
        fs = np.asarray(
            [np.nan if c.decoder_formula_score is None else float(c.decoder_formula_score) for c in arm_d_candidates],
            dtype=np.float64,
        )

    rdkit_stats = [_cached_rdkit_struct_stats(smi) for smi in smiles_list]
    heavy_atoms = np.asarray([s[0] for s in rdkit_stats], dtype=np.float64)
    ring_count = np.asarray([s[1] for s in rdkit_stats], dtype=np.float64)
    arom_rings = np.asarray([s[2] for s in rdkit_stats], dtype=np.float64)

    if inp.judge_n_tokens is not None:
        nt = _check_v6_d_len(inp.judge_n_tokens, k, "judge_n_tokens")
        assert nt is not None
    else:
        nt = np.asarray([float(len(smi)) if smi else np.nan for smi in smiles_list], dtype=np.float64)

    dec_net = sc - fs
    valid_heavy = np.isfinite(dec_net) & np.isfinite(heavy_atoms) & (heavy_atoms > 0)
    dec_net_per_heavy = np.where(valid_heavy, dec_net / heavy_atoms, np.nan)
    dec_net_per_tok = np.where(np.isfinite(dec_net) & np.isfinite(nt) & (nt > 0), dec_net / nt, np.nan)
    j_spec_min_z = _affine_stats_v5(mn, f_arrays, with_margin=False)[0] if np.isfinite(mn).any() else np.full(k, np.nan)
    j_spec_std_z = _affine_stats_v5(sd, f_arrays, with_margin=False)[0]
    sc_sd = _safe_affine_std(sc)
    srange = mx - mn
    j_spec_range_norm = srange / sc_sd if sc_sd > 0.0 else np.where(np.isfinite(srange), 0.0, np.nan)
    dec_net_z, dec_net_gap = _z_and_gap(dec_net, f_arrays)
    dec_spec_z, dec_spec_gap = _z_and_gap(sc, f_arrays)
    dec_formula_z = _affine_stats_v5(fs, f_arrays, with_margin=False)[0]
    dec_spec_minus_net_z = dec_spec_z - dec_net_z
    dec_net_delta_r_star = (
        dec_net - r_star_dec_net if math.isfinite(r_star_dec_net) else np.full(k, np.nan, dtype=np.float64)
    )

    # 5. Orthogonal multi-modal agreement.
    quad_agree_z = _mean_finite_arrays(dec_net_z, fg_z, rte_z, fp_sep_z)
    quad_rte_sep_fg_dec_z = (
        np.nan_to_num(rte_z, nan=0.0)
        + np.nan_to_num(fp_sep_z, nan=0.0)
        + np.nan_to_num(fg_z, nan=0.0)
        + np.nan_to_num(dec_net_z, nan=0.0)
    )
    penta_with_rtr_z = quad_rte_sep_fg_dec_z + np.nan_to_num(rtr_z, nan=0.0)

    # 6. Sequence-only unfiltered beam & Stage-2 R_cross_only features (ZERO writer_keep_score / writer_beam_rank!).
    seq_in = _check_v6_d_len(inp.writer_seq_score, k, "writer_seq_score")
    seq_arr = (
        seq_in
        if seq_in is not None
        else np.asarray(
            [np.nan if c.writer_seq_score is None else float(c.writer_seq_score) for c in arm_d_candidates],
            dtype=np.float64,
        )
    )
    seq_z, seq_gap_norm, _ = _affine_stats_v5(seq_arr, f_arrays, with_margin=False)

    seq_inv_rank = np.asarray(
        [
            (1.0 / float(c.writer_seq_rank)) if (c.writer_seq_rank is not None and c.writer_seq_rank >= 1) else 0.0
            for c in arm_d_candidates
        ],
        dtype=np.float64,
    )
    zipf_w = np.asarray(
        [
            float(c.writer_zipf_weight)
            if (c.writer_zipf_weight is not None and math.isfinite(c.writer_zipf_weight))
            else 0.0
            for c in arm_d_candidates
        ],
        dtype=np.float64,
    )
    m_share = np.asarray(
        [
            float(c.writer_member_share)
            if (c.writer_member_share is not None and math.isfinite(c.writer_member_share))
            else 0.0
            for c in arm_d_candidates
        ],
        dtype=np.float64,
    )
    in_wr1 = np.asarray([1.0 if c.in_wr1 else 0.0 for c in arm_d_candidates], dtype=np.float64)
    in_fp4 = np.asarray([1.0 if c.in_fp4 else 0.0 for c in arm_d_candidates], dtype=np.float64)
    both_writers = in_wr1 * in_fp4

    cbw_max_tan = np.full(k, np.nan, dtype=np.float64)
    is_cbw_echo = np.zeros(k, dtype=np.float64)
    for i, c in enumerate(arm_d_candidates):
        if c.cbw_max_tan is not None and math.isfinite(c.cbw_max_tan):
            cbw_max_tan[i] = float(c.cbw_max_tan)
        elif inp.cbw_seeds:
            mt = max_cbw_tanimoto(c.smiles, inp.cbw_seeds)
            if mt is not None and math.isfinite(mt):
                cbw_max_tan[i] = float(mt)

        if c.is_cbw_echo is not None:
            is_cbw_echo[i] = 1.0 if c.is_cbw_echo else 0.0
        elif inp.cbw_seeds:
            ac = ArmCandidate(
                key=c.structure_key,
                smiles=c.smiles,
                arm="D",
                dec_net=float(dec_net[i]) if math.isfinite(dec_net[i]) else math.nan,
                fp4_score=float(dec_net[i]) if math.isfinite(dec_net[i]) else None,
                in_wr1=bool(c.in_wr1),
                in_fp4=bool(c.in_fp4),
            )
            is_cbw_echo[i] = 1.0 if is_cbw_echo_knockoff(ac, inp.cbw_seeds) else 0.0

    cross_in = _check_v6_d_len(inp.is_crossover, k, "is_crossover", dtype=np.float64)
    is_crossover = cross_in if cross_in is not None else np.zeros(k, dtype=np.float64)
    base_mask_d = is_crossover < 0.5
    d_fg_vs_base_max = _d_delta_base_max(fg, base_mask_d)
    d_decs_vs_base_max = _d_delta_base_max(sc, base_mask_d)
    st2_in = _check_v6_d_len(inp.stage2_pure_untouched, k, "stage2_pure_untouched")
    stage2_pure_untouched_z = (
        _affine_stats_v5(st2_in, f_arrays, with_margin=False)[0]
        if st2_in is not None
        else np.full(k, np.nan, dtype=np.float64)
    )
    cross_s2_in = _check_v6_d_len(inp.stage2_cross_score, k, "stage2_cross_score")
    stage2_cross_score_z = (
        _affine_stats_v5(cross_s2_in, f_arrays, with_margin=False)[0]
        if cross_s2_in is not None
        else np.full(k, np.nan, dtype=np.float64)
    )

    # 7. Query-agnostic structural features (`tan_to_r_star`, `tan_to_d_star`, RDKit counts).
    if r_star is not None and r_star.smiles:
        tan_to_r_star = np.asarray([morgan2_tanimoto(smi, r_star.smiles) for smi in smiles_list], dtype=np.float64)
    else:
        tan_to_r_star = np.full(k, np.nan, dtype=np.float64)

    if inp.d_star_smiles:
        d_star_smi = inp.d_star_smiles
    else:
        best_i = min(
            range(k),
            key=lambda i: (
                0 if math.isfinite(float(quad_agree_z[i])) else 1,
                -(float(quad_agree_z[i]) if math.isfinite(float(quad_agree_z[i])) else 0.0),
                -float(zipf_w[i]),
                _canonical_tie_key(arm_d_candidates[i]),
            ),
        )
        d_star_smi = arm_d_candidates[best_i].smiles
    tan_to_d_star = np.asarray([morgan2_tanimoto(smi, d_star_smi) for smi in smiles_list], dtype=np.float64)

    cols_map: dict[str, np.ndarray] = {
        "fragment_explanation": fg,
        "fg_pred_prec": fg_prec,
        "fg_excl_net": fg_excl,
        "fg_z": fg_z,
        "fg_gap": fg_gap,
        "fg_delta_max_r": fg_delta_max_r,
        "fg_delta_r_star": fg_delta_r_star,
        "tower_score": rte,
        "rtr_d2z": rtr,
        "rtr_minus_rte_z": rtr_minus_rte_z,
        "rte_z": rte_z,
        "rte_gap": rte_gap,
        "rte_delta_max_r": rte_delta_max_r,
        "fingerprint_separation_score": fp_sep,
        "fp_sep_z": fp_sep_z,
        "fp_sep_gap": fp_sep_gap,
        "dec_net": dec_net,
        "decoder_score": sc,
        "decoder_formula_score": fs,
        "dec_spec_z": dec_spec_z,
        "dec_spec_gap": dec_spec_gap,
        "dec_formula_z": dec_formula_z,
        "dec_spec_minus_net_z": dec_spec_minus_net_z,
        "dec_net_per_heavy": dec_net_per_heavy,
        "dec_net_per_tok": dec_net_per_tok,
        "j_spec_min_z": j_spec_min_z,
        "j_spec_std_z": j_spec_std_z,
        "j_spec_range_norm": j_spec_range_norm,
        "dec_net_z": dec_net_z,
        "dec_net_gap": dec_net_gap,
        "dec_net_delta_r_star": dec_net_delta_r_star,
        "quad_agree_z": quad_agree_z,
        "quad_rte_sep_fg_dec_z": quad_rte_sep_fg_dec_z,
        "penta_with_rtr_z": penta_with_rtr_z,
        "seq_z": seq_z,
        "seq_gap_norm": seq_gap_norm,
        "writer_seq_inv_rank": seq_inv_rank,
        "writer_zipf_weight": zipf_w,
        "writer_member_share": m_share,
        "in_wr1": in_wr1,
        "in_fp4": in_fp4,
        "both_writers": both_writers,
        "cbw_max_tan": cbw_max_tan,
        "is_cbw_echo": is_cbw_echo,
        "is_crossover": is_crossover,
        "d_fg_vs_base_max": d_fg_vs_base_max,
        "d_decs_vs_base_max": d_decs_vs_base_max,
        "stage2_pure_untouched_z": stage2_pure_untouched_z,
        "stage2_cross_score_z": stage2_cross_score_z,
        "tan_to_r_star": tan_to_r_star,
        "tan_to_d_star": tan_to_d_star,
        "rdkit_heavy_atoms": heavy_atoms,
        "rdkit_ring_count": ring_count,
        "rdkit_aromatic_rings": arom_rings,
    }
    for name, vec in cols_map.items():
        mat[:, _V6_D_COL_INDEX[name]] = vec
    return mat


# ---------------------------------------------------------------------------
# LightGBM Member Specs & Python Whole-Query-Bagged Trainers
# ---------------------------------------------------------------------------

WideV6Objective = Literal["lambdarank", "listwise_mrr", "binary"]
WideV6Anchor = Literal["none", "neg_spec_log_place"]
_BANNED_COL_SUBSTRINGS = ("documentation", "natural", "likeness", "mass_error", "ppm", "fr_")


class WideV6MemberSpec(FrozenModel):
    """One Python whole-query-bagged LightGBM member inside `wide-v6_R` or `wide-v6_D`."""

    name: str
    arm: Literal["R", "D"]
    columns: tuple[str, ...]
    anchor: WideV6Anchor = "none"
    model_texts: tuple[str, ...]

    @model_validator(mode="after")
    def _validate_member(self) -> WideV6MemberSpec:
        if not self.model_texts:
            raise ValueError(f"wide-v6 member {self.name!r} requires at least one LightGBM model_text")
        if not self.columns:
            raise ValueError(f"wide-v6 member {self.name!r} requires at least one feature column")
        allowed = WIDE_V6_R_COL_SET if self.arm == "R" else WIDE_V6_D_COL_SET
        unknown = [c for c in self.columns if c not in allowed]
        if unknown:
            raise ValueError(f"wide-v6_{self.arm} member {self.name!r} references disallowed columns: {unknown[:5]}")
        for col in self.columns:
            if any(bad in col for bad in _BANNED_COL_SUBSTRINGS):
                raise ValueError(f"wide-v6 member {self.name!r} column {col!r} violates anti-leak ban")
            if self.arm == "R" and ("writer" in col or "written" in col):
                raise ValueError(f"wide-v6_R member {self.name!r} cannot include writer/written column {col!r}")
            if self.arm == "D" and ("writer_keep" in col or "writer_beam" in col):
                raise ValueError(f"wide-v6_D member {self.name!r} cannot include {col!r}")
        if self.arm == "D" and self.anchor != "none":
            raise ValueError("wide-v6_D members must use anchor='none'")
        return self


def _train_wide_v6_lgb_member(
    X: np.ndarray,
    y: np.ndarray,
    group_sizes: Sequence[int],
    *,
    arm: Literal["R", "D"],
    name: str,
    columns: Sequence[str],
    objective: WideV6Objective = "lambdarank",
    anchor: WideV6Anchor = "none",
    query_weights: np.ndarray | None = None,
    places: np.ndarray | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    num_boost_round: int = 250,
    num_leaves: int = 15,
    min_data_in_leaf: int = 80,
    learning_rate: float = 0.03,
    lambda_l2: float = 30.0,
    feature_fraction: float = 0.8,
    truncation_level: int = 25,
    mrr_alpha: float = 1.0,
    query_subsample: float = 0.8,
    num_threads: int = 1,
) -> WideV6MemberSpec:
    """Train a LightGBM member using Python whole-query bagging (`subsample_query_groups`) — NEVER
    LightGBM's broken `bagging_by_query=True`."""
    cols = tuple(columns)
    if X.ndim != 2 or X.shape[1] != len(cols):
        raise ValueError(f"X shape {X.shape} does not match {len(cols)} columns")
    if not seeds:
        raise ValueError("requires at least one seed")
    if arm == "D" and anchor != "none":
        raise ValueError("wide-v6_D members must use anchor='none'")

    X_act, y_act, act_sizes, act_weights = filter_active_ranking_groups(
        X, y, group_sizes, query_weights=query_weights, places=places
    )
    init_score: np.ndarray | None = None
    if anchor == "neg_spec_log_place":
        if "spec_log_place" not in cols:
            raise ValueError("anchor='neg_spec_log_place' requires 'spec_log_place' in columns")
        lp_idx = cols.index("spec_log_place")
        init_score = -np.nan_to_num(X_act[:, lp_idx], nan=0.0).astype(np.float64)

    model_texts: list[str] = []
    for seed in seeds:
        kept_q, row_idx = subsample_query_groups(act_sizes, fraction=query_subsample, seed=int(seed) + 31)
        X_bag = np.ascontiguousarray(X_act[row_idx], dtype=np.float32)
        y_bag = y_act[row_idx]
        sizes_bag = act_sizes[kept_q]
        weights_bag = act_weights[kept_q]
        init_bag = None if init_score is None else init_score[row_idx]
        row_weights = np.repeat(weights_bag, sizes_bag)

        params: dict[str, Any] = {
            "num_leaves": num_leaves,
            "min_data_in_leaf": min_data_in_leaf,
            "learning_rate": learning_rate,
            "lambda_l2": lambda_l2,
            "feature_fraction": feature_fraction,
            "bagging_fraction": 1.0,
            "bagging_freq": 0,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
            "num_threads": num_threads,
            "seed": int(seed),
            "feature_fraction_seed": int(seed) + 17,
        }
        if objective == "lambdarank":
            dataset = lgb.Dataset(
                X_bag,
                label=(y_bag > 0.0).astype(np.int32),
                group=sizes_bag,
                weight=row_weights,
                init_score=init_bag,
                feature_name=list(cols),
                free_raw_data=False,
            )
            params.update(
                {
                    "objective": "lambdarank",
                    "metric": "ndcg",
                    "eval_at": [1, 5, truncation_level],
                    "lambdarank_truncation_level": truncation_level,
                    "lambdarank_norm": True,
                    "label_gain": [0.0, 1.0],
                }
            )
        elif objective == "listwise_mrr":
            dataset = lgb.Dataset(
                X_bag,
                label=(y_bag > 0.0).astype(np.float32),
                init_score=init_bag,
                feature_name=list(cols),
                free_raw_data=False,
            )
            params["objective"] = mrr_listwise_softmax_fobj(
                sizes_bag, weights_bag, mrr_alpha=mrr_alpha, top_k=truncation_level
            )
        elif objective == "binary":
            dataset = lgb.Dataset(
                X_bag,
                label=(y_bag > 0.0).astype(np.float32),
                weight=row_weights,
                init_score=init_bag,
                feature_name=list(cols),
                free_raw_data=False,
            )
            params["objective"] = "binary"
        else:
            raise ValueError(f"unsupported objective: {objective!r}")

        booster = lgb.train(params, dataset, num_boost_round=num_boost_round)
        model_texts.append(booster.model_to_string())

    return WideV6MemberSpec(
        name=name,
        arm=arm,
        columns=cols,
        anchor=anchor,
        model_texts=tuple(model_texts),
    )


def train_wide_v6_r_member(
    X: np.ndarray,
    y: np.ndarray,
    group_sizes: Sequence[int],
    *,
    name: str = "wide_v6_r",
    columns: Sequence[str] = WIDE_V6_R_COLS,
    objective: WideV6Objective = "lambdarank",
    anchor: WideV6Anchor = "none",
    query_weights: np.ndarray | None = None,
    places: np.ndarray | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    num_boost_round: int = 250,
    num_leaves: int = 15,
    min_data_in_leaf: int = 80,
    learning_rate: float = 0.03,
    lambda_l2: float = 30.0,
    feature_fraction: float = 0.8,
    truncation_level: int = 25,
    mrr_alpha: float = 1.0,
    query_subsample: float = 0.8,
    num_threads: int = 1,
) -> WideV6MemberSpec:
    """Fit a Python whole-query-bagged `wide-v6_R` LightGBM member over `WIDE_V6_R_COLS`."""
    return _train_wide_v6_lgb_member(
        X,
        y,
        group_sizes,
        arm="R",
        name=name,
        columns=columns,
        objective=objective,
        anchor=anchor,
        query_weights=query_weights,
        places=places,
        seeds=seeds,
        num_boost_round=num_boost_round,
        num_leaves=num_leaves,
        min_data_in_leaf=min_data_in_leaf,
        learning_rate=learning_rate,
        lambda_l2=lambda_l2,
        feature_fraction=feature_fraction,
        truncation_level=truncation_level,
        mrr_alpha=mrr_alpha,
        query_subsample=query_subsample,
        num_threads=num_threads,
    )


def train_wide_v6_d_member(
    X: np.ndarray,
    y: np.ndarray,
    group_sizes: Sequence[int],
    *,
    name: str = "wide_v6_d",
    columns: Sequence[str] = WIDE_V6_D_COLS,
    objective: WideV6Objective = "lambdarank",
    query_weights: np.ndarray | None = None,
    places: np.ndarray | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    num_boost_round: int = 250,
    num_leaves: int = 15,
    min_data_in_leaf: int = 80,
    learning_rate: float = 0.03,
    lambda_l2: float = 30.0,
    feature_fraction: float = 0.8,
    truncation_level: int = 25,
    mrr_alpha: float = 1.0,
    query_subsample: float = 0.8,
    num_threads: int = 1,
) -> WideV6MemberSpec:
    """Fit a Python whole-query-bagged `wide-v6_D` LightGBM member over `WIDE_V6_D_COLS`."""
    return _train_wide_v6_lgb_member(
        X,
        y,
        group_sizes,
        arm="D",
        name=name,
        columns=columns,
        objective=objective,
        anchor="none",
        query_weights=query_weights,
        places=places,
        seeds=seeds,
        num_boost_round=num_boost_round,
        num_leaves=num_leaves,
        min_data_in_leaf=min_data_in_leaf,
        learning_rate=learning_rate,
        lambda_l2=lambda_l2,
        feature_fraction=feature_fraction,
        truncation_level=truncation_level,
        mrr_alpha=mrr_alpha,
        query_subsample=query_subsample,
        num_threads=num_threads,
    )


# ---------------------------------------------------------------------------
# 5. 12-Feature Calibrated L2 Cross-Arm Arbitrator + 3 Temps + Hard Safety Envelope
# ---------------------------------------------------------------------------

WIDE_V6_ARBITRATOR_COLS: tuple[str, ...] = (
    "rho_novel_cat",
    "top1_in_cat",
    "log_n_raw_beam",
    "pc_rte_fg_tan",
    "r_evt_top1_z",
    "r_max_fg",
    "r_max_rte",
    "r_max_dec_net",
    "duel_delta_fg",
    "duel_delta_rte",
    "duel_delta_dec_net",
    "d_top_consensus_ok",
)
WIDE_V6_ARBITRATOR_COL_SET = frozenset(WIDE_V6_ARBITRATOR_COLS)

for _acol in WIDE_V6_ARBITRATOR_COLS:
    assert "documentation" not in _acol
    assert "natural" not in _acol and "likeness" not in _acol
    assert "mass_error" not in _acol and "ppm" not in _acol
    assert "writer_keep" not in _acol and "writer_beam" not in _acol
    assert "fr_" not in _acol


def _logit(p: float) -> float:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return math.log(pc / (1.0 - pc))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax_over_tau(scores: np.ndarray, tau: float) -> np.ndarray:
    if len(scores) == 0:
        return np.empty(0, dtype=np.float64)
    scaled = np.asarray(scores, dtype=np.float64) / max(float(tau), 1e-9)
    scaled = np.where(np.isfinite(scaled), scaled, -1e9)
    shift = scaled - float(np.max(scaled))
    ex = np.exp(np.clip(shift, -80.0, 0.0))
    total = float(ex.sum())
    if total <= 0.0 or not math.isfinite(total):
        return np.full(len(scores), 1.0 / len(scores), dtype=np.float64)
    return ex / total


def minimax_prior_offset(
    train_prior: float,
    target_prior: float | None = None,
    *,
    make_up: tuple[float, float, float] = M3_CLASS_MIX,
    train_class_mix: tuple[float, float, float] | None = None,
    max_shift_nats: float = MAX_ARBITRATOR_PRIOR_SHIFT_NATS,
) -> float:
    """Analytical log-odds prior offset centered at `M3 = 20/27/53`, minimax-bounded within `[-0.30, +0.30]` nats."""
    if max_shift_nats < 0.0 or not math.isfinite(max_shift_nats):
        raise ValueError(f"max_shift_nats must be finite and >= 0, got {max_shift_nats!r}")
    if not (0.0 < train_prior < 1.0):
        raise ValueError(f"train_prior must lie in (0, 1), got {train_prior!r}")

    if target_prior is not None:
        eff_target = float(target_prior)
    elif train_class_mix is not None:
        m_nonlib = float(make_up[1] + make_up[2])
        tr_nonlib = float(train_class_mix[1] + train_class_mix[2])
        if m_nonlib <= 0.0 or tr_nonlib <= 0.0 or train_class_mix[2] <= 0.0:
            eff_target = float(train_prior)
        else:
            c3_ratio = (float(make_up[2]) / m_nonlib) / (float(train_class_mix[2]) / tr_nonlib)
            eff_target = float(np.clip(train_prior * c3_ratio, 1e-4, 1.0 - 1e-4))
    else:
        nonlib = float(make_up[1] + make_up[2])
        eff_target = float(make_up[2]) / nonlib if nonlib > 0.0 else 0.5

    raw_offset = _logit(eff_target) - _logit(train_prior)
    return float(np.clip(raw_offset, -max_shift_nats, max_shift_nats))


class ArbitratorLogisticSpec(FrozenModel):
    """Fitted L2-regularized 12-feature logistic arbitrator `pi_D(q)` with minimax prior offset."""

    columns: tuple[str, ...] = WIDE_V6_ARBITRATOR_COLS
    weights: tuple[float, ...]
    bias: float
    prior_offset: float
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    train_prior: float
    target_prior: float
    l2: float = 1.0

    @model_validator(mode="after")
    def _check_dims(self) -> ArbitratorLogisticSpec:
        n = len(self.columns)
        if not (len(self.weights) == len(self.feature_means) == len(self.feature_scales) == n):
            raise ValueError(f"arbitrator logistic lengths must match {n} columns")
        if abs(self.prior_offset) > MAX_ARBITRATOR_PRIOR_SHIFT_NATS + 1e-9:
            raise ValueError(
                f"prior_offset={self.prior_offset} exceeds minimax bound ±{MAX_ARBITRATOR_PRIOR_SHIFT_NATS}"
            )
        return self

    def predict_proba(self, x_q: np.ndarray) -> np.ndarray:
        """Predict calibrated `pi_D(q) in (0, 1)` for `(N, 12)` or `(12,)` query features."""
        arr = np.asarray(x_q, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.shape[1] != len(self.columns):
            raise ValueError(f"expected {len(self.columns)} arbitrator features, got {arr.shape[1]}")
        means = np.asarray(self.feature_means, dtype=np.float64)
        scales = np.asarray(self.feature_scales, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        filled = np.where(np.isfinite(arr), arr, means[None, :])
        z = (filled - means[None, :]) / scales[None, :]
        logits = z @ w + float(self.bias) + float(self.prior_offset)
        probs = np.asarray([_sigmoid(float(v)) for v in logits], dtype=np.float64)
        return probs[0] if single else probs


# Because `fit_arbitrator_logistic` minimizes mean NLL (`w_norm` sums to 1.0), `l2=1.0` over-regularizes
# standardized weights by ~40x (crushing `pi_d` into a narrow band). Use `DEFAULT_ARBITRATOR_L2_CALIBRATED`
# (`0.025`, matching `astra_challengers.fit_pair`'s `0.5 * 0.025 * ||v||^2`) for calibrated fits while
# keeping `l2=1.0` as the backward-compatible default for legacy callers/tests.
DEFAULT_ARBITRATOR_L2_CALIBRATED: float = 0.025


def fit_arbitrator_logistic(
    X_q: np.ndarray,
    y_d: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    l2: float = 1.0,
    target_prior: float | None = None,
    make_up: tuple[float, float, float] = M3_CLASS_MIX,
    train_class_mix: tuple[float, float, float] | None = None,
    world_classes: Sequence[int] | None = None,
    max_shift_nats: float = MAX_ARBITRATOR_PRIOR_SHIFT_NATS,
) -> ArbitratorLogisticSpec:
    """Fit L2-regularized logistic regression over standardized 12-feature `X_q` predicting
    `P(true in D only | non-library & (true in R or D))` with M3-centered minimax prior offset (`<= 0.30` nats).

    Note: The objective uses normalized weights (`sum(w_norm) == 1.0`) plus `0.5 * l2 * ||v||^2`. Pass
    `l2=DEFAULT_ARBITRATOR_L2_CALIBRATED` (`0.025`) to avoid the ~40x over-regularization crush of `l2=1.0`.
    """
    X = np.asarray(X_q, dtype=np.float64)
    y = np.asarray(y_d, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(WIDE_V6_ARBITRATOR_COLS):
        raise ValueError(f"X_q must have shape (N, {len(WIDE_V6_ARBITRATOR_COLS)}), got {X.shape}")
    if len(y) != len(X) or len(X) < 2:
        raise ValueError("fit_arbitrator_logistic requires >= 2 aligned query rows")
    if l2 < 0.0 or not math.isfinite(l2):
        raise ValueError(f"l2 must be finite and >= 0, got {l2!r}")

    y_bin = (y > 0.0).astype(np.float64)
    if y_bin.sum() <= 0.0 or y_bin.sum() >= len(y_bin):
        raise ValueError("fit_arbitrator_logistic requires both positive (Arm D only) and negative (Arm R) examples")

    if sample_weight is None:
        w = np.ones(len(X), dtype=np.float64)
    else:
        w = np.asarray(sample_weight, dtype=np.float64)
        if len(w) != len(X) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
            raise ValueError("sample_weight must be non-negative with positive sum matching X_q")
    w_norm = w / float(w.sum())

    # Weighted standardization over finite entries; impute missing entries to column mean (z=0).
    means = np.zeros(X.shape[1], dtype=np.float64)
    scales = np.ones(X.shape[1], dtype=np.float64)
    Z = np.zeros_like(X, dtype=np.float64)
    for j in range(X.shape[1]):
        col = X[:, j]
        fin = np.isfinite(col)
        if not fin.any():
            continue
        wf = w_norm[fin]
        ws = float(wf.sum())
        mu = float(np.dot(wf, col[fin]) / ws) if ws > 0.0 else float(np.mean(col[fin]))
        var = float(np.dot(wf, (col[fin] - mu) ** 2) / ws) if ws > 0.0 else float(np.var(col[fin]))
        sd = math.sqrt(max(var, 0.0))
        means[j] = mu
        scales[j] = sd if sd > 1e-9 else 1.0
        filled = np.where(fin, col, mu)
        Z[:, j] = (filled - mu) / scales[j]

    train_prior = float(np.clip(np.dot(w_norm, y_bin), 1e-4, 1.0 - 1e-4))
    eff_target_prior = target_prior
    if eff_target_prior is None and world_classes is not None:
        wc = np.asarray(world_classes, dtype=np.int64)
        if len(wc) != len(X):
            raise ValueError("world_classes length must match X_q")
        c2_mask = wc == 2
        c3_mask = wc == 3
        c2_w = float(w[c2_mask].sum())
        c3_w = float(w[c3_mask].sum())
        r2 = float(np.dot(w[c2_mask], y_bin[c2_mask]) / c2_w) if (c2_mask.any() and c2_w > 0.0) else 0.0
        r3 = float(np.dot(w[c3_mask], y_bin[c3_mask]) / c3_w) if (c3_mask.any() and c3_w > 0.0) else train_prior
        m2, m3 = float(make_up[1]), float(make_up[2])
        if m2 + m3 > 0.0:
            eff_target_prior = float(np.clip((m2 * r2 + m3 * r3) / (m2 + m3), 1e-4, 1.0 - 1e-4))
    if eff_target_prior is None and train_class_mix is None:
        # When training data is already at M3 and no shift is requested, offset starts at 0.0 unless M3 target differs.
        eff_target_prior = None

    offset = minimax_prior_offset(
        train_prior,
        target_prior=eff_target_prior,
        make_up=make_up,
        train_class_mix=train_class_mix,
        max_shift_nats=max_shift_nats,
    )
    resolved_target = (
        eff_target_prior
        if eff_target_prior is not None
        else float(np.clip(_sigmoid(_logit(train_prior) + offset), 1e-4, 1.0 - 1e-4))
    )

    n_feat = Z.shape[1]

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        v = params[:n_feat]
        b = float(params[n_feat])
        eta = Z @ v + b
        # Overflow-proof softplus(eta) - y * eta.
        sp = np.where(eta >= 0.0, eta + np.log1p(np.exp(-eta)), np.log1p(np.exp(eta)))
        nll = float(np.dot(w_norm, sp - y_bin * eta))
        loss = nll + 0.5 * float(l2) * float(np.dot(v, v))
        probs = 1.0 / (1.0 + np.exp(-np.clip(eta, -50.0, 50.0)))
        diff = w_norm * (probs - y_bin)
        grad_v = Z.T @ diff + float(l2) * v
        grad_b = float(np.sum(diff))
        return loss, np.append(grad_v, grad_b)

    init = np.zeros(n_feat + 1, dtype=np.float64)
    init[n_feat] = _logit(train_prior)
    res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B")
    v_opt = res.x[:n_feat]
    b_opt = float(res.x[n_feat])

    return ArbitratorLogisticSpec(
        columns=WIDE_V6_ARBITRATOR_COLS,
        weights=tuple(float(x) for x in v_opt.tolist()),
        bias=b_opt,
        prior_offset=offset,
        feature_means=tuple(float(x) for x in means.tolist()),
        feature_scales=tuple(float(x) for x in scales.tolist()),
        train_prior=train_prior,
        target_prior=resolved_target,
        l2=float(l2),
    )


class ArbitratorTemperatureSample(FrozenModel):
    """One training molecule for joint calibration of `(tau_c1, tau_r, tau_d)` over `Top-40 R` U `Top-30 D`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    s_c1: np.ndarray
    s_r: np.ndarray
    s_d: np.ndarray
    y_r: np.ndarray
    y_d: np.ndarray
    g_v5: float
    pi_d: float
    weight: float = 1.0


class ArbitratorTemperatures(FrozenModel):
    """Calibrated positive softmax temperatures `(tau_c1, tau_r, tau_d)`."""

    tau_c1: float = Field(gt=0.0)
    tau_r: float = Field(gt=0.0)
    tau_d: float = Field(gt=0.0)
    train_nll: float


def union_bayes_probabilities(
    s_c1: np.ndarray,
    s_r: np.ndarray,
    s_d: np.ndarray,
    *,
    g_v5: float,
    pi_d: float,
    tau_c1: float,
    tau_r: float,
    tau_d: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact disjoint-arm Bayes probabilities `(p_arm_r, p_arm_d)` over `Top-40 R` U `Top-30 D`:

        P(c | q) = g_v5 * softmax(s_c1 / tau_c1)
                 + (1 - g_v5) * ((1 - pi_D) * softmax(s_r / tau_r) + pi_D * softmax(s_d / tau_d))

    with Arm-D prob zero on Arm R candidates and Arm-R prob zero on Arm D candidates. Sums to `1.0`.
    """
    n_r = len(s_r)
    n_d = len(s_d)
    if len(s_c1) != n_r:
        raise ValueError(f"s_c1 length {len(s_c1)} != s_r length {n_r}")
    if n_r == 0 and n_d == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    g = float(np.clip(g_v5 if math.isfinite(g_v5) else 0.0, 0.0, 1.0))
    pi = float(np.clip(pi_d if math.isfinite(pi_d) else 0.0, 0.0, 1.0))

    if n_r == 0:
        return np.empty(0, dtype=np.float64), _softmax_over_tau(s_d, tau_d)
    if n_d == 0:
        p_c1 = _softmax_over_tau(s_c1, tau_c1)
        p_r = _softmax_over_tau(s_r, tau_r)
        return g * p_c1 + (1.0 - g) * p_r, np.empty(0, dtype=np.float64)

    p_c1 = _softmax_over_tau(s_c1, tau_c1)
    p_r = _softmax_over_tau(s_r, tau_r)
    p_d = _softmax_over_tau(s_d, tau_d)
    probs_r = g * p_c1 + (1.0 - g) * (1.0 - pi) * p_r
    probs_d = (1.0 - g) * pi * p_d
    return probs_r, probs_d


def fit_joint_temperatures(
    samples: Sequence[ArbitratorTemperatureSample],
    *,
    min_tau: float = 0.05,
    max_tau: float = 50.0,
    reg_l2: float = 1e-4,
    init_taus: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> ArbitratorTemperatures:
    """Fit `tau_c1 > 0`, `tau_r > 0`, `tau_d > 0` minimizing listwise softmax NLL over `Top-40 R` U `Top-30 D`."""
    if min_tau <= 0.0 or max_tau <= min_tau:
        raise ValueError(f"invalid temperature bounds [{min_tau}, {max_tau}]")
    active: list[ArbitratorTemperatureSample] = []
    for sample in samples:
        if sample.weight <= 0.0 or not math.isfinite(sample.weight):
            continue
        pos_sum = float(np.sum(np.asarray(sample.y_r) > 0.0)) + float(np.sum(np.asarray(sample.y_d) > 0.0))
        if pos_sum <= 0.0:
            continue
        if len(sample.s_r) == 0 and len(sample.s_d) == 0:
            continue
        active.append(sample)
    if not active:
        raise ValueError("fit_joint_temperatures requires at least one active sample with a positive candidate")

    total_w = sum(float(s.weight) for s in active)
    log_bounds = [(math.log(min_tau), math.log(max_tau))] * 3
    theta0 = np.log(np.clip(np.asarray(init_taus, dtype=np.float64), min_tau, max_tau))

    def _nll(theta: np.ndarray) -> float:
        t_c1, t_r, t_d = float(math.exp(theta[0])), float(math.exp(theta[1])), float(math.exp(theta[2]))
        total_loss = 0.0
        for s in active:
            p_r, p_d = union_bayes_probabilities(
                s.s_c1,
                s.s_r,
                s.s_d,
                g_v5=s.g_v5,
                pi_d=s.pi_d,
                tau_c1=t_c1,
                tau_r=t_r,
                tau_d=t_d,
            )
            yr = (np.asarray(s.y_r, dtype=np.float64) > 0.0).astype(np.float64)
            yd = (np.asarray(s.y_d, dtype=np.float64) > 0.0).astype(np.float64)
            pos_tot = float(yr.sum() + yd.sum())
            q_nll = 0.0
            if yr.sum() > 0.0:
                q_nll -= float(np.dot(yr / pos_tot, np.log(np.maximum(p_r, 1e-12))))
            if yd.sum() > 0.0:
                q_nll -= float(np.dot(yd / pos_tot, np.log(np.maximum(p_d, 1e-12))))
            total_loss += (float(s.weight) / total_w) * q_nll
        if reg_l2 > 0.0:
            total_loss += 0.5 * float(reg_l2) * float(np.dot(theta, theta))
        return total_loss

    res = minimize(_nll, theta0, method="L-BFGS-B", bounds=log_bounds)
    t_c1, t_r, t_d = (float(math.exp(v)) for v in res.x)
    return ArbitratorTemperatures(
        tau_c1=t_c1,
        tau_r=t_r,
        tau_d=t_d,
        train_nll=float(res.fun),
    )


def extract_arbitrator_query_features(
    arm_r_candidates: Sequence[Any],
    arm_d_candidates: Sequence[Any],
    *,
    s_r: np.ndarray | None = None,
    beam_stats: UnfilteredBeamStats | None = None,
    rho_novel_cat: float | None = None,
    top1_in_cat: bool | None = None,
    n_raw_beam: int | None = None,
    pc_rte_fg_tan: float | None = None,
    cbw_seeds: Sequence[CbwSeed] = (),
    falsification_fg_margin: float = DEFAULT_FALSIFY_DELTA_FG,
    falsification_rte_margin: float = DEFAULT_FALSIFY_DELTA_RTE,
    falsification_dec_margin: float = DEFAULT_FALSIFY_DELTA_DEC_NET,
) -> np.ndarray:
    """Extract the exact 12 query-level features `WIDE_V6_ARBITRATOR_COLS` (zero doc/NL/mass_error/writer_keep/fr_*)."""
    ref_cand = arm_r_candidates[0] if arm_r_candidates else (arm_d_candidates[0] if arm_d_candidates else None)

    if rho_novel_cat is not None:
        rho = float(rho_novel_cat)
    elif beam_stats is not None:
        rho = float(beam_stats.rho_novel_cat)
    elif ref_cand is not None and getattr(ref_cand, "rho_novel_cat", None) is not None:
        rho = float(ref_cand.rho_novel_cat)
    else:
        rho = 0.0

    if top1_in_cat is not None:
        top1_cat = 1.0 if top1_in_cat else 0.0
    elif beam_stats is not None:
        is_confirmed = (
            beam_stats.top1_cat_state == "confirmed"
            if beam_stats.top1_cat_state is not None
            else bool(beam_stats.top1_in_cat)
        )
        top1_cat = 1.0 if is_confirmed else 0.0
    elif ref_cand is not None and getattr(ref_cand, "top1_in_cat", None) is not None:
        top1_cat = 1.0 if ref_cand.top1_in_cat else 0.0
    else:
        top1_cat = 0.0

    if n_raw_beam is not None:
        n_beam = float(n_raw_beam)
    elif beam_stats is not None:
        n_beam = float(len(beam_stats.unfiltered_keys))
    elif ref_cand is not None and getattr(ref_cand, "n_raw_beam", None) is not None:
        n_beam = float(ref_cand.n_raw_beam)
    else:
        n_beam = float(len(arm_d_candidates))
    log_n_beam = math.log1p(max(n_beam, 0.0))

    if pc_rte_fg_tan is not None and math.isfinite(pc_rte_fg_tan):
        pc_tan = float(pc_rte_fg_tan)
    elif ref_cand is not None and getattr(ref_cand, "pc_rte_fg_tan", None) is not None:
        v = float(ref_cand.pc_rte_fg_tan)
        pc_tan = v if math.isfinite(v) else math.nan
    else:
        r_for_tan = [
            ArmCandidate(
                key=_default_connectivity_key(c),
                smiles=c.smiles,
                arm="R",
                fg2=_cand_fg2(c),
                rte=_cand_rte(c),
            )
            for c in arm_r_candidates
        ]
        pc_tan = compute_pc_rte_fg_tan(r_for_tan)

    if s_r is not None and len(s_r) >= 2:
        sr_fin = np.asarray(s_r, dtype=np.float64)
        sr_fin = sr_fin[np.isfinite(sr_fin)]
        if len(sr_fin) >= 2:
            sd = float(sr_fin.std())
            r_evt_top1_z = (float(sr_fin.max()) - float(sr_fin.mean())) / sd if sd > 1e-9 else 0.0
        else:
            r_evt_top1_z = 0.0
    else:
        r_evt_top1_z = 0.0

    r_fg_vals = [v for v in (_cand_fg2(c) for c in arm_r_candidates) if math.isfinite(v)]
    r_rte_vals = [v for v in (_cand_rte(c) for c in arm_r_candidates) if math.isfinite(v)]
    r_dec_vals = [v for v in (_cand_dec_net(c) for c in arm_r_candidates) if math.isfinite(v)]

    r_max_fg = max(r_fg_vals) if r_fg_vals else math.nan
    r_max_rte = max(r_rte_vals) if r_rte_vals else math.nan
    r_max_dec_net = max(r_dec_vals) if r_dec_vals else math.nan

    if arm_d_candidates:
        d_star = arm_d_candidates[0]
        d_fg = _cand_fg2(d_star)
        d_rte = _cand_rte(d_star)
        d_dec = _cand_dec_net(d_star)
        r_star_dec = _cand_dec_net(arm_r_candidates[0]) if arm_r_candidates else math.nan
        if not math.isfinite(r_star_dec):
            r_star_dec = r_max_dec_net

        duel_delta_fg = (d_fg - r_max_fg) if (math.isfinite(d_fg) and math.isfinite(r_max_fg)) else math.nan
        duel_delta_rte = (d_rte - r_max_rte) if (math.isfinite(d_rte) and math.isfinite(r_max_rte)) else math.nan
        duel_delta_dec_net = (d_dec - r_star_dec) if (math.isfinite(d_dec) and math.isfinite(r_star_dec)) else math.nan

        is_echo = bool(getattr(d_star, "is_cbw_echo", False))
        if not is_echo and cbw_seeds:
            ac = ArmCandidate(
                key=_default_connectivity_key(d_star),
                smiles=d_star.smiles,
                arm="D",
                dec_net=d_dec,
                fp4_score=d_dec if math.isfinite(d_dec) else None,
                in_wr1=bool(getattr(d_star, "in_wr1", False)),
                in_fp4=bool(getattr(d_star, "in_fp4", False)),
            )
            is_echo = is_cbw_echo_knockoff(ac, cbw_seeds)

        consensus_ok = (
            (not is_echo)
            and math.isfinite(duel_delta_fg)
            and duel_delta_fg > falsification_fg_margin
            and math.isfinite(duel_delta_rte)
            and duel_delta_rte > falsification_rte_margin
            and math.isfinite(duel_delta_dec_net)
            and duel_delta_dec_net > falsification_dec_margin
        )
        d_top_consensus_ok = 1.0 if consensus_ok else 0.0
    else:
        duel_delta_fg = math.nan
        duel_delta_rte = math.nan
        duel_delta_dec_net = math.nan
        d_top_consensus_ok = 0.0

    return np.asarray(
        [
            rho,
            top1_cat,
            log_n_beam,
            pc_tan,
            r_evt_top1_z,
            r_max_fg,
            r_max_rte,
            r_max_dec_net,
            duel_delta_fg,
            duel_delta_rte,
            duel_delta_dec_net,
            d_top_consensus_ok,
        ],
        dtype=np.float64,
    )


class WideV6ArbitratorSpec(FrozenModel):
    """Self-contained JSON-serializable `wide-v6` Dual-Arm Specialist + Calibrated Arbitrator specification."""

    schema_version: int = WIDE_V6_SCHEMA_VERSION
    arm_r_columns: tuple[str, ...] = WIDE_V6_R_COLS
    arm_d_columns: tuple[str, ...] = WIDE_V6_D_COLS
    arbitrator_columns: tuple[str, ...] = WIDE_V6_ARBITRATOR_COLS
    arm_r_members: tuple[WideV6MemberSpec, ...]
    arm_r_weights_lib: dict[str, float]
    arm_r_weights_nolib: dict[str, float]
    arm_d_members: tuple[WideV6MemberSpec, ...]
    arm_d_weights: dict[str, float]
    arbitrator: ArbitratorLogisticSpec
    cross_ranker: CrossArmDRankerSpec | None = None
    astra_vote: AstraVoteSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    neon_fusion: NeonFusionSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    tau_c1: float = Field(default=1.0, gt=0.0)
    tau_r: float = Field(default=1.0, gt=0.0)
    tau_d: float = Field(default=1.0, gt=0.0)

    # Pure Arm-R `g_v5` spectral-corroboration gate settings (`compute_tier0_g_v5`).
    gate_lo: float = 0.55
    gate_hi: float = 0.80
    gate_few_atten: float = 0.50
    gate_lib_lo: float | None = 0.50
    gate_lib_hi: float = 0.75
    gate_spec_floor: float | None = 0.0
    gate_spec_lo: float = -0.50
    gate_spec_hi: float = 1.00

    # Stage-A Tier 0/1/2 Hard Safety Envelope settings.
    arm_r_cap: int = Field(default=40, ge=1, le=200)
    arm_d_cap: int = Field(default=30, ge=1, le=200)
    top_k: int = Field(default=25, ge=1, le=70)
    protected_catalog_top_k: int = Field(default=25, ge=1, le=70)
    tier0_gv5_threshold: float = DEFAULT_TIER0_GV5_THRESHOLD
    tier0_max_lib_threshold: float = DEFAULT_TIER0_MAX_LIB_THRESHOLD
    tier0_max_d_seats: int = DEFAULT_TIER0_MAX_D_SEATS
    tier1_pin_r: int = DEFAULT_TIER1_PIN_R
    tier2_top_d_slots: int = DEFAULT_TIER2_TOP_D_SLOTS
    tier2_insurance_r: int = DEFAULT_TIER2_INSURANCE_R
    falsification_fg_margin: float = DEFAULT_FALSIFY_DELTA_FG
    falsification_rte_margin: float = DEFAULT_FALSIFY_DELTA_RTE
    falsification_dec_margin: float = DEFAULT_FALSIFY_DELTA_DEC_NET
    cbw_echo_tanimoto: float = DEFAULT_CBW_ECHO_TAN
    defer_threshold: float = DEFAULT_DEFER_THRESHOLD
    defer_max_per_cluster: int = DEFAULT_DEFER_MAX_PER_CLUSTER

    @model_validator(mode="after")
    def _validate_spec(self) -> WideV6ArbitratorSpec:
        if tuple(self.arm_r_columns) != WIDE_V6_R_COLS:
            raise ValueError("wide-v6 arm_r_columns mismatch")
        if tuple(self.arm_d_columns) != WIDE_V6_D_COLS:
            raise ValueError("wide-v6 arm_d_columns mismatch")
        if tuple(self.arbitrator_columns) != WIDE_V6_ARBITRATOR_COLS:
            raise ValueError("wide-v6 arbitrator_columns mismatch")
        if not self.arm_r_members:
            raise ValueError("wide-v6 requires at least one Arm-R member")
        if not self.arm_d_members:
            raise ValueError("wide-v6 requires at least one Arm-D member")
        r_names = {m.name for m in self.arm_r_members}
        d_names = {m.name for m in self.arm_d_members}
        if any(m.arm != "R" for m in self.arm_r_members):
            raise ValueError("arm_r_members must all have arm='R'")
        if any(m.arm != "D" for m in self.arm_d_members):
            raise ValueError("arm_d_members must all have arm='D'")
        if not self.arm_r_weights_lib or (set(self.arm_r_weights_lib) - r_names):
            raise ValueError("arm_r_weights_lib must reference valid arm_r_members")
        if not self.arm_r_weights_nolib or (set(self.arm_r_weights_nolib) - r_names):
            raise ValueError("arm_r_weights_nolib must reference valid arm_r_members")
        if not self.arm_d_weights or (set(self.arm_d_weights) - d_names):
            raise ValueError("arm_d_weights must reference valid arm_d_members")
        return self

    @property
    def requires_analog_max(self) -> bool:
        """Whether any `wide-v6_R` member reads `analog_max_*` features."""
        return any(any("analog_max" in col for col in m.columns) for m in self.arm_r_members)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.model_dump(mode="json")), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> WideV6ArbitratorSpec:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class WideV6ArbitratorResult(FrozenModel):
    """Final Top-K ranking, full union Bayes probabilities, and Tier 0/1/2 envelope trace."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    ranked_candidates: tuple[Any, ...]
    ranked_keys: tuple[str, ...]
    ranked_is_arm_d: tuple[bool, ...]
    ranked_probabilities: tuple[float, ...]
    union: QuotaUnion
    union_probabilities: tuple[float, ...]
    s_c1: np.ndarray
    s_r: np.ndarray
    s_d: np.ndarray
    g_v5: float
    max_lib: float
    pi_d: float
    tier: Literal[0, 1, 2]
    tier_reason: str
    falsification: FalsificationVerdict
    arm_d_in_top5: int
    arm_d_in_top20: int
    arm_d_in_top25: int


def _slice_v5_inputs(v5_inputs: WideV5ShortlistInputs, idx: Sequence[int], n_orig: int) -> WideV5ShortlistInputs:
    if len(idx) == n_orig and list(idx) == list(range(n_orig)):
        return v5_inputs
    arr_idx = np.asarray(idx, dtype=np.int64)
    update: dict[str, Any] = {}
    for field in (
        "raw_selector_score",
        "spectral_selector_score",
        "peak_reader_score",
        "fg_np_score",
        "fg_gen_score",
        "fg_pred_prec_new",
        "fg_excl_net_new",
        "rtr_d2z_score",
        "base_rte_score",
    ):
        val = getattr(v5_inputs, field)
        if val is not None and len(val) == n_orig:
            update[field] = np.asarray(val, dtype=np.float64)[arr_idx]
    if v5_inputs.peak_evidence is not None and len(v5_inputs.peak_evidence.generated) == n_orig:
        pe = v5_inputs.peak_evidence
        update["peak_evidence"] = PeakEvidence(
            spectra=pe.spectra,
            landed=tuple(arr[arr_idx] for arr in pe.landed),
            generated=pe.generated[arr_idx],
        )
    for field in ("judge_formula_scores", "judge_n_tokens"):
        val = getattr(v5_inputs, field)
        if val is not None and len(val) == n_orig:
            update[field] = np.asarray(val, dtype=np.float64)[arr_idx]
    if v5_inputs.judge_spec_scores is not None:
        js = np.asarray(v5_inputs.judge_spec_scores, dtype=np.float64)
        if js.ndim == 2 and js.shape[1] == n_orig:
            update["judge_spec_scores"] = js[:, arr_idx]
        elif js.ndim == 1 and len(js) == n_orig:
            update["judge_spec_scores"] = js[arr_idx]
    return v5_inputs.model_copy(update=update)


def _slice_v6_d_inputs(v6_d_inputs: WideV6DInputs | None, idx: Sequence[int], n_orig: int) -> WideV6DInputs:
    inp = v6_d_inputs or WideV6DInputs()
    if len(idx) == n_orig and list(idx) == list(range(n_orig)):
        return inp
    arr_idx = np.asarray(idx, dtype=np.int64)
    update: dict[str, Any] = {}
    for field in (
        "fg_pred_prec",
        "fg_excl_net",
        "fg_idf_cosine",
        "fg_min_scan",
        "rtr_d2z_score",
        "judge_formula_scores",
        "judge_n_tokens",
        "writer_seq_score",
        "is_crossover",
        "stage2_pure_untouched",
        "stage2_cross_score",
        "cross_frag_balance",
        "fg_np",
        "fg_gen",
    ):
        val = getattr(inp, field)
        if val is not None and len(val) == n_orig:
            update[field] = np.asarray(val)[arr_idx]
    if inp.judge_spec_scores is not None:
        js = np.asarray(inp.judge_spec_scores, dtype=np.float64)
        if js.ndim == 2 and js.shape[1] == n_orig:
            update["judge_spec_scores"] = js[:, arr_idx]
        elif js.ndim == 1 and len(js) == n_orig:
            update["judge_spec_scores"] = js[arr_idx]
    if inp.peak_evidence is not None and len(inp.peak_evidence.generated) == n_orig:
        pe = inp.peak_evidence
        update["peak_evidence"] = PeakEvidence(
            spectra=pe.spectra,
            landed=tuple(arr[arr_idx] for arr in pe.landed),
            generated=pe.generated[arr_idx],
        )
    return inp.model_copy(update=update)


_NEON_EXTRA_D_COLS: tuple[str, ...] = (
    "tan_to_pure_base1",
    "max_tan_pool15",
    "max_tan_beam5_other",
    "cross_frag_balance",
    "fg_idf_cosine",
    "fg_min_scan",
    "writer_seq_score",
    "dec_spec_min",
    "dec_spec_std",
    "dec_spec_range",
)
_V6_D_NEON_COL_INDEX: dict[str, int] = {
    **_V6_D_COL_INDEX,
    **{name: len(WIDE_V6_D_COLS) + i for i, name in enumerate(_NEON_EXTRA_D_COLS)},
}


def _neon_extra_arm_d_matrix(
    X_d_raw: np.ndarray,
    clean_d: Sequence[PooledCandidate],
    clean_cks: Sequence[str],
    d_inputs: WideV6DInputs,
    ordered_r_list: Sequence[PooledCandidate],
) -> tuple[np.ndarray, dict[str, int]]:
    """Augment `X_d_raw` with the 10 non-`WIDE_V6_D_COLS` Neon donor columns (4 structural + 6 Batch-4/5 extra)
    so ALL 19 `NEON_D_EXTRA_COLS` extract with exact live-vs-offline parity (zero extra GPU or Morgan calls)."""
    k = len(clean_d)
    extra = np.full((k, len(_NEON_EXTRA_D_COLS)), np.nan, dtype=np.float64)
    if k == 0:
        return np.hstack([X_d_raw, extra]), _V6_D_NEON_COL_INDEX

    is_cross = X_d_raw[:, _V6_D_COL_INDEX["is_crossover"]] >= 0.5
    pure_in = _check_v6_d_len(d_inputs.stage2_pure_untouched, k, "stage2_pure_untouched")
    pure_scores = np.where(np.isfinite(pure_in), pure_in, 0.0) if pure_in is not None else np.zeros(k, dtype=np.float64)
    base_indices = [i for i in range(k) if not bool(is_cross[i])]
    base_indices.sort(key=lambda i: (-float(pure_scores[i]), clean_cks[i], clean_d[i].smiles))

    cand_fps = [morgan2_fingerprint(c.smiles) for c in clean_d]
    base_top5 = [(clean_cks[i], cand_fps[i]) for i in base_indices[:5] if cand_fps[i] is not None]
    base1_fp = cand_fps[base_indices[0]] if base_indices else None
    pool_smiles = d_inputs.pool15_smiles if d_inputs.pool15_smiles else tuple(c.smiles for c in ordered_r_list[:15])
    pool_fps = [fp for s in pool_smiles if (fp := morgan2_fingerprint(s)) is not None]
    frag_bal = _check_v6_d_len(d_inputs.cross_frag_balance, k, "cross_frag_balance")

    # 1. Peak-level `fg_idf_cosine` & `fg_min_scan` (from Stage-2 capture or `peak_evidence` fallback).
    idf_in = _check_v6_d_len(d_inputs.fg_idf_cosine, k, "fg_idf_cosine")
    min_scan_in = _check_v6_d_len(d_inputs.fg_min_scan, k, "fg_min_scan")
    if (idf_in is None or min_scan_in is None) and d_inputs.peak_evidence is not None:
        pk_fb = _peak_metrics_vs_base(
            d_inputs.peak_evidence,
            X_d_raw[:, _V6_D_COL_INDEX["fragment_explanation"]],
            ~is_cross,
        )
        if idf_in is None:
            idf_in = pk_fb["fg_idf_cosine"]
        if min_scan_in is None:
            min_scan_in = pk_fb["fg_min_scan"]

    # 2. Unfiltered beam `writer_seq_score` (exact match with `wide_v6_d_feature_matrix`).
    seq_in = _check_v6_d_len(d_inputs.writer_seq_score, k, "writer_seq_score")
    seq_arr = (
        seq_in
        if seq_in is not None
        else np.asarray(
            [np.nan if c.writer_seq_score is None else float(c.writer_seq_score) for c in clean_d],
            dtype=np.float64,
        )
    )

    # 3. Multi-scan judge stats `dec_spec_min`, `dec_spec_std`, `dec_spec_range` (exact match with `step3`).
    mn = np.full(k, np.nan, dtype=np.float64)
    sd = np.full(k, np.nan, dtype=np.float64)
    srange = np.full(k, np.nan, dtype=np.float64)
    if d_inputs.judge_spec_scores is not None:
        spec_mat = np.asarray(d_inputs.judge_spec_scores, dtype=np.float64)
        if spec_mat.ndim == 1:
            spec_mat = spec_mat[None, :]
        if spec_mat.shape[1] != k:
            raise ValueError(f"judge_spec_scores width {spec_mat.shape[1]} != {k}")
        for i in range(k):
            col = spec_mat[:, i]
            vals = col[np.isfinite(col)]
            if len(vals):
                v_min = float(vals.min())
                v_max = float(vals.max())
                mn[i] = v_min
                sd[i] = float(vals.std()) if len(vals) > 1 else 0.0
                srange[i] = v_max - v_min
    else:
        sc = np.asarray(
            [np.nan if c.decoder_score is None else float(c.decoder_score) for c in clean_d],
            dtype=np.float64,
        )
        mn = sc.copy()
        sd = np.where(np.isfinite(sc), 0.0, np.nan)
        srange = np.where(np.isfinite(sc), 0.0, np.nan)

    for i in range(k):
        fp = cand_fps[i]
        if fp is not None:
            if base1_fp is not None:
                extra[i, 0] = float(DataStructs.TanimotoSimilarity(fp, base1_fp))
            if pool_fps:
                extra[i, 1] = float(max(DataStructs.BulkTanimotoSimilarity(fp, pool_fps)))
            b5_fps = [bfp for bck, bfp in base_top5 if bck != clean_cks[i]]
            if b5_fps:
                extra[i, 2] = float(max(DataStructs.BulkTanimotoSimilarity(fp, b5_fps)))
        if frag_bal is not None and bool(is_cross[i]) and math.isfinite(float(frag_bal[i])):
            extra[i, 3] = float(frag_bal[i])
        if idf_in is not None:
            extra[i, 4] = float(idf_in[i])
        if min_scan_in is not None:
            extra[i, 5] = float(min_scan_in[i])
        extra[i, 6] = float(seq_arr[i])
        extra[i, 7] = float(mn[i])
        extra[i, 8] = float(sd[i])
        extra[i, 9] = float(srange[i])

    return np.hstack([X_d_raw, extra]), _V6_D_NEON_COL_INDEX


class WideV6ArbitratorRuntime:
    """Fork-safe pure-NumPy + LightGBM (`num_threads=1`) runtime for `wide-v6_R` + `wide-v6_D` + Arbitrator."""

    def __init__(self, spec: WideV6ArbitratorSpec):
        self.spec = spec
        self.astra_vote = AstraVote(spec.astra_vote) if spec.astra_vote is not None else None
        self.neon_fusion: NeonFusionRuntime | None = (
            NeonFusionRuntime(spec.neon_fusion) if spec.neon_fusion is not None else None
        )
        self.last_neon_d_signals: dict[str, NeonArmDSignals] = {}
        self._r_boosters: dict[str, tuple[lgb.Booster, ...]] = {}
        self._r_col_idx: dict[str, np.ndarray] = {}
        self._r_spec_lp_idx = _V6_R_COL_INDEX["spec_log_place"]
        for m in spec.arm_r_members:
            boosters = tuple(lgb.Booster(model_str=t) for t in m.model_texts)
            for b in boosters:
                if tuple(b.feature_name()) != m.columns:
                    raise ValueError(f"wide-v6_R member {m.name!r} feature_name mismatch")
            self._r_boosters[m.name] = boosters
            self._r_col_idx[m.name] = np.asarray([_V6_R_COL_INDEX[c] for c in m.columns], dtype=np.int64)

        self._d_boosters: dict[str, tuple[lgb.Booster, ...]] = {}
        self._d_col_idx: dict[str, np.ndarray] = {}
        for m in spec.arm_d_members:
            boosters = tuple(lgb.Booster(model_str=t) for t in m.model_texts)
            for b in boosters:
                if tuple(b.feature_name()) != m.columns:
                    raise ValueError(f"wide-v6_D member {m.name!r} feature_name mismatch")
            self._d_boosters[m.name] = boosters
            self._d_col_idx[m.name] = np.asarray([_V6_D_COL_INDEX[c] for c in m.columns], dtype=np.int64)

    @staticmethod
    def _mol_z(scores: np.ndarray) -> np.ndarray:
        if len(scores) == 0:
            return np.empty(0, dtype=np.float64)
        sd = float(scores.std())
        return (scores - float(scores.mean())) / sd if sd > 1e-6 else np.zeros_like(scores)

    def score_arm_r_matrix(self, X_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute `(s_c1, s_r)` (`W_LIB`, `W_NOLIB`) z-normalized scores for an Arm-R feature matrix."""
        if len(X_r) == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        z_by_member: dict[str, np.ndarray] = {}
        for m in self.spec.arm_r_members:
            x = np.ascontiguousarray(X_r[:, self._r_col_idx[m.name]], dtype=np.float32)
            margin = np.mean([b.predict(x, raw_score=True, num_threads=1) for b in self._r_boosters[m.name]], axis=0)
            if m.anchor == "neg_spec_log_place":
                anchor_vec = -np.nan_to_num(X_r[:, self._r_spec_lp_idx], nan=0.0).astype(np.float64)
                raw = anchor_vec + np.asarray(margin, dtype=np.float64)
            else:
                raw = np.asarray(margin, dtype=np.float64)
            z_by_member[m.name] = self._mol_z(raw)

        s_c1 = self._mol_z(sum(float(w) * z_by_member[name] for name, w in self.spec.arm_r_weights_lib.items()))
        s_r = self._mol_z(sum(float(w) * z_by_member[name] for name, w in self.spec.arm_r_weights_nolib.items()))
        return s_c1, s_r

    def score_arm_d_matrix(self, X_d: np.ndarray) -> np.ndarray:
        """Compute `s_d` z-normalized scores for an Arm-D feature matrix."""
        if len(X_d) == 0:
            return np.empty(0, dtype=np.float64)
        z_by_member: dict[str, np.ndarray] = {}
        for m in self.spec.arm_d_members:
            x = np.ascontiguousarray(X_d[:, self._d_col_idx[m.name]], dtype=np.float32)
            margin = np.mean([b.predict(x, raw_score=True, num_threads=1) for b in self._d_boosters[m.name]], axis=0)
            z_by_member[m.name] = self._mol_z(np.asarray(margin, dtype=np.float64))
        return self._mol_z(sum(float(w) * z_by_member[name] for name, w in self.spec.arm_d_weights.items()))

    @property
    def requires_analog_max(self) -> bool:
        """Whether any `wide-v6_R` member reads `analog_max_*` features."""
        return self.spec.requires_analog_max

    def save(self, path: Path) -> Path:
        return self.spec.save(path)

    @classmethod
    def load(cls, path: Path) -> WideV6ArbitratorRuntime:
        return cls(WideV6ArbitratorSpec.load(path))

    def _compute_g_v5(
        self,
        X_r: np.ndarray,
        leader_top3_covered: float,
        leader_few_pairs: float,
        max_lib: float,
    ) -> float:
        if len(X_r) == 0:
            return 0.0
        lsm_idx = _V6_R_COL_INDEX["leader_spec_margin_z"]
        lsm = float(X_r[0, lsm_idx]) if math.isfinite(float(X_r[0, lsm_idx])) else 0.0
        top3 = float(leader_top3_covered) if math.isfinite(leader_top3_covered) else 0.0
        few = float(leader_few_pairs) if math.isfinite(leader_few_pairs) else 0.0
        g = float(np.clip((top3 - self.spec.gate_lo) / max(self.spec.gate_hi - self.spec.gate_lo, 1e-9), 0.0, 1.0)) * (
            1.0 - self.spec.gate_few_atten * few
        )
        if self.spec.gate_lib_lo is not None:
            g *= float(
                np.clip(
                    (max_lib - self.spec.gate_lib_lo) / max(self.spec.gate_lib_hi - self.spec.gate_lib_lo, 1e-9),
                    0.0,
                    1.0,
                )
            )
        if self.spec.gate_spec_floor is not None:
            span = max(self.spec.gate_spec_hi - self.spec.gate_spec_lo, 1e-9)
            g *= float(np.clip((lsm - self.spec.gate_spec_lo) / span, self.spec.gate_spec_floor, 1.0))
        return float(np.clip(g, 0.0, 1.0))

    def score_arm_r(
        self,
        arm_r_candidates: Sequence[PooledCandidate],
        v5_inputs: WideV5ShortlistInputs,
        *,
        connectivity_key_of: Callable[[Any], str] | Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Score clean deduplicated Arm-R shortlist (`<= arm_r_cap`) in selector order without touching Arm D."""
        key_fn = _resolve_key_fn(connectivity_key_of)
        r_keep_idx: list[int] = []
        seen_r_keys: set[str] = set()
        for idx, cand in enumerate(arm_r_candidates):
            if len(r_keep_idx) >= self.spec.arm_r_cap:
                break
            if cand.groups == frozenset({PoolGroupName.WRITTEN}):
                continue
            ck = key_fn(cand)
            if not ck or ck in seen_r_keys:
                continue
            seen_r_keys.add(ck)
            r_keep_idx.append(idx)

        clean_r = [arm_r_candidates[i] for i in r_keep_idx]
        r_inputs = _slice_v5_inputs(v5_inputs, r_keep_idx, len(arm_r_candidates))
        X_r, leader_top3, leader_few = wide_v6_r_feature_matrix(clean_r, r_inputs)
        s_c1_raw, s_r_raw = self.score_arm_r_matrix(X_r)
        max_lib = max((v for v in (_cand_lib(c) for c in clean_r) if math.isfinite(v)), default=0.0)
        g_v5 = self._compute_g_v5(X_r, leader_top3, leader_few, max_lib)
        if clean_r:
            p_r_raw, _ = union_bayes_probabilities(
                s_c1_raw,
                s_r_raw,
                np.empty(0, dtype=np.float64),
                g_v5=g_v5,
                pi_d=0.0,
                tau_c1=self.spec.tau_c1,
                tau_r=self.spec.tau_r,
                tau_d=self.spec.tau_d,
            )
            r_perm = sorted(
                range(len(clean_r)),
                key=lambda i: (-float(p_r_raw[i]), _canonical_tie_key(clean_r[i])),
            )
        else:
            p_r_raw = np.empty(0, dtype=np.float64)
            r_perm = []
        ordered_r = [clean_r[i] for i in r_perm]
        s_c1 = s_c1_raw[r_perm] if r_perm else np.empty(0, dtype=np.float64)
        s_r = s_r_raw[r_perm] if r_perm else np.empty(0, dtype=np.float64)
        return {
            "clean_r": clean_r,
            "vote_signals": retrieval_signals(
                clean_r, X_r, _V6_R_COL_INDEX, r_inputs.judge_spec_scores, r_inputs.judge_formula_scores
            )
            if self.astra_vote is not None
            else {},
            "neon_r_signals": neon_retrieval_signals(
                clean_r,
                X_r,
                _V6_R_COL_INDEX,
                r_inputs.judge_spec_scores,
                r_inputs.judge_formula_scores,
                s_c1=s_c1_raw,
                s_r=s_r_raw,
            )
            if self.neon_fusion is not None
            else {},
            "clean_r_indices": r_keep_idx,
            "s_c1_clean": s_c1_raw,
            "s_r_clean": s_r_raw,
            "p_r_clean": p_r_raw,
            "ordered_r": ordered_r,
            "r_perm": r_perm,
            "s_c1": s_c1,
            "s_r": s_r,
            "g_v5": g_v5,
            "max_lib": max_lib,
            "seen_r_keys": seen_r_keys,
        }

    def arbitrate_from_scored_arm_r(
        self,
        ordered_r: Sequence[PooledCandidate],
        s_c1: np.ndarray,
        s_r: np.ndarray,
        *,
        g_v5: float,
        max_lib: float,
        arm_d_candidates: Sequence[PooledCandidate],
        v6_d_inputs: WideV6DInputs | None = None,
        beam_stats: UnfilteredBeamStats | None = None,
        beam_stats_fn: Callable[[CandidateSpectralScores | None], UnfilteredBeamStats] | None = None,
        rho_novel_cat: float | None = None,
        top1_in_cat: bool | None = None,
        n_raw_beam: int | None = None,
        pc_rte_fg_tan: float | None = None,
        cbw_seeds: Sequence[CbwSeed] = (),
        connectivity_key_of: Callable[[Any], str] | Mapping[str, str] | None = None,
        protected_catalog_top_k: int | None = None,
        top_k: int | None = None,
        arm_d_scorer: ArmDScorer | None = None,
    ) -> WideV6ArbitratorResult:
        """Complete Arm-D scoring, 12-feature arbitration, and Stage-A safety envelope given pre-scored Arm R."""
        self.last_neon_d_signals = {}
        key_fn = _resolve_key_fn(connectivity_key_of)
        eff_top_k = self.spec.top_k if top_k is None else top_k
        prot_k = self.spec.protected_catalog_top_k if protected_catalog_top_k is None else protected_catalog_top_k

        ordered_r_list = list(ordered_r[: self.spec.arm_r_cap])
        seen_r_keys = {ck for c in ordered_r_list if (ck := key_fn(c))}
        s_c1_arr = np.asarray(s_c1[: len(ordered_r_list)], dtype=np.float64)
        s_r_arr = np.asarray(s_r[: len(ordered_r_list)], dtype=np.float64)

        d_keep_idx: list[int] = []
        seen_d_keys: set[str] = set()
        for idx, cand in enumerate(arm_d_candidates):
            ck = key_fn(cand)
            if not ck or ck in seen_r_keys or ck in seen_d_keys:
                continue
            seen_d_keys.add(ck)
            d_keep_idx.append(idx)

        clean_d = [arm_d_candidates[i] for i in d_keep_idx]
        d_inputs = _slice_v6_d_inputs(v6_d_inputs, d_keep_idx, len(arm_d_candidates))

        # Score ALL deduplicated Arm D (`base + R_cross_only` crossover) relative to ordered Arm R,
        # apply non-destructive cluster deferral (`max-2@0.80`), and THEN slice to Top-30 (`arm_d_cap`).
        X_d_raw: np.ndarray | None = None
        if arm_d_scorer is not None and clean_d:
            raw_d_scores = np.asarray(arm_d_scorer(clean_d, ordered_r_list, d_inputs), dtype=np.float64)
            if len(raw_d_scores) != len(clean_d):
                raise ValueError(f"arm_d_scorer returned {len(raw_d_scores)} scores for {len(clean_d)} candidates")
            s_d_raw = self._mol_z(raw_d_scores)
            if self.neon_fusion is not None:
                X_d_raw = wide_v6_d_feature_matrix(clean_d, ordered_r_list, d_inputs)
        else:
            X_d_raw = wide_v6_d_feature_matrix(clean_d, ordered_r_list, d_inputs)
            s_d_raw = self.score_arm_d_matrix(X_d_raw)
        if clean_d:
            d_base_perm = sorted(
                range(len(clean_d)),
                key=lambda i: (-float(s_d_raw[i]), _canonical_tie_key(clean_d[i])),
            )
            d_deferred_pairs = non_destructive_cluster_defer(
                [(clean_d[i], float(s_d_raw[i])) for i in d_base_perm],
                threshold=self.spec.defer_threshold,
                max_per_cluster=self.spec.defer_max_per_cluster,
                smiles_of=lambda pair: pair[0].smiles,
                limit=self.spec.arm_d_cap,
            )
            ordered_d = [pair[0] for pair in d_deferred_pairs]
            s_d = np.asarray([pair[1] for pair in d_deferred_pairs], dtype=np.float64)
            if self.neon_fusion is not None and X_d_raw is not None:
                clean_cks = [key_fn(c) for c in clean_d]
                X_d_neon, neon_d_col_idx = _neon_extra_arm_d_matrix(
                    X_d_raw, clean_d, clean_cks, d_inputs, ordered_r_list
                )
                orig_idx_by_smi = {c.smiles: i for i, c in enumerate(clean_d)}
                ord_idx = np.asarray([orig_idx_by_smi[c.smiles] for c in ordered_d], dtype=np.int64)
                is_cross_ord = X_d_raw[ord_idx, _V6_D_COL_INDEX["is_crossover"]] >= 0.5
                fg_np_in = _check_v6_d_len(d_inputs.fg_np, len(clean_d), "fg_np")
                fg_gen_in = _check_v6_d_len(d_inputs.fg_gen, len(clean_d), "fg_gen")
                self.last_neon_d_signals = neon_arm_d_signals(
                    ordered_d,
                    X_d_neon[ord_idx],
                    neon_d_col_idx,
                    s_d,
                    is_crossover=is_cross_ord,
                    fg_np=fg_np_in[ord_idx] if fg_np_in is not None else None,
                    fg_gen=fg_gen_in[ord_idx] if fg_gen_in is not None else None,
                )
        else:
            ordered_d = []
            s_d = np.empty(0, dtype=np.float64)

        union = assemble_quota_union(
            ordered_r_list,
            ordered_d,
            connectivity_key_of=key_fn,
            arm_r_cap=self.spec.arm_r_cap,
            arm_d_cap=self.spec.arm_d_cap,
        )

        d_star_cand = ordered_d[0] if ordered_d else None
        resolved_beam_stats = beam_stats
        if resolved_beam_stats is None and beam_stats_fn is not None:
            d_star_scores = (
                CandidateSpectralScores(
                    fg2=_cand_fg2(d_star_cand),
                    rte=_cand_rte(d_star_cand),
                    dec_net=_cand_dec_net(d_star_cand),
                )
                if d_star_cand is not None
                else None
            )
            resolved_beam_stats = beam_stats_fn(d_star_scores)

        # Extract 12 arbitrator query features and compute calibrated pi_D(q) & union probabilities P(c | q).
        x_q = extract_arbitrator_query_features(
            ordered_r_list,
            ordered_d,
            s_r=s_r_arr,
            beam_stats=resolved_beam_stats,
            rho_novel_cat=rho_novel_cat,
            top1_in_cat=top1_in_cat,
            n_raw_beam=n_raw_beam,
            pc_rte_fg_tan=pc_rte_fg_tan,
            cbw_seeds=cbw_seeds,
            falsification_fg_margin=self.spec.falsification_fg_margin,
            falsification_rte_margin=self.spec.falsification_rte_margin,
            falsification_dec_margin=self.spec.falsification_dec_margin,
        )
        pi_d = float(self.spec.arbitrator.predict_proba(x_q)) if ordered_d else 0.0
        probs_r, probs_d = union_bayes_probabilities(
            s_c1_arr,
            s_r_arr,
            s_d,
            g_v5=g_v5,
            pi_d=pi_d,
            tau_c1=self.spec.tau_c1,
            tau_r=self.spec.tau_r,
            tau_d=self.spec.tau_d,
        )
        union_probs = (
            np.concatenate([probs_r, probs_d]) if (len(probs_r) or len(probs_d)) else np.empty(0, dtype=np.float64)
        )

        # Evaluate 3-Auditor Falsification Gate & CBW echo state.
        r_arm_cands = [
            ArmCandidate(
                key=key_fn(c),
                smiles=c.smiles,
                arm="R",
                score=float(probs_r[i]),
                fg2=_cand_fg2(c),
                rte=_cand_rte(c),
                dec_net=_cand_dec_net(c),
                library_score=_cand_lib(c),
            )
            for i, c in enumerate(ordered_r_list)
        ]
        d_star_arm = (
            ArmCandidate(
                key=key_fn(d_star_cand),
                smiles=d_star_cand.smiles,
                arm="D",
                score=float(probs_d[0]),
                fg2=_cand_fg2(d_star_cand),
                rte=_cand_rte(d_star_cand),
                dec_net=_cand_dec_net(d_star_cand),
                fp4_score=_cand_dec_net(d_star_cand) if math.isfinite(_cand_dec_net(d_star_cand)) else None,
                in_wr1=bool(getattr(d_star_cand, "in_wr1", False)),
                in_fp4=bool(getattr(d_star_cand, "in_fp4", False)),
            )
            if d_star_cand is not None
            else None
        )
        gate = StrictOrthogonalFalsificationGate(
            max_lib_threshold=self.spec.tier0_max_lib_threshold,
            min_delta_fg=self.spec.falsification_fg_margin,
            min_delta_rte=self.spec.falsification_rte_margin,
            min_delta_dec_net=self.spec.falsification_dec_margin,
            cbw_echo_tanimoto=self.spec.cbw_echo_tanimoto,
        )
        verdict = gate.evaluate_falsification(d_star_arm, r_arm_cands, max_lib, cbw_seeds=cbw_seeds)
        if d_star_cand is not None and bool(getattr(d_star_cand, "is_cbw_echo", False)) and not verdict.is_cbw_echo:
            reason = f"{verdict.reason}; cbw_echo_knockoff" if verdict.reason != "passed" else "cbw_echo_knockoff"
            verdict = verdict.model_copy(update={"passed": False, "is_cbw_echo": True, "reason": reason})

        # Apply Stage-A Tier 0/1/2 Hard Safety Envelope over Bayes union entries.
        # Entry tuple: (union_index, cand, ck, is_d, prob)
        n_r = len(ordered_r_list)
        r_items = [(i, ordered_r_list[i], union.connectivity_keys[i], False, float(probs_r[i])) for i in range(n_r)]
        d_items = [
            (n_r + i, ordered_d[i], union.connectivity_keys[n_r + i], True, float(probs_d[i]))
            for i in range(len(ordered_d))
        ]

        eff_top1_in_cat = bool(x_q[1] > 0.5)
        tier0_triggers: list[str] = []
        if g_v5 >= self.spec.tier0_gv5_threshold:
            tier0_triggers.append(f"g_v5={g_v5:.3f}>={self.spec.tier0_gv5_threshold:.2f}")
        if max_lib >= self.spec.tier0_max_lib_threshold:
            tier0_triggers.append(f"max_lib={max_lib:.3f}>={self.spec.tier0_max_lib_threshold:.2f}")
        if eff_top1_in_cat:
            tier0_triggers.append("top1_in_cat")

        final_items: list[tuple[int, Any, str, bool, float]]
        if tier0_triggers:
            tier: Literal[0, 1, 2] = 0
            tier_reason = "tier0:" + ",".join(tier0_triggers)
            if not r_items:
                final_items = list(d_items[:eff_top_k])
            else:
                prot_head = min(eff_top_k, max(0, prot_k))
                max_tail_d = min(self.spec.tier0_max_d_seats, max(0, eff_top_k - prot_head))
                head_r = r_items[:prot_head]
                tail_r = r_items[prot_head:]
                tail_slots = max(0, eff_top_k - len(head_r))
                tail_pool = sorted(
                    [*tail_r, *d_items],
                    key=lambda it: (-it[4], 1 if it[3] else 0, it[0]),
                )
                tail_chosen: list[tuple[int, Any, str, bool, float]] = []
                tail_d_selected: list[tuple[int, Any, str, bool, float]] = []
                skipped_d: list[tuple[int, Any, str, bool, float]] = []
                for it in tail_pool:
                    if len(tail_chosen) >= tail_slots:
                        break
                    if it[3]:
                        if len(tail_d_selected) >= max_tail_d:
                            continue
                        is_diverse = all(
                            not math.isfinite(t := morgan2_tanimoto(it[1].smiles, prev[1].smiles))
                            or t < self.spec.defer_threshold
                            for prev in tail_d_selected
                        )
                        if is_diverse:
                            tail_d_selected.append(it)
                            tail_chosen.append(it)
                        else:
                            skipped_d.append(it)
                    else:
                        tail_chosen.append(it)
                if len(tail_chosen) < tail_slots and skipped_d:
                    for it in skipped_d:
                        if len(tail_chosen) >= tail_slots or len(tail_d_selected) >= max_tail_d:
                            break
                        tail_d_selected.append(it)
                        tail_chosen.append(it)
                final_items = [*head_r, *tail_chosen][:eff_top_k]
        elif verdict.passed and not verdict.is_cbw_echo and d_items:
            tier = 2
            tier_reason = "tier2:falsification_passed"
            n_ins = min(self.spec.tier2_insurance_r, len(r_items))
            ins_r = r_items[:n_ins]
            rest_pool = sorted(
                [*r_items[n_ins:], *d_items],
                key=lambda it: (-it[4], 0 if it[3] else 1, it[0]),
            )
            top5_target = min(5, eff_top_k)
            top5_rest_slots = max(0, top5_target - len(ins_r))
            chosen_rest: list[tuple[int, Any, str, bool, float]] = []
            d_top5 = 0
            overflow: list[tuple[int, Any, str, bool, float]] = []
            for it in rest_pool:
                if len(chosen_rest) < top5_rest_slots:
                    if it[3] and d_top5 >= self.spec.tier2_top_d_slots:
                        overflow.append(it)
                        continue
                    chosen_rest.append(it)
                    if it[3]:
                        d_top5 += 1
                else:
                    overflow.append(it)
            head5 = sorted([*ins_r, *chosen_rest], key=lambda it: (-it[4], 0 if it[3] else 1, it[0]))
            tail = sorted(overflow, key=lambda it: (-it[4], 1 if it[3] else 0, it[0]))
            final_items = [*head5, *tail][:eff_top_k]
        else:
            tier = 1
            tier_reason = (
                "tier1:cbw_echo" if verdict.is_cbw_echo else f"tier1:{verdict.reason or 'falsification_failed'}"
            )
            pin_r = r_items[: min(self.spec.tier1_pin_r, eff_top_k)]
            tail = sorted(
                [*r_items[len(pin_r) :], *d_items],
                key=lambda it: (-it[4], 1 if it[3] else 0, it[0]),
            )
            final_items = [*pin_r, *tail][:eff_top_k]

        ranked_candidates = tuple(it[1] for it in final_items)
        ranked_keys = tuple(it[2] for it in final_items)
        ranked_is_d = tuple(it[3] for it in final_items)
        ranked_probs = tuple(it[4] for it in final_items)
        arm_d_in_top5 = sum(1 for d in ranked_is_d[:5] if d)
        arm_d_in_top20 = sum(1 for d in ranked_is_d[:20] if d)
        arm_d_in_top25 = sum(1 for d in ranked_is_d[:25] if d)

        return WideV6ArbitratorResult(
            ranked_candidates=ranked_candidates,
            ranked_keys=ranked_keys,
            ranked_is_arm_d=ranked_is_d,
            ranked_probabilities=ranked_probs,
            union=union,
            union_probabilities=tuple(float(v) for v in union_probs.tolist()),
            s_c1=s_c1_arr,
            s_r=s_r_arr,
            s_d=s_d,
            g_v5=g_v5,
            max_lib=max_lib,
            pi_d=pi_d,
            tier=tier,
            tier_reason=tier_reason,
            falsification=verdict,
            arm_d_in_top5=arm_d_in_top5,
            arm_d_in_top20=arm_d_in_top20,
            arm_d_in_top25=arm_d_in_top25,
        )

    def rank_query(
        self,
        arm_r_candidates: Sequence[PooledCandidate],
        arm_d_candidates: Sequence[PooledCandidate],
        v5_inputs: WideV5ShortlistInputs,
        *,
        v6_d_inputs: WideV6DInputs | None = None,
        beam_stats: UnfilteredBeamStats | None = None,
        beam_stats_fn: Callable[[CandidateSpectralScores | None], UnfilteredBeamStats] | None = None,
        rho_novel_cat: float | None = None,
        top1_in_cat: bool | None = None,
        n_raw_beam: int | None = None,
        pc_rte_fg_tan: float | None = None,
        cbw_seeds: Sequence[CbwSeed] = (),
        connectivity_key_of: Callable[[Any], str] | Mapping[str, str] | None = None,
        protected_catalog_top_k: int | None = None,
        top_k: int | None = None,
        arm_d_scorer: ArmDScorer | None = None,
    ) -> WideV6ArbitratorResult:
        """Compute disjoint Bayes probabilities `P(c | q)` across `<= 70` union candidates and apply the
        Stage-A Tier 0/1/2 Hard Safety Envelope."""
        scored_r = self.score_arm_r(arm_r_candidates, v5_inputs, connectivity_key_of=connectivity_key_of)
        return self.arbitrate_from_scored_arm_r(
            scored_r["ordered_r"],
            scored_r["s_c1"],
            scored_r["s_r"],
            g_v5=scored_r["g_v5"],
            max_lib=scored_r["max_lib"],
            arm_d_candidates=arm_d_candidates,
            v6_d_inputs=v6_d_inputs,
            beam_stats=beam_stats,
            beam_stats_fn=beam_stats_fn,
            rho_novel_cat=rho_novel_cat,
            top1_in_cat=top1_in_cat,
            n_raw_beam=n_raw_beam,
            pc_rte_fg_tan=pc_rte_fg_tan,
            cbw_seeds=cbw_seeds,
            connectivity_key_of=connectivity_key_of,
            protected_catalog_top_k=protected_catalog_top_k,
            top_k=top_k,
            arm_d_scorer=arm_d_scorer,
        )
