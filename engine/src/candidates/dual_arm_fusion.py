
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from functools import lru_cache
from typing import Any, Literal, Self, TypeVar

import numpy as np
from pydantic import Field
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from src.common.datamodels import FrozenModel
from src.decoder.ensemble import DEFAULT_ZIPF_ALPHA, DEFAULT_ZIPF_C, zipf_infinite_z

DEFAULT_TOP_K = 25
ROUND_TRIP_PLACE_SCALE = 0.05

# Corroboration margins for `-everything`-safe catalog beam hits (FG2 on [0, 1], cosine-scaled RTE on ~[0, 1]).
DEFAULT_CORROB_FG_MARGIN = 0.03
DEFAULT_CORROB_RTE_MARGIN = 0.03

# Non-destructive Morgan-2 cluster deferral defaults (max-2@0.80, NEVER max-1@0.70).
DEFAULT_DEFER_THRESHOLD = 0.80
DEFAULT_DEFER_MAX_PER_CLUSTER = 2

# 3-Tier Analytical Shield defaults.
DEFAULT_TIER0_GV5_THRESHOLD = 0.50
DEFAULT_TIER0_MAX_LIB_THRESHOLD = 0.70
DEFAULT_TIER0_MAX_D_SEATS = 2
DEFAULT_TIER0_PROTECTED_HEAD = 20

DEFAULT_TIER1_PIN_R = 5
DEFAULT_TIER1_K_D_BY_SNOV: tuple[int, int, int, int] = (2, 5, 10, 15)
DEFAULT_SNOV_RHO_THRESHOLD = 0.90
DEFAULT_SNOV_PC_TAN_THRESHOLD = 0.50
DEFAULT_SNOV_DELTA_FG_THRESHOLD = 0.0

DEFAULT_TIER2_TOP_D_SLOTS = 3
DEFAULT_TIER2_INSURANCE_R = 2
DEFAULT_TIER2_TAIL_D_SEATS = 12

# Strict 3-auditor orthogonal falsification defaults.
DEFAULT_FALSIFY_MAX_LIB = 0.70
DEFAULT_FALSIFY_DELTA_FG = 0.03
DEFAULT_FALSIFY_DELTA_RTE = 0.0
DEFAULT_FALSIFY_DELTA_DEC_NET = 0.50
DEFAULT_CBW_ECHO_TAN = 0.85

# Automated visible-24 decoy-flooding checker defaults (S108 guard).
DEFAULT_FLOODING_MAX_TOP5 = 0.25
DEFAULT_FLOODING_MAX_TOP25 = 3.0

MaxRScope = Literal["top50", "top5"]
CatalogMatchState = Literal["confirmed", "unverified", "contradicted"]


class DualArmStageAConfig(FrozenModel):

    arm_d_max_candidates: int = Field(default=30, ge=1, le=200)
    defer_threshold: float = Field(default=DEFAULT_DEFER_THRESHOLD, ge=0.0, le=1.0)
    defer_max_per_cluster: int = Field(default=DEFAULT_DEFER_MAX_PER_CLUSTER, ge=1, le=25)
    tier0_g_v5: float = Field(default=DEFAULT_TIER0_GV5_THRESHOLD, ge=0.0, le=1.0)
    tier0_max_lib: float = Field(default=DEFAULT_TIER0_MAX_LIB_THRESHOLD, ge=0.0, le=1.0)
    tier0_tail_cap: int = Field(default=DEFAULT_TIER0_MAX_D_SEATS, ge=0, le=5)
    falsification_fg_margin: float = DEFAULT_FALSIFY_DELTA_FG
    falsification_rte_margin: float = DEFAULT_FALSIFY_DELTA_RTE
    falsification_dec_margin: float = DEFAULT_FALSIFY_DELTA_DEC_NET
    falsification_max_r_scope: MaxRScope = "top50"
    enable_beam_pubchem_rescue: bool = True
    unpin_undocumented_catalog_consensus: bool = False


_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_T = TypeVar("_T")


@lru_cache(maxsize=200_000)
def morgan2_fp_and_formula(smiles: str) -> tuple[DataStructs.ExplicitBitVect | None, str]:
    """Single-parse cached `(Morgan radius-2 2048-bit fingerprint, canonical Hill formula)` (`[B12-1]`)."""
    if not smiles:
        return None, ""
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None, ""
        return _MORGAN_GEN.GetFingerprint(mol), str(rdMolDescriptors.CalcMolFormula(mol))


def morgan2_fingerprint(smiles: str) -> DataStructs.ExplicitBitVect | None:
    """Return cached Morgan radius-2 2048-bit fingerprint for `smiles` (None if RDKit cannot parse)."""
    return morgan2_fp_and_formula(smiles)[0]


def morgan2_tanimoto(smiles_a: str, smiles_b: str) -> float:
    """Morgan-2 (2048-bit) Tanimoto similarity between two SMILES, or `math.nan` if either is unreadable."""
    fp_a = morgan2_fingerprint(smiles_a)
    fp_b = morgan2_fingerprint(smiles_b)
    if fp_a is None or fp_b is None:
        return math.nan
    if smiles_a == smiles_b:
        return 1.0
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def scale_rte_score(raw_round_trip_score: float | None, *, scale: float = ROUND_TRIP_PLACE_SCALE) -> float:
    """Convert raw `round_trip_score` (`cos/0.05 + leg`) to cosine-scaled RTE (`cos + 0.05*leg`)."""
    if raw_round_trip_score is None or not math.isfinite(raw_round_trip_score):
        return math.nan
    return float(raw_round_trip_score) * scale


def compute_tier0_g_v5(
    leader_top3_covered: float,
    leader_few_pairs: float,
    max_lib: float,
    leader_spec_margin_z: float,
    *,
    gate_lo: float = 0.55,
    gate_hi: float = 0.80,
    gate_few_atten: float = 0.50,
    gate_lib_lo: float = 0.50,
    gate_lib_hi: float = 0.75,
    gate_spec_lo: float = -0.50,
    gate_spec_hi: float = 1.00,
    gate_spec_floor: float = 0.0,
) -> float:
    """Pure Arm-R spectral-corroborated `g_v5` gate (`WideV5CompositeRuntime` formula; reads ZERO writer inputs)."""
    top3 = leader_top3_covered if math.isfinite(leader_top3_covered) else 0.0
    few = leader_few_pairs if math.isfinite(leader_few_pairs) else 0.0
    mlib = max_lib if math.isfinite(max_lib) else 0.0
    lsm = leader_spec_margin_z if math.isfinite(leader_spec_margin_z) else 0.0

    g_rr = float(np.clip((top3 - gate_lo) / max(gate_hi - gate_lo, 1e-9), 0.0, 1.0)) * (1.0 - gate_few_atten * few)
    g_lib = float(np.clip((mlib - gate_lib_lo) / max(gate_lib_hi - gate_lib_lo, 1e-9), 0.0, 1.0))
    g_spec = float(np.clip((lsm - gate_spec_lo) / max(gate_spec_hi - gate_spec_lo, 1e-9), gate_spec_floor, 1.0))
    return float(np.clip(g_rr * g_lib * g_spec, 0.0, 1.0))


class BeamEntry(FrozenModel):
    """One finished structure from an unfiltered writer member beam (before DB/PC exclusion)."""

    key: str
    smiles: str
    rank: int | None = None
    formula: str | None = None
    formula_prob: float | None = None
    log_probability: float | None = None


class CandidateSpectralScores(FrozenModel):
    """Orthogonal spectral-auditor scores for one candidate key."""

    fg2: float = math.nan
    rte: float = math.nan
    dec_net: float = math.nan
    fp4_score: float | None = None


class CbwSeed(FrozenModel):
    """Catalog-Before-Writer seed structure and its echo-free `ws-fp4` score."""

    key: str
    smiles: str
    fp4_score: float


class ArmCandidate(FrozenModel):
    """One candidate entry in Arm R (pure catalog/edit retrieval) or Arm D (novel written)."""

    key: str
    smiles: str
    arm: Literal["R", "D"]
    score: float = 0.0
    fg2: float = math.nan
    rte: float = math.nan
    dec_net: float = math.nan
    fp4_score: float | None = None
    library_score: float = math.nan
    in_wr1: bool = False
    in_fp4: bool = False
    member_share: float = 0.0
    zipf_weight: float = 0.0
    source: str = ""

    @property
    def effective_fp4_score(self) -> float:
        """Echo-free `ws-fp4` score used for CBW knockoff comparison (falls back to `dec_net`)."""
        if self.fp4_score is not None and math.isfinite(self.fp4_score):
            return float(self.fp4_score)
        return float(self.dec_net)


class UnfilteredBeamStats(FrozenModel):
    """Pre-exclusion Zipf statistics over the unfiltered `wr1` + `ws-fp4` union beam."""

    rho_novel_cat: float
    top1_in_cat: bool
    top1_key: str | None
    unfiltered_keys: tuple[str, ...]
    wr1_keys: frozenset[str]
    fp4_keys: frozenset[str]
    member_share: dict[str, float]
    zipf_weights: dict[str, float]
    corroborated_cat_keys: frozenset[str]
    uncorroborated_cat_keys: frozenset[str]
    corroboration_used: bool
    corroboration_fallback: bool
    total_zipf_mass: float
    top1_cat_state: CatalogMatchState | None = None
    unverified_cat_keys: frozenset[str] = frozenset()


class FalsificationVerdict(FrozenModel):
    """Result of `StrictOrthogonalFalsificationGate.evaluate_falsification`."""

    passed: bool
    delta_fg: float
    delta_rte: float
    delta_dec_net: float
    is_cbw_echo: bool
    max_lib: float = 0.0
    reason: str = ""


class StageAQuerySignals(FrozenModel):
    """Query-level analytical signals driving `StageADualArmFuser`."""

    g_v5: float
    max_lib: float
    rho_novel_cat: float
    top1_in_cat: bool
    pc_rte_fg_tan: float
    falsification_verdict: FalsificationVerdict
    delta_fg_vs_r_star: float = math.nan


class StageAFusionResult(FrozenModel):
    """Final Top-K fused ranking and diagnostic audit trace from `StageADualArmFuser`."""

    candidates: tuple[ArmCandidate, ...]
    tier: Literal[0, 1, 2]
    tier_reason: str
    s_nov: int
    s_nov_bits: tuple[int, int, int]
    k_d_budget: int
    arm_d_in_top5: int
    arm_d_in_top20: int
    arm_d_in_top25: int
    falsification: FalsificationVerdict

    @property
    def smiles_ranking(self) -> list[str]:
        return [candidate.smiles for candidate in self.candidates]

    @property
    def key_ranking(self) -> list[str]:
        return [candidate.key for candidate in self.candidates]


class DecoyFloodingReport(FrozenModel):
    """Summary of `check_visible_decoy_flooding` for automated `submit check` enforcement."""

    passed: bool
    molecules: int
    mean_new_top5: float
    mean_new_top5_outside_base25: float
    mean_new_top25: float
    max_new_top5: int
    max_new_top25: int
    leader_changes: int
    max_top5_limit: float
    max_top25_limit: float
    failures: tuple[str, ...]
    summary_line: str


def beam_order(entry: BeamEntry) -> tuple[int, float, str]:
    """Stable rank across members, including the two non-analog writers."""
    lp = entry.log_probability
    return (
        entry.rank if entry.rank is not None else 10**9,
        -lp if lp is not None and math.isfinite(lp) else 1e9,
        entry.key,
    )


def _member_zipf_weights(
    beam: Sequence[BeamEntry],
    *,
    zipf_c: float,
    zipf_alpha: float,
) -> dict[str, float]:
    """Compute per-key Zipf-calibrated `(c + r)^(-alpha) / Z_inf(c, alpha)` weights for one writer beam."""
    if not beam:
        return {}
    z = zipf_infinite_z(zipf_c, zipf_alpha)

    has_formula_probs = all(
        entry.formula is not None and entry.formula_prob is not None and math.isfinite(entry.formula_prob)
        for entry in beam
    )
    if has_formula_probs:
        by_formula: dict[str, list[BeamEntry]] = {}
        for entry in beam:
            assert entry.formula is not None
            by_formula.setdefault(entry.formula, []).append(entry)
        weights: dict[str, float] = {}
        for entries in by_formula.values():
            ordered = sorted(entries, key=beam_order)
            seen_formula_keys: set[str] = set()
            formula_rank = 0
            for entry in ordered:
                if not entry.key or entry.key in seen_formula_keys:
                    continue
                seen_formula_keys.add(entry.key)
                formula_rank += 1
                assert entry.formula_prob is not None
                f_prob = max(float(entry.formula_prob), 0.0)
                w = f_prob * ((zipf_c + formula_rank) ** (-zipf_alpha)) / z
                if w > weights.get(entry.key, -1.0):
                    weights[entry.key] = w
        return weights

    ordered = sorted(beam, key=beam_order)
    weights = {}
    rank = 0
    for entry in ordered:
        if not entry.key or entry.key in weights:
            continue
        rank += 1
        weights[entry.key] = ((zipf_c + rank) ** (-zipf_alpha)) / z
    return weights


def compute_unfiltered_beam_stats(
    wr1_beam: Sequence[BeamEntry] = (),
    fp4_beam: Sequence[BeamEntry] = (),
    *,
    database_window_keys: AbstractSet[str] = frozenset(),
    pubchem_window_keys: AbstractSet[str] = frozenset(),
    candidate_scores: Mapping[str, CandidateSpectralScores] | None = None,
    d_star_scores: CandidateSpectralScores | None = None,
    zipf_c: float = DEFAULT_ZIPF_C,
    zipf_alpha: float = DEFAULT_ZIPF_ALPHA,
    corrob_fg_margin: float = DEFAULT_CORROB_FG_MARGIN,
    corrob_rte_margin: float = DEFAULT_CORROB_RTE_MARGIN,
) -> UnfilteredBeamStats:
    """Compute pre-exclusion Zipf novelty mass (`rho_novel_cat`), 3-state catalog corroboration, and provenance."""
    wr1_w = _member_zipf_weights(wr1_beam, zipf_c=zipf_c, zipf_alpha=zipf_alpha)
    fp4_w = _member_zipf_weights(fp4_beam, zipf_c=zipf_c, zipf_alpha=zipf_alpha)

    active_members: list[dict[str, float]] = []
    if wr1_w:
        active_members.append(wr1_w)
    if fp4_w:
        active_members.append(fp4_w)

    wr1_keys = frozenset(wr1_w)
    fp4_keys = frozenset(fp4_w)
    if not active_members:
        return UnfilteredBeamStats(
            rho_novel_cat=0.0,
            top1_in_cat=False,
            top1_cat_state=None,
            top1_key=None,
            unfiltered_keys=(),
            wr1_keys=wr1_keys,
            fp4_keys=fp4_keys,
            member_share={},
            zipf_weights={},
            corroborated_cat_keys=frozenset(),
            unverified_cat_keys=frozenset(),
            uncorroborated_cat_keys=frozenset(),
            corroboration_used=False,
            corroboration_fallback=False,
            total_zipf_mass=0.0,
        )

    all_keys = wr1_keys | fp4_keys
    member_count = float(len(active_members))
    zipf_weights: dict[str, float] = {}
    member_share: dict[str, float] = {}
    for key in all_keys:
        zipf_weights[key] = sum(m.get(key, 0.0) for m in active_members) / member_count
        member_share[key] = sum(1.0 for m in active_members if key in m) / member_count

    unfiltered_keys = tuple(sorted(all_keys, key=lambda k: (-zipf_weights[k], k)))
    top1_key = unfiltered_keys[0]
    catalog_keys = frozenset(database_window_keys) | frozenset(pubchem_window_keys)
    beam_cat_hits = [k for k in unfiltered_keys if k in catalog_keys]

    ref_d_star = d_star_scores
    if ref_d_star is None and candidate_scores is not None:
        for key in unfiltered_keys:
            if key in catalog_keys:
                continue
            sc = candidate_scores.get(key)
            if sc is not None and (math.isfinite(sc.fg2) or math.isfinite(sc.rte)):
                ref_d_star = sc
                break

    has_d_star_scores = ref_d_star is not None and (math.isfinite(ref_d_star.fg2) or math.isfinite(ref_d_star.rte))

    corroborated: set[str] = set()
    unverified: set[str] = set()
    uncorroborated: set[str] = set()
    any_cat_comparable = False

    if not beam_cat_hits:
        corroboration_used = bool(candidate_scores is not None and has_d_star_scores)
        corroboration_fallback = not corroboration_used
    else:
        for key in beam_cat_hits:
            if candidate_scores is None or not has_d_star_scores or ref_d_star is None:
                unverified.add(key)
                continue
            sc = candidate_scores.get(key)
            if sc is None:
                unverified.add(key)
                continue
            fg_comparable = math.isfinite(sc.fg2) and math.isfinite(ref_d_star.fg2)
            rte_comparable = math.isfinite(sc.rte) and math.isfinite(ref_d_star.rte)
            if not fg_comparable and not rte_comparable:
                unverified.add(key)
                continue
            any_cat_comparable = True
            fg_ok = fg_comparable and sc.fg2 >= ref_d_star.fg2 - corrob_fg_margin
            rte_ok = rte_comparable and sc.rte >= ref_d_star.rte - corrob_rte_margin
            if fg_ok or rte_ok:
                corroborated.add(key)
            else:
                uncorroborated.add(key)
        corroboration_used = any_cat_comparable
        corroboration_fallback = not any_cat_comparable

    if top1_key in corroborated:
        top1_cat_state: CatalogMatchState | None = "confirmed"
    elif top1_key in unverified:
        top1_cat_state = "unverified"
    elif top1_key in uncorroborated:
        top1_cat_state = "contradicted"
    else:
        top1_cat_state = None

    total_mass = float(sum(zipf_weights.values()))
    corrob_mass = float(sum(zipf_weights[k] for k in corroborated))
    rho_novel_cat = float(np.clip(1.0 - corrob_mass / total_mass, 0.0, 1.0)) if total_mass > 0.0 else 0.0

    return UnfilteredBeamStats(
        rho_novel_cat=rho_novel_cat,
        top1_in_cat=(top1_cat_state == "confirmed"),
        top1_cat_state=top1_cat_state,
        top1_key=top1_key,
        unfiltered_keys=unfiltered_keys,
        wr1_keys=wr1_keys,
        fp4_keys=fp4_keys,
        member_share=member_share,
        zipf_weights=zipf_weights,
        corroborated_cat_keys=frozenset(corroborated),
        unverified_cat_keys=frozenset(unverified),
        uncorroborated_cat_keys=frozenset(uncorroborated),
        corroboration_used=corroboration_used,
        corroboration_fallback=corroboration_fallback,
        total_zipf_mass=total_mass,
    )


def beam_pubchem_rescue(
    unfiltered_keys: Sequence[str],
    pubchem_window_keys: AbstractSet[str] | Mapping[str, Any],
) -> tuple[str, ...]:
    """O(1) hash rescue (`< 5 ms`) of exact `beam ∩ PubChem` catalog keys into Arm R, preserving beam order.

    Strictly admits ONLY keys present in `pubchem_window_keys` (zero novel written structures).
    """
    if not unfiltered_keys or not pubchem_window_keys:
        return ()
    rescued: list[str] = []
    seen: set[str] = set()
    for key in unfiltered_keys:
        if key in pubchem_window_keys and key not in seen:
            seen.add(key)
            rescued.append(key)
    return tuple(rescued)


def compute_pc_rte_fg_tan(arm_r_candidates: Sequence[ArmCandidate]) -> float:
    """Morgan-2 Tanimoto between Arm R's top-RTE candidate and top-FG2 candidate (`math.nan` if unavailable)."""
    rte_cands = [c for c in arm_r_candidates if math.isfinite(c.rte)]
    fg_cands = [c for c in arm_r_candidates if math.isfinite(c.fg2)]
    if not rte_cands or not fg_cands:
        return math.nan
    best_rte = max(rte_cands, key=lambda c: c.rte)
    best_fg = max(fg_cands, key=lambda c: c.fg2)
    if best_rte.key == best_fg.key:
        return 1.0
    return morgan2_tanimoto(best_rte.smiles, best_fg.smiles)


def non_destructive_cluster_defer(
    candidates: Sequence[_T],
    *,
    threshold: float = DEFAULT_DEFER_THRESHOLD,
    max_per_cluster: int = DEFAULT_DEFER_MAX_PER_CLUSTER,
    limit: int | None = None,
    smiles_of: Callable[[_T], str] | None = None,
) -> list[_T]:
    """Non-destructive Morgan-2 cluster deferral (`max_per_cluster=2` at `Tan >= 0.80` default).

    Keeps the first `max_per_cluster` members of each greedy Morgan-2 cluster (`Tan >= threshold` to a cluster's
    seed) in primary order and **defers** excess near-duplicates to the tail in their original relative order
    instead of dropping them. Use limit to request the exact prefix only.
    """
    if max_per_cluster < 1:
        raise ValueError(f"max_per_cluster must be >= 1, got {max_per_cluster}")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
    if limit is not None and limit <= 0:
        return []
    if len(candidates) <= 1:
        return list(candidates)

    get_smiles = smiles_of if smiles_of is not None else (lambda item: item.smiles)
    primary: list[_T] = []
    deferred: list[_T] = []
    cluster_reps: list[DataStructs.ExplicitBitVect] = []
    cluster_counts: list[int] = []

    for candidate in candidates:
        # Primary entries only append. Once full, neither new clusters nor
        # deferred entries can change the requested prefix.
        if limit is not None and len(primary) >= limit:
            return primary
        fp = morgan2_fingerprint(get_smiles(candidate))
        if fp is None:
            primary.append(candidate)
            continue
        if not cluster_reps:
            cluster_reps.append(fp)
            cluster_counts.append(1)
            primary.append(candidate)
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, cluster_reps)
        best_idx = 0
        best_sim = sims[0]
        for idx in range(1, len(sims)):
            if sims[idx] > best_sim:
                best_sim = sims[idx]
                best_idx = idx
        if best_sim >= threshold:
            if cluster_counts[best_idx] < max_per_cluster:
                cluster_counts[best_idx] += 1
                primary.append(candidate)
            else:
                deferred.append(candidate)
        else:
            cluster_reps.append(fp)
            cluster_counts.append(1)
            primary.append(candidate)

    return [*primary, *deferred][:limit]


def rank_arm_d_candidates(
    candidates: Sequence[ArmCandidate],
    *,
    exclude_keys: AbstractSet[str] = frozenset(),
    top_n: int = 30,
    defer_threshold: float = DEFAULT_DEFER_THRESHOLD,
    defer_max_per_cluster: int = DEFAULT_DEFER_MAX_PER_CLUSTER,
    min_axis_coverage: float = 0.50,
) -> list[ArmCandidate]:
    """Order novel Arm-D candidates by untouched orthogonal consensus (`fg2`, `rte`, `dec_net`) + Zipf prior,
    then apply non-destructive Morgan-2 cluster deferral (`max-2@0.80`) and slice to `top_n`.

    An axis enters consensus only when at least `min_axis_coverage` of candidates have finite values on it;
    missing entries on an active axis contribute neutral `0.0` z-score so unscored candidates never outrank
    spectrally corroborated winners.
    """
    dedup: list[ArmCandidate] = []
    seen: set[str] = set()
    for c in candidates:
        if not c.key or c.key in exclude_keys or c.key in seen:
            continue
        seen.add(c.key)
        dedup.append(c)
    if not dedup:
        return []

    n = len(dedup)
    consensus = np.zeros(n, dtype=np.float64)
    total_weight = 0.0

    def _add_z(values: np.ndarray, weight: float = 1.0) -> None:
        nonlocal total_weight
        finite = np.isfinite(values)
        n_fin = int(finite.sum())
        if n_fin < 2 or (n_fin / n) < min_axis_coverage:
            return
        vals = values[finite]
        sd = float(vals.std())
        if sd <= 1e-9:
            return
        z = (vals - float(vals.mean())) / sd
        consensus[finite] += weight * z
        total_weight += weight

    fg_arr = np.asarray([c.fg2 for c in dedup], dtype=np.float64)
    rte_arr = np.asarray([c.rte for c in dedup], dtype=np.float64)
    dec_arr = np.asarray([c.dec_net for c in dedup], dtype=np.float64)
    zipf_arr = np.asarray(
        [math.log(c.zipf_weight) if c.zipf_weight > 0.0 and math.isfinite(c.zipf_weight) else math.nan for c in dedup],
        dtype=np.float64,
    )
    share_arr = np.asarray([c.member_share for c in dedup], dtype=np.float64)

    _add_z(fg_arr, 1.0)
    _add_z(rte_arr, 1.0)
    _add_z(dec_arr, 1.0)
    _add_z(zipf_arr, 1.0)
    _add_z(share_arr, 0.5)

    final_scores = (
        consensus / total_weight if total_weight > 0.0 else np.asarray([c.score for c in dedup], dtype=np.float64)
    )
    scored = [
        ArmCandidate(
            key=c.key,
            smiles=c.smiles,
            arm="D",
            score=float(final_scores[i]),
            fg2=c.fg2,
            rte=c.rte,
            dec_net=c.dec_net,
            fp4_score=c.fp4_score,
            library_score=c.library_score,
            in_wr1=c.in_wr1,
            in_fp4=c.in_fp4,
            member_share=c.member_share,
            zipf_weight=c.zipf_weight,
            source=c.source or "written",
        )
        for i, c in enumerate(dedup)
    ]
    scored.sort(key=lambda c: (-c.score, -c.zipf_weight, c.key))
    deferred = non_destructive_cluster_defer(
        scored,
        threshold=defer_threshold,
        max_per_cluster=defer_max_per_cluster,
    )
    return deferred[:top_n]


def _is_echo_free_writer_name(name: str) -> bool:
    """True for echo-free (non-analog-conditioned) writer releases grouped into the `fp4` beam."""
    lower = name.lower()
    return "fp4" in lower or "rtrd2z" in lower or "adduct10" in lower


def split_writer_member_beams(
    member_names: Sequence[str],
    member_entries: Sequence[Sequence[BeamEntry]],
    unfiltered_entries: Sequence[BeamEntry] = (),
) -> tuple[tuple[BeamEntry, ...], tuple[BeamEntry, ...]]:
    """Split per-member writer beam sequences into `(wr1_beam, fp4_beam)` by member release name."""
    if not member_entries:
        if len(member_names) == 1 and _is_echo_free_writer_name(member_names[0]):
            return (), tuple(unfiltered_entries)
        return tuple(unfiltered_entries), ()
    if len(member_entries) == 1:
        if len(member_names) == 1 and _is_echo_free_writer_name(member_names[0]):
            return (), tuple(member_entries[0])
        return tuple(member_entries[0]), ()
    if len(member_entries) == 2:
        if (
            len(member_names) == 2
            and _is_echo_free_writer_name(member_names[0])
            and not _is_echo_free_writer_name(member_names[1])
        ):
            return tuple(member_entries[1]), tuple(member_entries[0])
        return tuple(member_entries[0]), tuple(member_entries[1])
    wr1: list[BeamEntry] = []
    fp4: list[BeamEntry] = []
    for idx, entries in enumerate(member_entries):
        name = member_names[idx] if idx < len(member_names) else ""
        if _is_echo_free_writer_name(name):
            fp4.extend(entries)
        else:
            wr1.extend(entries)
    if not fp4:
        return tuple(member_entries[0]), tuple(e for entries in member_entries[1:] for e in entries)
    return tuple(wr1), tuple(fp4)


def max_cbw_tanimoto(smiles: str, cbw_seeds: Sequence[CbwSeed]) -> float | None:
    """Maximum Morgan-2 Tanimoto similarity between `smiles` and `cbw_seeds`, or None if unreadable / no seeds."""
    if not cbw_seeds or not smiles:
        return None
    best: float | None = None
    for seed in cbw_seeds:
        tan = morgan2_tanimoto(smiles, seed.smiles)
        if math.isfinite(tan) and (best is None or tan > best):
            best = tan
    return best


def is_cbw_echo_knockoff(
    d_star: ArmCandidate,
    cbw_seeds: Sequence[CbwSeed],
    *,
    tanimoto_threshold: float = DEFAULT_CBW_ECHO_TAN,
) -> bool:
    """True iff `d_star` is a `wr1`-only knockoff (`in_wr1 and not in_fp4`) with Morgan-2 `Tan >= 0.85` to a CBW
    seed that loses to that seed on echo-free `ws-fp4`."""
    if not cbw_seeds:
        return False
    if not (d_star.in_wr1 and not d_star.in_fp4):
        return False
    d_fp4 = d_star.effective_fp4_score
    for seed in cbw_seeds:
        tan = morgan2_tanimoto(d_star.smiles, seed.smiles)
        if not math.isfinite(tan) or tan < tanimoto_threshold:
            continue
        if math.isfinite(seed.fp4_score) and (not math.isfinite(d_fp4) or d_fp4 < seed.fp4_score):
            return True
    return False


class StrictOrthogonalFalsificationGate(FrozenModel):
    """Strict 3-auditor falsification gate required to unlock Tier-2 Top-3 promotion for Arm D.

    Passes iff ALL hold:
      1. `max_lib < 0.70`
      2. `d_star.fg2 - max_R(fg2) > 0.03`
      3. `d_star.rte - max_R(rte) > 0.0`
      4. `d_star.dec_net - r_star.dec_net > 0.50`
      5. `not is_cbw_echo_knockoff(d_star, cbw_seeds)`
    """

    max_lib_threshold: float = DEFAULT_FALSIFY_MAX_LIB
    min_delta_fg: float = DEFAULT_FALSIFY_DELTA_FG
    min_delta_rte: float = DEFAULT_FALSIFY_DELTA_RTE
    min_delta_dec_net: float = DEFAULT_FALSIFY_DELTA_DEC_NET
    cbw_echo_tanimoto: float = DEFAULT_CBW_ECHO_TAN
    max_r_scope: MaxRScope = "top50"

    @classmethod
    def from_config(cls, config: DualArmStageAConfig) -> Self:
        return cls(
            max_lib_threshold=config.tier0_max_lib,
            min_delta_fg=config.falsification_fg_margin,
            min_delta_rte=config.falsification_rte_margin,
            min_delta_dec_net=config.falsification_dec_margin,
            max_r_scope=config.falsification_max_r_scope,
        )

    def evaluate_falsification(
        self,
        d_star: ArmCandidate | None,
        arm_r_candidates: Sequence[ArmCandidate],
        max_lib: float,
        *,
        cbw_seeds: Sequence[CbwSeed] = (),
    ) -> FalsificationVerdict:
        mlib = float(max_lib) if math.isfinite(max_lib) else 0.0
        if d_star is None:
            return FalsificationVerdict(
                passed=False,
                delta_fg=math.nan,
                delta_rte=math.nan,
                delta_dec_net=math.nan,
                is_cbw_echo=False,
                max_lib=mlib,
                reason="no_arm_d_candidate",
            )
        if not arm_r_candidates:
            return FalsificationVerdict(
                passed=False,
                delta_fg=math.nan,
                delta_rte=math.nan,
                delta_dec_net=math.nan,
                is_cbw_echo=False,
                max_lib=mlib,
                reason="empty_arm_r",
            )

        r_star = arm_r_candidates[0]
        r_scope = arm_r_candidates[:5] if self.max_r_scope == "top5" else arm_r_candidates[:50]
        r_fg_vals = [c.fg2 for c in r_scope if math.isfinite(c.fg2)]
        r_rte_vals = [c.rte for c in r_scope if math.isfinite(c.rte)]

        delta_fg = (d_star.fg2 - max(r_fg_vals)) if (math.isfinite(d_star.fg2) and r_fg_vals) else math.nan
        delta_rte = (d_star.rte - max(r_rte_vals)) if (math.isfinite(d_star.rte) and r_rte_vals) else math.nan
        delta_dec_net = (
            (d_star.dec_net - r_star.dec_net)
            if (math.isfinite(d_star.dec_net) and math.isfinite(r_star.dec_net))
            else math.nan
        )
        cbw_echo = is_cbw_echo_knockoff(d_star, cbw_seeds, tanimoto_threshold=self.cbw_echo_tanimoto)

        reasons: list[str] = []
        if mlib >= self.max_lib_threshold:
            reasons.append(f"max_lib={mlib:.3f}>={self.max_lib_threshold:.2f}")
        if not (math.isfinite(delta_fg) and delta_fg > self.min_delta_fg):
            reasons.append(f"delta_fg={delta_fg:.4f}<={self.min_delta_fg:.2f}")
        if not (math.isfinite(delta_rte) and delta_rte > self.min_delta_rte):
            reasons.append(f"delta_rte={delta_rte:.4f}<={self.min_delta_rte:.2f}")
        if not (math.isfinite(delta_dec_net) and delta_dec_net > self.min_delta_dec_net):
            reasons.append(f"delta_dec_net={delta_dec_net:.4f}<={self.min_delta_dec_net:.2f}")
        if cbw_echo:
            reasons.append("cbw_echo_knockoff")

        passed = not reasons
        return FalsificationVerdict(
            passed=passed,
            delta_fg=float(delta_fg),
            delta_rte=float(delta_rte),
            delta_dec_net=float(delta_dec_net),
            is_cbw_echo=cbw_echo,
            max_lib=mlib,
            reason="passed" if passed else "; ".join(reasons),
        )


def _deduplicate_candidates(
    candidates: Sequence[ArmCandidate], *, exclude_keys: AbstractSet[str] = frozenset()
) -> list[ArmCandidate]:
    out: list[ArmCandidate] = []
    seen: set[str] = set(exclude_keys)
    for c in candidates:
        if not c.key or c.key in seen:
            continue
        seen.add(c.key)
        out.append(c)
    return out


def _pick_diverse_pair(
    candidates: Sequence[ArmCandidate], count: int, *, threshold: float = DEFAULT_DEFER_THRESHOLD
) -> list[ArmCandidate]:
    """Pick up to `count` Arm-D candidates preferring distinct Morgan-2 scaffolds (`Tan < threshold`), falling back
    to primary order if fewer distinct clusters exist."""
    if count <= 0 or not candidates:
        return []
    chosen: list[ArmCandidate] = []
    chosen_fps: list[DataStructs.ExplicitBitVect] = []
    skipped: list[ArmCandidate] = []

    for c in candidates:
        if len(chosen) >= count:
            break
        fp = morgan2_fingerprint(c.smiles)
        if fp is None or not chosen_fps:
            chosen.append(c)
            if fp is not None:
                chosen_fps.append(fp)
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, chosen_fps)
        if max(sims) < threshold:
            chosen.append(c)
            chosen_fps.append(fp)
        else:
            skipped.append(c)

    if len(chosen) < count:
        chosen.extend(skipped[: count - len(chosen)])
    return chosen[:count]


def _interleave_tail(
    arm_r_tail: Sequence[ArmCandidate],
    arm_d_tail: Sequence[ArmCandidate],
    *,
    slots: int,
    k_d: int,
) -> list[ArmCandidate]:
    """Interleave up to `k_d` Arm-D seats evenly across `slots` tail positions using exact Bresenham spacing
    `idx_j = (j * slots) // k_d - 1` (`j = 1..k_d`), shifting unpinned Arm-R tail without evicting any head pins.

    If either arm runs out before filling all `slots`, remaining slots backfill cleanly from the other arm.
    """
    if slots <= 0:
        return []
    effective_k_d = max(0, min(k_d, slots))
    d_slot_indices = (
        frozenset((j * slots) // effective_k_d - 1 for j in range(1, effective_k_d + 1))
        if effective_k_d > 0
        else frozenset()
    )
    out: list[ArmCandidate] = []
    r_idx = 0
    d_idx = 0
    for slot in range(slots):
        prefer_d = slot in d_slot_indices
        if prefer_d:
            if d_idx < len(arm_d_tail):
                out.append(arm_d_tail[d_idx])
                d_idx += 1
            elif r_idx < len(arm_r_tail):
                out.append(arm_r_tail[r_idx])
                r_idx += 1
        else:
            if r_idx < len(arm_r_tail):
                out.append(arm_r_tail[r_idx])
                r_idx += 1
            elif d_idx < len(arm_d_tail):
                out.append(arm_d_tail[d_idx])
                d_idx += 1
    return out


class StageADualArmFuser(FrozenModel):
    """3-Tier Analytical Shield fusing pure Arm R (catalog/edit Top-50) and novel Arm D (written Top-30)."""

    top_k: int = DEFAULT_TOP_K
    tier0_gv5_threshold: float = DEFAULT_TIER0_GV5_THRESHOLD
    tier0_max_lib_threshold: float = DEFAULT_TIER0_MAX_LIB_THRESHOLD
    tier0_max_d_seats: int = DEFAULT_TIER0_MAX_D_SEATS
    tier0_protected_head: int = DEFAULT_TIER0_PROTECTED_HEAD
    tier1_pin_r: int = DEFAULT_TIER1_PIN_R
    tier1_k_d_by_snov: tuple[int, int, int, int] = DEFAULT_TIER1_K_D_BY_SNOV
    snov_rho_threshold: float = DEFAULT_SNOV_RHO_THRESHOLD
    snov_pc_tan_threshold: float = DEFAULT_SNOV_PC_TAN_THRESHOLD
    snov_delta_fg_threshold: float = DEFAULT_SNOV_DELTA_FG_THRESHOLD
    tier2_top_d_slots: int = DEFAULT_TIER2_TOP_D_SLOTS
    tier2_insurance_r: int = DEFAULT_TIER2_INSURANCE_R
    tier2_tail_d_seats: int = DEFAULT_TIER2_TAIL_D_SEATS
    apply_arm_d_deferral: bool = True
    defer_threshold: float = DEFAULT_DEFER_THRESHOLD
    defer_max_per_cluster: int = DEFAULT_DEFER_MAX_PER_CLUSTER

    @classmethod
    def from_config(cls, config: DualArmStageAConfig) -> Self:
        return cls(
            tier0_gv5_threshold=config.tier0_g_v5,
            tier0_max_lib_threshold=config.tier0_max_lib,
            tier0_max_d_seats=config.tier0_tail_cap,
            defer_threshold=config.defer_threshold,
            defer_max_per_cluster=config.defer_max_per_cluster,
        )

    def compute_s_nov(
        self,
        signals: StageAQuerySignals,
        arm_r_clean: Sequence[ArmCandidate],
        arm_d_clean: Sequence[ArmCandidate],
    ) -> tuple[int, tuple[int, int, int]]:
        """Compute 3-bit novelty score `s_nov ∈ {0, 1, 2, 3}`."""
        bit_rho = int(math.isfinite(signals.rho_novel_cat) and signals.rho_novel_cat > self.snov_rho_threshold)
        bit_tan = int(math.isfinite(signals.pc_rte_fg_tan) and signals.pc_rte_fg_tan < self.snov_pc_tan_threshold)

        delta_fg_r_star = signals.delta_fg_vs_r_star
        if not math.isfinite(delta_fg_r_star) and arm_r_clean and arm_d_clean:
            d0_fg, r0_fg = arm_d_clean[0].fg2, arm_r_clean[0].fg2
            if math.isfinite(d0_fg) and math.isfinite(r0_fg):
                delta_fg_r_star = d0_fg - r0_fg
        bit_dfg = int(math.isfinite(delta_fg_r_star) and delta_fg_r_star > self.snov_delta_fg_threshold)
        return bit_rho + bit_tan + bit_dfg, (bit_rho, bit_tan, bit_dfg)

    def fuse(
        self,
        arm_r_ranked: Sequence[ArmCandidate],
        arm_d_ranked: Sequence[ArmCandidate],
        query_signals: StageAQuerySignals,
    ) -> StageAFusionResult:
        """Fuse pure Arm R and novel Arm D into a deduplicated Top-K ranking under the 3-Tier Analytical Shield."""
        arm_r = _deduplicate_candidates(arm_r_ranked)
        arm_r_keys = frozenset(c.key for c in arm_r)
        arm_d = _deduplicate_candidates(arm_d_ranked, exclude_keys=arm_r_keys)
        if self.apply_arm_d_deferral and len(arm_d) > 1:
            arm_d = non_destructive_cluster_defer(
                arm_d,
                threshold=self.defer_threshold,
                max_per_cluster=self.defer_max_per_cluster,
            )

        g_v5 = float(query_signals.g_v5) if math.isfinite(query_signals.g_v5) else 0.0
        max_lib = float(query_signals.max_lib) if math.isfinite(query_signals.max_lib) else 0.0
        s_nov, s_nov_bits = self.compute_s_nov(query_signals, arm_r, arm_d)
        verdict = query_signals.falsification_verdict

        tier0_triggers: list[str] = []
        if g_v5 >= self.tier0_gv5_threshold:
            tier0_triggers.append(f"g_v5={g_v5:.3f}>={self.tier0_gv5_threshold:.2f}")
        if max_lib >= self.tier0_max_lib_threshold:
            tier0_triggers.append(f"max_lib={max_lib:.3f}>={self.tier0_max_lib_threshold:.2f}")
        if query_signals.top1_in_cat:
            tier0_triggers.append("top1_in_cat")

        if tier0_triggers:
            tier: Literal[0, 1, 2] = 0
            tier_reason = "tier0:" + ",".join(tier0_triggers)
            if not arm_r:
                # Defensive fallback if catalog is literally empty: return up to top_k Arm D rather than empty list.
                final = list(arm_d[: self.top_k])
                k_d_budget = len(final)
            else:
                max_tail_d = min(self.tier0_max_d_seats, max(0, self.top_k - self.tier0_protected_head))
                chosen_d = _pick_diverse_pair(arm_d, max_tail_d, threshold=self.defer_threshold)
                if len(arm_r) >= self.tier0_protected_head:
                    r_take = min(len(arm_r), self.top_k - len(chosen_d))
                    final = [*arm_r[:r_take], *chosen_d]
                    if len(final) < self.top_k and r_take < len(arm_r):
                        final.extend(arm_r[r_take : r_take + (self.top_k - len(final))])
                else:
                    # Arm R has fewer than 20 candidates total: keep all Arm R first, append <= max_tail_d Arm D.
                    final = [*arm_r, *chosen_d[: max(0, self.top_k - len(arm_r))]]
                final = final[: self.top_k]
                k_d_budget = len(chosen_d)
        elif verdict.passed and arm_d:
            tier = 2
            tier_reason = "tier2:falsification_passed"
            n_top_d = min(self.tier2_top_d_slots, len(arm_d))
            n_ins_r = min(self.tier2_insurance_r, len(arm_r))
            head = [*arm_d[:n_top_d], *arm_r[:n_ins_r]]
            r_rem = arm_r[n_ins_r:]
            d_rem = arm_d[n_top_d:]
            # Ensure Top-5 stays packed if either head slice was short.
            top5_target = min(5, self.top_k)
            r_used_extra = 0
            d_used_extra = 0
            while len(head) < top5_target:
                if r_used_extra < len(r_rem):
                    head.append(r_rem[r_used_extra])
                    r_used_extra += 1
                elif d_used_extra < len(d_rem):
                    head.append(d_rem[d_used_extra])
                    d_used_extra += 1
                else:
                    break
            tail_slots = max(0, self.top_k - len(head))
            tail = _interleave_tail(
                r_rem[r_used_extra:],
                d_rem[d_used_extra:],
                slots=tail_slots,
                k_d=self.tier2_tail_d_seats,
            )
            final = [*head, *tail][: self.top_k]
            k_d_budget = n_top_d + self.tier2_tail_d_seats
        else:
            tier = 1
            tier_reason = f"tier1:s_nov={s_nov}"
            k_d = self.tier1_k_d_by_snov[min(max(s_nov, 0), len(self.tier1_k_d_by_snov) - 1)]
            pin_r = arm_r[: self.tier1_pin_r]
            tail_slots = max(0, self.top_k - len(pin_r))
            if len(pin_r) < self.tier1_pin_r:
                # Catalog has < 5 candidates total: put all Arm R first, then fill with Arm D.
                tail = list(arm_d[:tail_slots])
            else:
                tail = _interleave_tail(arm_r[self.tier1_pin_r :], arm_d, slots=tail_slots, k_d=k_d)
            final = [*pin_r, *tail][: self.top_k]
            k_d_budget = k_d

        d_keys = frozenset(c.key for c in arm_d)
        arm_d_in_top5 = sum(1 for c in final[:5] if c.key in d_keys)
        arm_d_in_top20 = sum(1 for c in final[:20] if c.key in d_keys)
        arm_d_in_top25 = sum(1 for c in final[:25] if c.key in d_keys)

        return StageAFusionResult(
            candidates=tuple(final),
            tier=tier,
            tier_reason=tier_reason,
            s_nov=s_nov,
            s_nov_bits=s_nov_bits,
            k_d_budget=k_d_budget,
            arm_d_in_top5=arm_d_in_top5,
            arm_d_in_top20=arm_d_in_top20,
            arm_d_in_top25=arm_d_in_top25,
            falsification=verdict,
        )


def check_visible_decoy_flooding(
    candidate_rankings: Mapping[str, Sequence[str]],
    baseline_rankings: Mapping[str, Sequence[str]],
    *,
    max_top5: float = DEFAULT_FLOODING_MAX_TOP5,
    max_top25: float = DEFAULT_FLOODING_MAX_TOP25,
    sample_rankings: Mapping[str, Sequence[str]] | None = None,
    key_fn: Callable[[str], str | None] | None = None,
) -> DecoyFloodingReport:
    """Automated visible-24 decoy-flooding guard (`S108` invariant) for `submit check`.

    Compares `candidate_rankings` against `baseline_rankings` over genuinely ranked visible molecules:
      - `mean_new_top5`: mean entries in `cand[:5]` absent from `base[:5]` (limit `<= max_top5`, default `0.25`)
      - `mean_new_top25`: mean entries in `cand[:25]` absent from `base[:25]` (limit `<= max_top25`, default `3.0`)
    Catches `S108` vs `S105` (`1.79/5`, `14.38/25` -> FAIL) and passes `S107` vs `S106` (`0.00/5`, `0.25/25` -> PASS).
    """
    common = sorted(set(candidate_rankings) & set(baseline_rankings))
    if sample_rankings is not None:
        common = [
            mol_id
            for mol_id in common
            if list(candidate_rankings[mol_id]) != list(sample_rankings.get(mol_id, ()))
            and list(baseline_rankings[mol_id]) != list(sample_rankings.get(mol_id, ()))
        ]
    if not common:
        raise ValueError("no common ranked molecules between candidate_rankings and baseline_rankings")

    def _to_keys(smiles_seq: Sequence[str], depth: int) -> list[str]:
        sliced = smiles_seq[:depth]
        if key_fn is None:
            return list(sliced)
        out: list[str] = []
        for s in sliced:
            k = key_fn(s)
            out.append(k if k is not None else s)
        return out

    new_top5_counts: list[int] = []
    new_top5_out25_counts: list[int] = []
    new_top25_counts: list[int] = []
    leader_changes = 0

    for mol_id in common:
        c5 = _to_keys(candidate_rankings[mol_id], 5)
        c25 = _to_keys(candidate_rankings[mol_id], 25)
        b5_set = set(_to_keys(baseline_rankings[mol_id], 5))
        b25_set = set(_to_keys(baseline_rankings[mol_id], 25))

        new_top5_counts.append(sum(1 for k in c5 if k not in b5_set))
        new_top5_out25_counts.append(sum(1 for k in c5 if k not in b25_set))
        new_top25_counts.append(sum(1 for k in c25 if k not in b25_set))
        c_lead = c5[0] if c5 else None
        b_lead_list = _to_keys(baseline_rankings[mol_id], 1)
        b_lead = b_lead_list[0] if b_lead_list else None
        if c_lead != b_lead:
            leader_changes += 1

    n = len(common)
    mean_top5 = sum(new_top5_counts) / n
    mean_top5_out25 = sum(new_top5_out25_counts) / n
    mean_top25 = sum(new_top25_counts) / n

    failures: list[str] = []
    if mean_top5 > max_top5:
        failures.append(f"visible decoy flooding in Top-5: {mean_top5:.2f}/5 > {max_top5:.2f}")
    if mean_top25 > max_top25:
        failures.append(f"visible decoy flooding in Top-25: {mean_top25:.2f}/25 > {max_top25:.2f}")

    passed = not failures
    status = "PASS" if passed else "FAIL"
    summary_line = (
        f"visible decoy check ({n} mols): new Top-5 {mean_top5:.2f}/5 (limit {max_top5:.2f}, "
        f"outside base-25 {mean_top5_out25:.2f}/5), new Top-25 {mean_top25:.2f}/25 (limit {max_top25:.2f}), "
        f"leaders changed {leader_changes}/{n} [{status}]"
    )
    return DecoyFloodingReport(
        passed=passed,
        molecules=n,
        mean_new_top5=mean_top5,
        mean_new_top5_outside_base25=mean_top5_out25,
        mean_new_top25=mean_top25,
        max_new_top5=max(new_top5_counts),
        max_new_top25=max(new_top25_counts),
        leader_changes=leader_changes,
        max_top5_limit=max_top5,
        max_top25_limit=max_top25,
        failures=tuple(failures),
        summary_line=summary_line,
    )
