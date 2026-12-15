
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from pydantic import model_validator
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.candidates.datamodels import PooledCandidate, PoolGroupName, ReferenceReadings
from src.candidates.peak_reader import PEAKS
from src.candidates.selector_rank_correction import (
    _formula_group_arrays,
    _group_flags,
    _group_primary,
    feature_columns_for,
    rank_features_for,
)
from src.candidates.set_reranker import NumpySetReranker, SerializedSetReranker
from src.candidates.wide_v4_features import (
    CROSS_MODAL_COLS,
    DOC_COLS,
    FG2_RTR_COLS,
    FORMULA_PHYSICS_COLS,
    LANDED_COLS,
    RR_FEATURE_COLS,
    WideV4ShortlistInputs,
    _formula_physics,
    _formula_z_and_lead,
    _group_lead_by_tags,
    _margin_to_best_other,
    _slate_z,
)
from src.common.datamodels import FrozenModel
from src.forward.datamodels import PeakEvidence

WIDE_V5_EVIDENCE_SET = "wide-v5"
WIDE_V5_SETS = frozenset((WIDE_V5_EVIDENCE_SET,))
WIDE_V5_SCHEMA_VERSION = 5

_V2_ALL_COLS = feature_columns_for("wide-v2")
_V2_COL_INDEX = {name: i for i, name in enumerate(_V2_ALL_COLS)}
_V2_ORDER_DEPENDENT_COLS = frozenset(("log_place", "within_group_log_place", "within_formula_log_place"))

# 44 strictly order-independent & doc-free base columns from `wide-v2`.
WIDE_V5_BASE_SPECTRAL_COLS: tuple[str, ...] = tuple(c for c in _V2_ALL_COLS if c not in _V2_ORDER_DEPENDENT_COLS)
_V2_BASE_SPECTRAL_INDICES = np.asarray([_V2_COL_INDEX[c] for c in WIDE_V5_BASE_SPECTRAL_COLS], dtype=np.int64)

# 11 strictly doc-free, positive-affine-invariant selector / PeakReader / spectral-place columns.
WIDE_V5_SPEC_SEL_COLS: tuple[str, ...] = (
    "spec_log_place",
    "spec_within_group_log_place",
    "spec_within_formula_log_place",
    "spec_sel_z",
    "spec_sel_gap_norm",
    "spec_sel_margin_norm",
    "spec_sel_formula_lead",
    "pr_z",
    "pr_gap_norm",
    "pr_margin_norm",
    "pr_formula_lead",
)

# 4 leak-free additions from the 7 `ReferenceReadings` fields dropped by `wide-v4`.
WIDE_V5_RR_SAFE_COLS: tuple[str, ...] = (
    "rr_library_covered",
    "rr_library_covered_gap",
    "rr_library_covered_margin",
    "rr_coverage",
)


WIDE_V5_RR_DIAGNOSTIC_COLS: tuple[str, ...] = (
    "rr_references_log",
    "rr_sources_log",
    "rr_library_energy",
    "rr_best",
    "rr_worst",
)

# 5 strictly scale-invariant writer beam provenance features (no raw `writer_keep_score`).
WIDE_V5_WRITER_COLS: tuple[str, ...] = (
    "in_written_beam",
    "in_written_beam_and_catalog",
    "writer_beam_inv_rank",
    "writer_keep_z",
    "writer_keep_gap_norm",
)

# 8 non-NP `AnalogMaxEvidence` features (`analog_np_max_*` strictly excluded per Probe 4).
WIDE_V5_ANALOG_MAX_COLS: tuple[str, ...] = (
    "analog_max_product",
    "analog_best_tanimoto",
    "analog_isomer_product",
    "analog_max_product_z",
    "analog_max_product_gap",
    "analog_max_product_margin",
    "analog_max_vs_mean_diff",
    "analog_isomer_product_gap",
)

# 4 mass-error-free guarded formula ranker posterior features.
WIDE_V5_FORMULA_RANKER_COLS: tuple[str, ...] = (
    "fr_prob_z",
    "fr_log_prob_gap",
    "fr_inv_rank",
    "fr_is_top1",
)

# 23 strictly positive-affine-invariant multi-scan echo-free judge features (`fp4_cd30` / `wc-refit1-v3`).
WIDE_V5_JUDGE_COLS: tuple[str, ...] = (
    "j_available",
    "j_score_z",
    "j_score_gap_norm",
    "j_score_group_lead_norm",
    "j_score_formula_z",
    "j_score_formula_lead_norm",
    "j_score_margin_norm",
    "j_net_z",
    "j_net_gap_norm",
    "j_net_group_lead_norm",
    "j_net_formula_z",
    "j_net_formula_lead_norm",
    "j_net_margin_norm",
    "j_net_per_heavy_z",
    "j_net_per_tok_z",
    "j_spec_min_z",
    "j_spec_min_formula_z",
    "j_spec_std_z",
    "j_spec_range_norm",
    "j_quad_agree_z",
    "j_quad_formula_z",
    "j_penta_agree_z",
    "j_penta_formula_z",
)

# 6 density-invariant shortlist structural neighborhood features (zero cluster counts, canonical tie-breaking).
WIDE_V5_STRUCT_6_COLS: tuple[str, ...] = (
    "nbr_spec_weighted_tan",
    "tan_to_spec_leader",
    "max_tan_other_group",
    "same_murcko_spec_lead",
    "cluster_local_fg_margin",
    "cluster_local_judge_margin",
)

# 1 spectral-corroboration query feature for the 2-regime library gate (`g_spec`).
WIDE_V5_GATE_COLS: tuple[str, ...] = ("leader_spec_margin_z",)

# 159 strictly true doc-free, order-invariant, positive-affine-invariant columns.
WIDE_V5_DOCFREE_COLS: tuple[str, ...] = (
    *WIDE_V5_BASE_SPECTRAL_COLS,
    *WIDE_V5_SPEC_SEL_COLS,
    *LANDED_COLS,
    *FORMULA_PHYSICS_COLS,
    *CROSS_MODAL_COLS,
    *RR_FEATURE_COLS,
    *WIDE_V5_RR_SAFE_COLS,
    *FG2_RTR_COLS,
    *WIDE_V5_WRITER_COLS,
    *WIDE_V5_ANALOG_MAX_COLS,
    *WIDE_V5_FORMULA_RANKER_COLS,
    *WIDE_V5_JUDGE_COLS,
    *WIDE_V5_STRUCT_6_COLS,
    *WIDE_V5_GATE_COLS,
)

# 11 doc-aware / PoolSelector-order columns included ONLY in `WIDE_V5_FULL_COLS` (banned from true doc-free members).
WIDE_V5_DOCAWARE_EXTRA_COLS: tuple[str, ...] = (
    "log_place",
    "within_group_log_place",
    "within_formula_log_place",
    "raw_sel_z",
    "raw_sel_gap_norm",
    "raw_sel_margin_norm",
    "raw_sel_formula_lead",
    "doc_rank_boost",
    *DOC_COLS,
)

WIDE_V5_FULL_COLS: tuple[str, ...] = (*WIDE_V5_DOCFREE_COLS, *WIDE_V5_DOCAWARE_EXTRA_COLS)
WIDE_V5_DOCFREE_COL_SET = frozenset(WIDE_V5_DOCFREE_COLS)
WIDE_V5_FULL_COL_SET = frozenset(WIDE_V5_FULL_COLS)
_V5_COL_INDEX = {name: i for i, name in enumerate(WIDE_V5_FULL_COLS)}
_V5_DOCFREE_INDICES = np.asarray([_V5_COL_INDEX[c] for c in WIDE_V5_DOCFREE_COLS], dtype=np.int64)

WideV5Anchor = Literal["none", "neg_spec_log_place", "neg_log_place"]
WideV5Objective = Literal["lambdarank", "listwise_mrr", "binary"]


class WideV5ShortlistInputs(WideV4ShortlistInputs):
    """Shortlist-aligned runtime inputs for `wide-v5`, extending `WideV4ShortlistInputs` with optional opt-in
    signals. All new fields default to safe values so absent signals stay `NaN` cleanly."""

    # 1-based writer beam rank (`<= 0` or `NaN` for candidates not in the written beam).
    writer_beam_rank: np.ndarray | None = None
    # Sequence-only writer keep score (NEVER include mass-error `formula_keep` terms!). Affine-normalized internally.
    writer_keep_score: np.ndarray | None = None
    # Calibrated formula posterior & 1-based formula rank from a verified MASS-ERROR-FREE formula ranker ONLY.
    formula_ranker_prob: np.ndarray | None = None
    formula_ranker_rank: np.ndarray | None = None
    # Hard anti-leak provenance gate: MUST be explicitly True when passing `formula_ranker_*` (`fr-f12x-v2` reads
    # precursor mass error and is rejected with `ValueError` when this flag is False).
    formula_ranker_is_mass_error_free: bool = False
    # Mask exact in-library self-matches (`analog_best_tanimoto >= self_analog_tanimoto_floor`) to `NaN` so they
    # cannot bypass the `ReferenceReadings` gate or create `-everything` decoy echo.
    mask_exact_self_analog: bool = True
    self_analog_tanimoto_floor: float = 0.9999
    # Optional multi-scan judge log-probabilities `(n_spectra, K)` & formula log-probs `(K,)` from
    # `DecoderStructureJudge.spectrum_log_probabilities` (sole echo-free `wc-refit1-v3`). When omitted, falls back
    # to `candidate.decoder_score` / `candidate.decoder_formula_score` (1-scan summary).
    judge_spec_scores: np.ndarray | None = None
    judge_formula_scores: np.ndarray | None = None
    judge_n_tokens: np.ndarray | None = None


class WideV5MemberSpec(FrozenModel):
    """One bagged LightGBM member inside a `wide-v5` composite."""

    name: str
    columns: tuple[str, ...]
    doc_free: bool = True
    anchor: WideV5Anchor = "none"
    model_texts: tuple[str, ...]

    @model_validator(mode="after")
    def _validate_member(self) -> WideV5MemberSpec:
        if not self.model_texts:
            raise ValueError(f"wide-v5 member {self.name!r} requires at least one LightGBM model_text")
        if not self.columns:
            raise ValueError(f"wide-v5 member {self.name!r} requires at least one feature column")
        unknown = [c for c in self.columns if c not in WIDE_V5_FULL_COL_SET]
        if unknown:
            raise ValueError(f"wide-v5 member {self.name!r} references unknown columns: {unknown[:5]}")
        if self.doc_free:
            leaked = [c for c in self.columns if c not in WIDE_V5_DOCFREE_COL_SET]
            if leaked:
                raise ValueError(
                    f"true doc-free wide-v5 member {self.name!r} cannot include doc-aware/selector-order columns: "
                    f"{leaked}"
                )
            if self.anchor == "neg_log_place":
                raise ValueError(
                    f"true doc-free wide-v5 member {self.name!r} cannot use PoolSelector anchor 'neg_log_place' "
                    f"(use 'none' or 'neg_spec_log_place')"
                )
        return self


class WideV5CompositeSpec(FrozenModel):
    """Self-contained JSON-serializable `wide-v5` 2-regime composite specification."""

    schema_version: int = WIDE_V5_SCHEMA_VERSION
    evidence_set: str = WIDE_V5_EVIDENCE_SET
    full_columns: tuple[str, ...] = WIDE_V5_FULL_COLS
    docfree_columns: tuple[str, ...] = WIDE_V5_DOCFREE_COLS
    members: tuple[WideV5MemberSpec, ...]
    weights_nolib: dict[str, float]
    weights_lib: dict[str, float]
    gate_lo: float = 0.55
    gate_hi: float = 0.80
    gate_few_atten: float = 0.5
    gate_lib_lo: float | None = None
    gate_lib_hi: float = 0.85
    gate_spec_floor: float | None = None
    gate_spec_lo: float = -0.5
    gate_spec_hi: float = 1.0
    set_reranker: SerializedSetReranker | None = None
    set_reranker_anchor: WideV5Anchor = "neg_spec_log_place"
    requires_analog_max: bool = False
    requires_formula_ranker: bool = False

    @model_validator(mode="after")
    def _validate_spec(self) -> WideV5CompositeSpec:
        if tuple(self.full_columns) != WIDE_V5_FULL_COLS:
            raise ValueError("wide-v5 composite full_columns mismatch")
        if tuple(self.docfree_columns) != WIDE_V5_DOCFREE_COLS:
            raise ValueError("wide-v5 composite docfree_columns mismatch")
        if not self.members:
            raise ValueError("wide-v5 composite requires at least one LightGBM member")
        names = [m.name for m in self.members]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate member names in wide-v5 composite: {names}")
        allowed = set(names)
        if self.set_reranker is not None:
            unknown_st = [c for c in self.set_reranker.columns if c not in WIDE_V5_FULL_COL_SET]
            if unknown_st:
                raise ValueError(f"wide-v5 set_reranker references unknown columns: {unknown_st[:5]}")
            allowed.add("F4_set_tx_anc")
        for label, weights in (("weights_nolib", self.weights_nolib), ("weights_lib", self.weights_lib)):
            if not weights:
                raise ValueError(f"wide-v5 {label} cannot be empty")
            unknown = sorted(set(weights) - allowed)
            if unknown:
                raise ValueError(f"wide-v5 {label} references unknown members: {unknown}")
        return self


def _affine_stats_v5(
    arr: np.ndarray, f_arrays: list[np.ndarray], *, with_margin: bool = False
) -> tuple[np.ndarray, ...]:
    """Strictly positive-affine-invariant per-molecule stats: `f(alpha * s + c) == f(s)` for all `alpha > 0, c in R`.
    Uses exact range (`ptp == 0.0`) rather than an absolute `std <= 1e-12` floor so tiny positive scales stay
    invariant."""
    n = len(arr)
    z = np.full(n, np.nan, dtype=np.float64)
    gap_n = np.full(n, np.nan, dtype=np.float64)
    marg_n = np.full(n, np.nan, dtype=np.float64)
    flead = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if not valid.any():
        return (z, gap_n, marg_n, flead) if with_margin else (z, gap_n, flead)
    v = arr[valid]
    ptp = float(v.max() - v.min())
    centered = v - float(v.mean())
    std = float(centered.std())
    if ptp == 0.0 or std == 0.0:
        z[valid] = 0.0
        gap_n[valid] = 0.0
        if with_margin:
            marg_n[valid] = 0.0
        flead[valid] = 0.0
        return (z, gap_n, marg_n, flead) if with_margin else (z, gap_n, flead)

    s_max = float(v.max())
    z[valid] = centered / std
    gap_n[valid] = (v - s_max) / std
    if with_margin:
        m_raw = _margin_to_best_other(arr)
        m_valid = np.isfinite(m_raw)
        marg_n[m_valid] = m_raw[m_valid] / std
    for places in f_arrays:
        known = places[valid[places]]
        if len(known):
            vals = arr[known]
            flead[known] = (vals - float(vals.max())) / std
    return (z, gap_n, marg_n, flead) if with_margin else (z, gap_n, flead)


def _canonical_tie_key(candidate: PooledCandidate) -> tuple[str, str]:
    return (candidate.structure_key, candidate.smiles)


_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=250_000)
def _cached_morgan_murcko_heavy(smiles: str) -> tuple[object | None, str, int]:
    """Fork-safe cached RDKit Morgan radius-2 2048-bit fingerprint, Bemis-Murcko SMILES, and heavy-atom count."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "", 0
    fp = _MORGAN_GEN.GetFingerprint(mol)
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        sc = ""
    return fp, sc, int(mol.GetNumHeavyAtoms())


def compute_shortlist_struct_6(
    smiles_list: Sequence[str],
    group_tags: Sequence[str],
    tie_keys: Sequence[tuple[str, str]],
    spec_consensus: np.ndarray,
    fg_z: np.ndarray,
    judge_net_z: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute the 6 density-invariant shortlist structural neighborhood features (`< 2 ms/mol`, zero cluster counts,
    canonical tie-breaking for `< 1e-12` permutation & doc-free invariance)."""
    k = len(smiles_list)
    nbr_w_tan = np.zeros(k, dtype=np.float64)
    tan_leader = np.zeros(k, dtype=np.float64)
    max_tan_other_grp = np.zeros(k, dtype=np.float64)
    same_murcko_lead = np.zeros(k, dtype=np.float64)
    cl_fg_margin = np.zeros(k, dtype=np.float64)
    cl_j_margin = np.zeros(k, dtype=np.float64)
    if k < 2:
        return {
            "nbr_spec_weighted_tan": nbr_w_tan,
            "tan_to_spec_leader": tan_leader,
            "max_tan_other_group": max_tan_other_grp,
            "same_murcko_spec_lead": same_murcko_lead,
            "cluster_local_fg_margin": cl_fg_margin,
            "cluster_local_judge_margin": cl_j_margin,
        }

    fps: list[object | None] = []
    murckos: list[str] = []
    for smi in smiles_list:
        if isinstance(smi, str) and smi:
            fp, sc_smi, _ = _cached_morgan_murcko_heavy(smi)
        else:
            fp, sc_smi = None, ""
        fps.append(fp)
        murckos.append(sc_smi)

    tan = np.eye(k, dtype=np.float64)
    valid_idx = [i for i, fp in enumerate(fps) if fp is not None]
    valid_fps = [fps[i] for i in valid_idx]
    nv = len(valid_idx)
    for a in range(nv):
        ia = valid_idx[a]
        if a + 1 < nv:
            sims = DataStructs.BulkTanimotoSimilarity(valid_fps[a], valid_fps[a + 1 :])
            for offset, sim in enumerate(sims, 1):
                ib = valid_idx[a + offset]
                tan[ia, ib] = sim
                tan[ib, ia] = sim

    sc = np.where(np.isfinite(spec_consensus), spec_consensus, -10.0)
    s_shift = 2.0 * (sc - float(sc.max()))
    w_all = np.exp(np.clip(s_shift, -50.0, 0.0))
    order_sc = sorted(range(k), key=lambda i: (-float(sc[i]), tie_keys[i]))
    top1, top2 = order_sc[0], order_sc[1]

    by_murcko: dict[str, list[int]] = {}
    for i, m in enumerate(murckos):
        if m:
            by_murcko.setdefault(m, []).append(i)
    for idxs in by_murcko.values():
        if len(idxs) >= 2:
            pos = np.asarray(idxs, dtype=np.int64)
            v = spec_consensus[pos]
            fin = np.isfinite(v)
            if fin.any():
                same_murcko_lead[pos[fin]] = v[fin] - float(v[fin].max())

    for i in range(k):
        mask_other = np.ones(k, dtype=bool)
        mask_other[i] = False
        mask_other &= tan[i] < 0.999
        if mask_other.any():
            wi = w_all[mask_other]
            ws = float(wi.sum())
            if ws > 1e-12:
                nbr_w_tan[i] = float(np.dot(wi, tan[i, mask_other]) / ws)

        tan_leader[i] = float(tan[i, top2 if i == top1 else top1])

        gi = group_tags[i]
        diff_g = [j for j in range(k) if j != i and group_tags[j] != gi]
        if diff_g:
            max_tan_other_grp[i] = float(np.max(tan[i, diff_g]))

        nbrs = [j for j in range(k) if j != i and tan[i, j] >= 0.60]
        if nbrs:
            if np.isfinite(fg_z[i]):
                n_fg = fg_z[nbrs]
                fin_n = n_fg[np.isfinite(n_fg)]
                if len(fin_n):
                    cl_fg_margin[i] = float(fg_z[i] - float(fin_n.max()))
            if np.isfinite(judge_net_z[i]):
                n_j = judge_net_z[nbrs]
                fin_n = n_j[np.isfinite(n_j)]
                if len(fin_n):
                    cl_j_margin[i] = float(judge_net_z[i] - float(fin_n.max()))

    return {
        "nbr_spec_weighted_tan": nbr_w_tan,
        "tan_to_spec_leader": tan_leader,
        "max_tan_other_group": max_tan_other_grp,
        "same_murcko_spec_lead": same_murcko_lead,
        "cluster_local_fg_margin": cl_fg_margin,
        "cluster_local_judge_margin": cl_j_margin,
    }


def _safe_affine_std(v: np.ndarray) -> float:
    fin = v[np.isfinite(v)]
    if len(fin) < 2:
        return 0.0
    if float(fin.max() - fin.min()) == 0.0:
        return 0.0
    return float((fin - float(fin.mean())).std())


def _mean_finite_arrays(*arrays: np.ndarray) -> np.ndarray:
    """Elementwise mean across finite entries of `arrays`, returning `NaN` where all inputs are non-finite."""
    stacked = np.column_stack(arrays)
    fin = np.isfinite(stacked)
    cnt = fin.sum(axis=1)
    tot = np.where(fin, stacked, 0.0).sum(axis=1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _judge_features_v5(
    candidates: Sequence[PooledCandidate],
    inputs: WideV5ShortlistInputs,
    f_arrays: list[np.ndarray],
    group_tags: Sequence[str],
    z_tw: np.ndarray,
    z_fp: np.ndarray,
    z_fg: np.ndarray,
    rtr_z: np.ndarray,
    fz_tw: np.ndarray,
    fz_fp: np.ndarray,
    fz_fg: np.ndarray,
    rtr_fz: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute the 23 strictly positive-affine-invariant multi-scan echo-free judge features."""
    k = len(candidates)
    out = {c: np.full(k, np.nan, dtype=np.float64) for c in WIDE_V5_JUDGE_COLS}
    if inputs.judge_spec_scores is not None:
        spec_mat = np.asarray(inputs.judge_spec_scores, dtype=np.float64)
        if spec_mat.ndim == 1:
            spec_mat = spec_mat[None, :]
        if spec_mat.shape[1] != k:
            raise ValueError(f"judge_spec_scores width {spec_mat.shape[1]} != shortlist length {k}")
        fin_any = np.isfinite(spec_mat).any(axis=0)
        sc = np.full(k, np.nan, dtype=np.float64)
        mn = np.full(k, np.nan, dtype=np.float64)
        mx = np.full(k, np.nan, dtype=np.float64)
        sd = np.full(k, np.nan, dtype=np.float64)
        if fin_any.any():
            for i in np.flatnonzero(fin_any):
                col = spec_mat[:, i]
                vals = col[np.isfinite(col)]
                sc[i] = float(vals.mean())
                mn[i] = float(vals.min())
                mx[i] = float(vals.max())
                sd[i] = float(vals.std()) if len(vals) > 1 else 0.0
    else:
        sc = np.asarray(
            [np.nan if c.decoder_score is None else float(c.decoder_score) for c in candidates],
            dtype=np.float64,
        )
        mn = sc.copy()
        mx = sc.copy()
        sd = np.where(np.isfinite(sc), 0.0, np.nan)

    if inputs.judge_formula_scores is not None:
        fs = _check_len(inputs.judge_formula_scores, k, "judge_formula_scores")
        assert fs is not None
    else:
        fs = np.asarray(
            [np.nan if c.decoder_formula_score is None else float(c.decoder_formula_score) for c in candidates],
            dtype=np.float64,
        )

    nh = np.asarray(
        [_cached_morgan_murcko_heavy(c.smiles)[2] if c.smiles else 0 for c in candidates],
        dtype=np.float64,
    )
    if inputs.judge_n_tokens is not None:
        nt = _check_len(inputs.judge_n_tokens, k, "judge_n_tokens")
        assert nt is not None
    else:
        nt = np.asarray([float(len(c.smiles)) if c.smiles else 0.0 for c in candidates], dtype=np.float64)

    out["j_available"] = np.isfinite(sc).astype(np.float64)
    net = sc - fs
    srange = mx - mn
    net_h = np.where(np.isfinite(net) & (nh > 0), net / np.maximum(nh, 1.0), np.nan)
    net_t = np.where(np.isfinite(net) & (nt > 0), net / np.maximum(nt, 1.0), np.nan)

    if np.isfinite(sc).any():
        sc_z, sc_gap, sc_marg, sc_fl = _affine_stats_v5(sc, f_arrays, with_margin=True)
        sc_sd = _safe_affine_std(sc)
        out["j_score_z"] = sc_z
        out["j_score_gap_norm"] = sc_gap
        out["j_score_margin_norm"] = sc_marg
        out["j_score_formula_lead_norm"] = sc_fl
        sc_fz, _ = _formula_z_and_lead(sc, f_arrays)
        out["j_score_formula_z"] = sc_fz
        gl_raw = _group_lead_by_tags(sc, group_tags)
        out["j_score_group_lead_norm"] = gl_raw / sc_sd if sc_sd > 0.0 else np.where(np.isfinite(gl_raw), 0.0, np.nan)
        out["j_spec_range_norm"] = srange / sc_sd if sc_sd > 0.0 else np.where(np.isfinite(srange), 0.0, np.nan)

    if np.isfinite(net).any():
        net_z, net_gap, net_marg, net_fl = _affine_stats_v5(net, f_arrays, with_margin=True)
        net_sd = _safe_affine_std(net)
        out["j_net_z"] = net_z
        out["j_net_gap_norm"] = net_gap
        out["j_net_margin_norm"] = net_marg
        out["j_net_formula_lead_norm"] = net_fl
        net_fz, _ = _formula_z_and_lead(net, f_arrays)
        out["j_net_formula_z"] = net_fz
        ngl_raw = _group_lead_by_tags(net, group_tags)
        out["j_net_group_lead_norm"] = ngl_raw / net_sd if net_sd > 0.0 else np.where(np.isfinite(ngl_raw), 0.0, np.nan)

    out["j_net_per_heavy_z"], _, _ = _affine_stats_v5(net_h, f_arrays, with_margin=False)
    out["j_net_per_tok_z"], _, _ = _affine_stats_v5(net_t, f_arrays, with_margin=False)
    if np.isfinite(mn).any():
        out["j_spec_min_z"], _, _ = _affine_stats_v5(mn, f_arrays, with_margin=False)
        out["j_spec_min_formula_z"], _ = _formula_z_and_lead(mn, f_arrays)
    out["j_spec_std_z"], _, _ = _affine_stats_v5(sd, f_arrays, with_margin=False)

    # Quad & penta consensus = mean of finite z-scores built strictly from the new judge (zero legacy r4-50!).
    out["j_quad_agree_z"] = _mean_finite_arrays(out["j_net_z"], z_fg, z_tw, z_fp)
    out["j_quad_formula_z"] = _mean_finite_arrays(out["j_net_formula_z"], fz_fg, fz_tw, fz_fp)
    out["j_penta_agree_z"] = _mean_finite_arrays(out["j_net_z"], z_fg, z_tw, z_fp, rtr_z)
    out["j_penta_formula_z"] = _mean_finite_arrays(out["j_net_formula_z"], fz_fg, fz_tw, fz_fp, rtr_fz)
    return out


def _spec_order_places(
    spec_sel: np.ndarray,
    candidates: Sequence[PooledCandidate],
    primary: np.ndarray,
    f_arrays: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly doc-free, permutation-invariant, positive-affine-invariant log-places ordered by
    `(-spec_sel, structure_key, smiles)`."""
    k = len(candidates)
    tie_keys = [_canonical_tie_key(c) for c in candidates]
    order = sorted(
        range(k),
        key=lambda i: (
            0 if math.isfinite(float(spec_sel[i])) else 1,
            -float(spec_sel[i]) if math.isfinite(float(spec_sel[i])) else 0.0,
            tie_keys[i],
        ),
    )
    rank_pos = np.empty(k, dtype=np.int64)
    for pos, idx in enumerate(order):
        rank_pos[idx] = pos
    spec_log_place = np.log(rank_pos.astype(np.float64) + 1.0)

    spec_wg_log_place = np.empty(k, dtype=np.float64)
    for group_id in np.unique(primary):
        members = sorted(np.flatnonzero(primary == group_id).tolist(), key=lambda i: int(rank_pos[i]))
        for pos, idx in enumerate(members):
            spec_wg_log_place[idx] = math.log(pos + 1.0)

    spec_wf_log_place = np.empty(k, dtype=np.float64)
    for places in f_arrays:
        members = sorted(places.tolist(), key=lambda i: int(rank_pos[i]))
        for pos, idx in enumerate(members):
            spec_wf_log_place[idx] = math.log(pos + 1.0)

    return spec_log_place, spec_wg_log_place, spec_wf_log_place


def _peak_evidence_features_canonical(
    peak_evidence: PeakEvidence | None,
    candidates: Sequence[PooledCandidate],
    f_arrays: list[np.ndarray],
) -> dict[str, np.ndarray]:
    """Top-16 `PeakEvidence` decomposition matching `wide-v4`, with canonical `(structure_key, smiles)` tie-breaking
    on `best1`/`best2` so input candidate permutation never changes feature values."""
    k = len(candidates)
    res = {
        "fg_pred_prec": np.full(k, np.nan, dtype=np.float64),
        "fg_meas_rec": np.full(k, np.nan, dtype=np.float64),
        "fg_idf_cosine": np.full(k, np.nan, dtype=np.float64),
        "fg_excl_gain": np.full(k, np.nan, dtype=np.float64),
        "fg_excl_loss": np.full(k, np.nan, dtype=np.float64),
        "fg_min_scan": np.full(k, np.nan, dtype=np.float64),
        "fg_scan_spread": np.full(k, np.nan, dtype=np.float64),
    }
    if peak_evidence is None or k == 0 or not peak_evidence.spectra:
        return res

    tie_keys = [_canonical_tie_key(c) for c in candidates]
    n_scans = len(peak_evidence.spectra)
    scan_cos = np.full((n_scans, k), np.nan, dtype=np.float64)
    scan_prec = np.full((n_scans, k), np.nan, dtype=np.float64)
    scan_rec = np.full((n_scans, k), np.nan, dtype=np.float64)
    scan_idf = np.full((n_scans, k), np.nan, dtype=np.float64)
    scan_eg = np.full((n_scans, k), np.nan, dtype=np.float64)
    scan_el = np.full((n_scans, k), np.nan, dtype=np.float64)
    valid = np.asarray(peak_evidence.generated[:k], dtype=bool)
    if not valid.any():
        return res

    for s_i, sp in enumerate(peak_evidence.spectra):
        shares_raw = np.asarray(sp.shares, dtype=np.float64)
        lnd_raw = np.asarray(peak_evidence.landed[s_i], dtype=np.float64)
        if not len(shares_raw) or float(shares_raw.sum()) <= 0.0:
            continue
        top_idx = np.argsort(-shares_raw, kind="stable")[:PEAKS]
        m = shares_raw[top_idx]
        m_sum = float(m.sum())
        if m_sum <= 0.0:
            continue
        m_norm = m / m_sum
        p_mat = lnd_raw[:k, top_idx] if lnd_raw.shape[1] else np.zeros((k, len(m)), dtype=np.float64)

        cos_v = np.sum(np.sqrt(np.maximum(m_norm[None, :] * p_mat, 0.0)), axis=1)
        prec_v = np.sum(p_mat, axis=1)
        rec_v = np.sum(m_norm[None, :] * (p_mat > 0.01), axis=1)

        n_valid = int(valid.sum())
        df = np.sum(p_mat[valid] > 0.01, axis=0)
        idf_w = np.log((n_valid + 1.0) / (df + 1.0))
        m_idf = m_norm * idf_w
        m_idf_sum = float(m_idf.sum())
        if m_idf_sum > 1e-12:
            m_idf_norm = m_idf / m_idf_sum
            idf_v = np.sum(np.sqrt(np.maximum(m_idf_norm[None, :] * p_mat, 0.0)), axis=1)
        else:
            idf_v = cos_v

        eg_v = np.zeros(k, dtype=np.float64)
        el_v = np.zeros(k, dtype=np.float64)
        for grp_pos in f_arrays:
            v_grp = [int(p) for p in grp_pos if valid[p]]
            if len(v_grp) < 2:
                continue
            order = sorted(v_grp, key=lambda p: (-float(cos_v[p]), tie_keys[p]))
            best1, best2 = order[0], order[1]
            for p in v_grp:
                ref = best2 if p == best1 else best1
                expl_p = p_mat[p] > 0.01
                expl_r = p_mat[ref] > 0.01
                eg_v[p] = float(m_norm[expl_p & (~expl_r)].sum())
                el_v[p] = float(m_norm[(~expl_p) & expl_r].sum())

        scan_cos[s_i, valid] = cos_v[valid]
        scan_prec[s_i, valid] = prec_v[valid]
        scan_rec[s_i, valid] = rec_v[valid]
        scan_idf[s_i, valid] = idf_v[valid]
        scan_eg[s_i, valid] = eg_v[valid]
        scan_el[s_i, valid] = el_v[valid]

    has_any = np.sum(np.isfinite(scan_cos), axis=0) > 0
    if has_any.any():
        res["fg_pred_prec"][has_any] = np.nanmean(scan_prec[:, has_any], axis=0)
        res["fg_meas_rec"][has_any] = np.nanmean(scan_rec[:, has_any], axis=0)
        res["fg_idf_cosine"][has_any] = np.nanmean(scan_idf[:, has_any], axis=0)
        res["fg_excl_gain"][has_any] = np.nanmean(scan_eg[:, has_any], axis=0)
        res["fg_excl_loss"][has_any] = np.nanmean(scan_el[:, has_any], axis=0)
        s_min = np.nanmin(scan_cos[:, has_any], axis=0)
        s_max = np.nanmax(scan_cos[:, has_any], axis=0)
        res["fg_min_scan"][has_any] = s_min
        res["fg_scan_spread"][has_any] = s_max - s_min
    return res


def extract_diagnostic_rr_features(
    candidates: Sequence[PooledCandidate],
    reference_readings: Mapping[str, ReferenceReadings] | None,
) -> dict[str, np.ndarray]:
    k = len(candidates)
    rr_map = reference_readings or {}
    refs = np.zeros(k, dtype=np.float64)
    srcs = np.zeros(k, dtype=np.float64)
    energy = np.full(k, np.nan, dtype=np.float64)
    best = np.full(k, np.nan, dtype=np.float64)
    worst = np.full(k, np.nan, dtype=np.float64)
    for i, c in enumerate(candidates):
        rr = rr_map.get(c.structure_key)
        if rr is not None:
            refs[i] = math.log1p(max(float(rr.references), 0.0))
            srcs[i] = math.log1p(max(float(rr.sources), 0.0))
            energy[i] = float(rr.library_energy) if rr.library_energy is not None else np.nan
            best[i] = float(rr.best)
            worst[i] = float(rr.worst)
    return {
        "rr_references_log": refs,
        "rr_sources_log": srcs,
        "rr_library_energy": energy,
        "rr_best": best,
        "rr_worst": worst,
    }


def _check_len(arr: np.ndarray | None, k: int, name: str) -> np.ndarray | None:
    if arr is None:
        return None
    out = np.asarray(arr, dtype=np.float64)
    if len(out) != k:
        raise ValueError(f"WideV5ShortlistInputs.{name} length {len(out)} does not match {k} candidates")
    return out


def wide_v5_feature_matrix(
    candidates: Sequence[PooledCandidate],
    inputs: WideV5ShortlistInputs,
) -> tuple[np.ndarray, float, float]:
    """Compute the `[K, len(WIDE_V5_FULL_COLS)]` (`[K, 140]`) `wide-v5` feature matrix plus
    `(leader_top3_covered, leader_few_pairs)`.

    The first `len(WIDE_V5_DOCFREE_COLS)` (`129`) columns form the strictly true doc-free view: invariant (`< 1e-12`)
    to perturbing `documentation`, perturbing `raw_selector_score`, permuting candidate input order, and applying any
    positive-affine transform `alpha * s + c` (`alpha > 0`) to selector scores.
    """
    k = len(candidates)
    mat = np.full((k, len(WIDE_V5_FULL_COLS)), np.nan, dtype=np.float64)
    if not k:
        return mat, 0.0, 0.0

    # Hard anti-leak gate on `formula_ranker_*`: never allow precursor-mass-error models (`fr-f12x-v2`) into `wide-v5`.
    if (
        inputs.formula_ranker_prob is not None or inputs.formula_ranker_rank is not None
    ) and not inputs.formula_ranker_is_mass_error_free:
        raise ValueError(
            "formula_ranker_prob/formula_ranker_rank require formula_ranker_is_mass_error_free=True "
            "(fr-f12x-v2 uses precursor mass error and leaks on public exam splits)"
        )

    raw_sel = _check_len(inputs.raw_selector_score, k, "raw_selector_score")
    spec_sel = _check_len(inputs.spectral_selector_score, k, "spectral_selector_score")
    pr_sel = _check_len(inputs.peak_reader_score, k, "peak_reader_score")
    assert raw_sel is not None and spec_sel is not None and pr_sel is not None
    fg_np = _check_len(inputs.fg_np_score, k, "fg_np_score")
    fg_gen = _check_len(inputs.fg_gen_score, k, "fg_gen_score")
    fg_np_arr = np.full(k, np.nan, dtype=np.float64) if fg_np is None else fg_np
    fg_gen_arr = np.full(k, np.nan, dtype=np.float64) if fg_gen is None else fg_gen
    prec_in = _check_len(inputs.fg_pred_prec_new, k, "fg_pred_prec_new")
    excl_in = _check_len(inputs.fg_excl_net_new, k, "fg_excl_net_new")
    rtr_in = _check_len(inputs.rtr_d2z_score, k, "rtr_d2z_score")
    base_rte_in = _check_len(inputs.base_rte_score, k, "base_rte_score")
    w_rank_in = _check_len(inputs.writer_beam_rank, k, "writer_beam_rank")
    w_keep_in = _check_len(inputs.writer_keep_score, k, "writer_keep_score")
    fr_prob_in = _check_len(inputs.formula_ranker_prob, k, "formula_ranker_prob")
    fr_rank_in = _check_len(inputs.formula_ranker_rank, k, "formula_ranker_rank")

    # 1. Replace `fragment_explanation` with 2-FG mean when member scores are provided (matching `View 2A`).
    both2 = np.isfinite(fg_np_arr) & np.isfinite(fg_gen_arr)
    fg2_mean = np.where(both2, 0.5 * (fg_np_arr + fg_gen_arr), np.where(np.isfinite(fg_np_arr), fg_np_arr, fg_gen_arr))
    if np.isfinite(fg2_mean).any():
        eff_cands = [
            c.model_copy(update={"fragment_explanation": float(fg2_mean[i]) if np.isfinite(fg2_mean[i]) else None})
            for i, c in enumerate(candidates)
        ]
    else:
        eff_cands = list(candidates)

    v2_mat = rank_features_for(eff_cands, "wide-v2")
    mat[:, : len(WIDE_V5_BASE_SPECTRAL_COLS)] = v2_mat[:, _V2_BASE_SPECTRAL_INDICES]

    smiles_list = [c.smiles for c in eff_cands]
    f_arrays = _formula_group_arrays(smiles_list)
    flags = _group_flags(eff_cands)
    primary = _group_primary(flags)

    # 2. True doc-free spectral selector & PeakReader stats + canonical spectral-order places.
    spec_lp, spec_wg_lp, spec_wf_lp = _spec_order_places(spec_sel, eff_cands, primary, f_arrays)
    s_z, s_g, s_m, s_fl = _affine_stats_v5(spec_sel, f_arrays, with_margin=True)
    p_z, p_g, p_m, p_fl = _affine_stats_v5(pr_sel, f_arrays, with_margin=True)
    for name, vec in (
        ("spec_log_place", spec_lp),
        ("spec_within_group_log_place", spec_wg_lp),
        ("spec_within_formula_log_place", spec_wf_lp),
        ("spec_sel_z", s_z),
        ("spec_sel_gap_norm", s_g),
        ("spec_sel_margin_norm", s_m),
        ("spec_sel_formula_lead", s_fl),
        ("pr_z", p_z),
        ("pr_gap_norm", p_g),
        ("pr_margin_norm", p_m),
        ("pr_formula_lead", p_fl),
    ):
        mat[:, _V5_COL_INDEX[name]] = vec

    # 3. Order-invariant top-16 peak-level `PeakEvidence` decomposition.
    lnd = _peak_evidence_features_canonical(inputs.peak_evidence, eff_cands, f_arrays)
    excl_net = lnd["fg_excl_gain"] - lnd["fg_excl_loss"]
    for name, vec in (
        ("fg_pred_prec", lnd["fg_pred_prec"]),
        ("fg_meas_rec", lnd["fg_meas_rec"]),
        ("fg_idf_cosine", lnd["fg_idf_cosine"]),
        ("fg_excl_gain", lnd["fg_excl_gain"]),
        ("fg_excl_loss", lnd["fg_excl_loss"]),
        ("fg_excl_net", excl_net),
        ("fg_min_scan", lnd["fg_min_scan"]),
        ("fg_scan_spread", lnd["fg_scan_spread"]),
    ):
        mat[:, _V5_COL_INDEX[name]] = vec
    for src_name, dst_name in (
        ("fg_pred_prec", "fg_pred_prec_fmargin"),
        ("fg_idf_cosine", "fg_idf_cosine_fmargin"),
        ("fg_meas_rec", "fg_meas_rec_fmargin"),
        ("fg_min_scan", "fg_min_scan_fmargin"),
    ):
        arr = lnd[src_name]
        fm = np.full(k, np.nan, dtype=np.float64)
        for places in f_arrays:
            fm[places] = _margin_to_best_other(arr[places])
        mat[:, _V5_COL_INDEX[dst_name]] = fm

    # 4. Mass-error-free `FormulaSpectrumScorer` + soft `ElementSigns`.
    f_expl, f_gap, f_lways, cl_br, br_ion = _formula_physics(inputs.spectra, smiles_list)
    mat[:, _V5_COL_INDEX["formula_explained"]] = f_expl
    mat[:, _V5_COL_INDEX["formula_explained_gap"]] = f_gap
    mat[:, _V5_COL_INDEX["formula_log_ways"]] = f_lways
    mat[:, _V5_COL_INDEX["cl_br_iso_ratio"]] = cl_br
    mat[:, _V5_COL_INDEX["br_neg_ion"]] = br_ion

    # 5. Cross-modal agreement z-sums + library standout.
    z_tw = np.nan_to_num(mat[:, _V5_COL_INDEX["tower_score_z"]], nan=0.0)
    z_fp = np.nan_to_num(mat[:, _V5_COL_INDEX["fingerprint_separation_score_z"]], nan=0.0)
    z_fg = np.nan_to_num(mat[:, _V5_COL_INDEX["fragment_explanation_z"]], nan=0.0)
    z_dn = np.nan_to_num(mat[:, _V5_COL_INDEX["decoder_net_z"]], nan=0.0)
    mat[:, _V5_COL_INDEX["tri_rte_sep_fg_z"]] = z_tw + z_fp + z_fg
    mat[:, _V5_COL_INDEX["quad_rte_sep_fg_dec_z"]] = z_tw + z_fp + z_fg + z_dn

    fz_tw = np.nan_to_num(mat[:, _V5_COL_INDEX["tower_score_formula_z"]], nan=0.0)
    fz_fp = np.nan_to_num(mat[:, _V5_COL_INDEX["fingerprint_separation_score_formula_z"]], nan=0.0)
    fz_fg = np.nan_to_num(mat[:, _V5_COL_INDEX["fragment_explanation_formula_z"]], nan=0.0)
    fz_dn = np.nan_to_num(mat[:, _V5_COL_INDEX["decoder_net_formula_z"]], nan=0.0)
    mat[:, _V5_COL_INDEX["tri_formula_z"]] = fz_tw + fz_fp + fz_fg
    mat[:, _V5_COL_INDEX["quad_formula_z"]] = fz_tw + fz_fp + fz_fg + fz_dn

    lib_arr = mat[:, _V5_COL_INDEX["library_score"]]
    mat[:, _V5_COL_INDEX["lib_margin_other"]] = _margin_to_best_other(lib_arr)
    fin_lib = np.sort(lib_arr[np.isfinite(lib_arr)])[::-1]
    m1 = float(fin_lib[0]) if len(fin_lib) >= 1 else 0.0
    m2 = float(fin_lib[1]) if len(fin_lib) >= 2 else 0.0
    mat[:, _V5_COL_INDEX["slate_max_lib"]] = m1
    mat[:, _V5_COL_INDEX["slate_second_lib"]] = m2
    mat[:, _V5_COL_INDEX["is_lib_leader"]] = (
        (np.isfinite(lib_arr) & (lib_arr >= m1 - 1e-12)).astype(np.float64) if m1 >= 0.8 else np.zeros(k)
    )

    # 6. Soft `ReferenceReadings` quality features + 4 leak-free covered/coverage additions.
    rr_map = inputs.reference_readings or {}
    rr_matched = np.zeros(k, dtype=np.float64)
    rr_ent = np.full(k, np.nan, dtype=np.float64)
    rr_qexp = np.full(k, np.nan, dtype=np.float64)
    rr_top3 = np.full(k, np.nan, dtype=np.float64)
    rr_few = np.zeros(k, dtype=np.float64)
    rr_nt = np.zeros(k, dtype=np.float64)
    rr_gap = np.full(k, np.nan, dtype=np.float64)
    rr_lib_cov = np.full(k, np.nan, dtype=np.float64)
    rr_lib_cov_gap = np.full(k, np.nan, dtype=np.float64)
    rr_cov = np.full(k, np.nan, dtype=np.float64)
    for i, c in enumerate(eff_cands):
        rr = rr_map.get(c.structure_key)
        if rr is not None:
            rr_matched[i] = math.log1p(max(float(rr.matched), 0.0))
            rr_ent[i] = float(rr.entropy)
            rr_qexp[i] = float(rr.query_explained)
            rr_top3[i] = float(rr.top3_covered)
            rr_few[i] = float(bool(rr.few_pairs))
            rr_nt[i] = float(bool(rr.named_twice))
            rr_gap[i] = float(rr.gap)
            rr_lib_cov[i] = float(rr.library_covered)
            rr_lib_cov_gap[i] = float(rr.library_covered_gap)
            rr_cov[i] = float(rr.coverage)

    l_top3 = 0.0
    l_few = 0.0
    fin_idx = np.flatnonzero(np.isfinite(lib_arr))
    if len(fin_idx):
        bi = min(fin_idx.tolist(), key=lambda i: (-float(lib_arr[i]), _canonical_tie_key(eff_cands[i])))
        l_top3 = float(rr_top3[bi]) if np.isfinite(rr_top3[bi]) else 0.0
        l_few = float(rr_few[bi]) if np.isfinite(rr_few[bi]) else 0.0

    for name, vec in (
        ("rr_matched_log", rr_matched),
        ("rr_entropy", rr_ent),
        ("rr_query_explained", rr_qexp),
        ("rr_top3_covered", rr_top3),
        ("rr_few_pairs", rr_few),
        ("rr_named_twice", rr_nt),
        ("rr_gap", rr_gap),
        ("leader_top3_covered", np.full(k, l_top3, dtype=np.float64)),
        ("leader_few_pairs", np.full(k, l_few, dtype=np.float64)),
        ("rr_library_covered", rr_lib_cov),
        ("rr_library_covered_gap", rr_lib_cov_gap),
        ("rr_library_covered_margin", _margin_to_best_other(rr_lib_cov)),
        ("rr_coverage", rr_cov),
    ):
        mat[:, _V5_COL_INDEX[name]] = vec

    # 7. Per-member 2-FG + `fg_pred_prec/excl_net` + `rtr-d2z` features.
    fg2_min = np.where(
        both2, np.minimum(fg_np_arr, fg_gen_arr), np.where(np.isfinite(fg_np_arr), fg_np_arr, fg_gen_arr)
    )
    fg2_spread = np.where(both2, np.abs(fg_np_arr - fg_gen_arr), np.nan)
    fg2_min_fz, _ = _formula_z_and_lead(fg2_min, f_arrays)
    prec_new = prec_in if prec_in is not None else lnd["fg_pred_prec"]
    excl_new = excl_in if excl_in is not None else excl_net
    rtr = rtr_in if rtr_in is not None else np.full(k, np.nan, dtype=np.float64)
    gtags = ["+".join(sorted(g.value for g in c.groups)) for c in eff_cands]
    rtr_z = _slate_z(rtr)
    rtr_gl = _group_lead_by_tags(rtr, gtags)
    rtr_fz, rtr_fl = _formula_z_and_lead(rtr, f_arrays)
    rtr_m = _margin_to_best_other(rtr)

    rte_ref_z = _slate_z(base_rte_in) if base_rte_in is not None else mat[:, _V5_COL_INDEX["tower_score_z"]]
    for name, vec in (
        ("fg_np_z", _slate_z(fg_np_arr)),
        ("fg_gen_z", _slate_z(fg_gen_arr)),
        ("fg2_min", fg2_min),
        ("fg2_min_z", _slate_z(fg2_min)),
        ("fg2_min_formula_z", fg2_min_fz),
        ("fg2_spread", fg2_spread),
        ("fg_pred_prec_new", prec_new),
        ("fg_pred_prec_new_z", _slate_z(prec_new)),
        ("fg_excl_net_new", excl_new),
        ("fg_excl_net_new_z", _slate_z(excl_new)),
        ("rtr_d2z_z", rtr_z),
        ("rtr_d2z_group_lead", rtr_gl),
        ("rtr_d2z_formula_z", rtr_fz),
        ("rtr_d2z_formula_lead", rtr_fl),
        ("rtr_d2z_margin_other", rtr_m),
        ("rtr_minus_rte_z", rtr_z - rte_ref_z),
        ("rtr_available", np.isfinite(rtr).astype(np.float64)),
        ("penta_with_rtr_z", mat[:, _V5_COL_INDEX["quad_rte_sep_fg_dec_z"]] + np.nan_to_num(rtr_z, nan=0.0)),
        ("penta_formula_z", mat[:, _V5_COL_INDEX["quad_formula_z"]] + np.nan_to_num(rtr_fz, nan=0.0)),
    ):
        mat[:, _V5_COL_INDEX[name]] = vec

    # 8. Scale-invariant writer beam provenance (`in_written_beam`, `writer_beam_inv_rank`, affine keep score).
    if w_rank_in is not None:
        in_beam = (np.isfinite(w_rank_in) & (w_rank_in >= 1.0)).astype(np.float64)
        inv_rank = np.where(in_beam > 0.0, 1.0 / np.maximum(w_rank_in, 1.0), 0.0)
    else:
        in_beam = np.zeros(k, dtype=np.float64)
        inv_rank = np.zeros(k, dtype=np.float64)
    is_written_only = np.asarray([c.groups == frozenset({PoolGroupName.WRITTEN}) for c in eff_cands], dtype=np.float64)
    mat[:, _V5_COL_INDEX["in_written_beam"]] = in_beam
    mat[:, _V5_COL_INDEX["in_written_beam_and_catalog"]] = in_beam * (1.0 - is_written_only)
    mat[:, _V5_COL_INDEX["writer_beam_inv_rank"]] = inv_rank
    if w_keep_in is not None:
        wk_z, wk_gap, _ = _affine_stats_v5(w_keep_in, f_arrays, with_margin=False)
        mat[:, _V5_COL_INDEX["writer_keep_z"]] = wk_z
        mat[:, _V5_COL_INDEX["writer_keep_gap_norm"]] = wk_gap

    # 9. Non-NP, self-match-guarded `AnalogMaxEvidence`.
    am_prod = np.asarray(
        [np.nan if c.analog_max_product is None else float(c.analog_max_product) for c in eff_cands],
        dtype=np.float64,
    )
    am_btan = np.asarray(
        [np.nan if c.analog_best_tanimoto is None else float(c.analog_best_tanimoto) for c in eff_cands],
        dtype=np.float64,
    )
    am_iso = np.asarray(
        [np.nan if c.analog_isomer_product is None else float(c.analog_isomer_product) for c in eff_cands],
        dtype=np.float64,
    )
    if inputs.mask_exact_self_analog:
        self_mask = np.isfinite(am_btan) & (am_btan >= inputs.self_analog_tanimoto_floor)
        if self_mask.any():
            am_prod = np.where(self_mask, np.nan, am_prod)
            am_btan = np.where(self_mask, np.nan, am_btan)
            am_iso = np.where(self_mask, np.nan, am_iso)

    am_z = _slate_z(am_prod)
    am_gap = np.full(k, np.nan, dtype=np.float64)
    fin_am = np.isfinite(am_prod)
    if fin_am.any():
        am_gap[fin_am] = am_prod[fin_am] - float(am_prod[fin_am].max())
    am_iso_gap = np.full(k, np.nan, dtype=np.float64)
    fin_iso = np.isfinite(am_iso)
    if fin_iso.any():
        am_iso_gap[fin_iso] = am_iso[fin_iso] - float(am_iso[fin_iso].max())
    analog_mean = mat[:, _V5_COL_INDEX["analog_score"]]
    am_vs_mean = np.where(np.isfinite(am_prod) & np.isfinite(analog_mean), am_prod - analog_mean, np.nan)
    for name, vec in (
        ("analog_max_product", am_prod),
        ("analog_best_tanimoto", am_btan),
        ("analog_isomer_product", am_iso),
        ("analog_max_product_z", am_z),
        ("analog_max_product_gap", am_gap),
        ("analog_max_product_margin", _margin_to_best_other(am_prod)),
        ("analog_max_vs_mean_diff", am_vs_mean),
        ("analog_isomer_product_gap", am_iso_gap),
    ):
        mat[:, _V5_COL_INDEX[name]] = vec

    # 10. Mass-error-free guarded formula ranker posterior features.
    if fr_prob_in is not None:
        mat[:, _V5_COL_INDEX["fr_prob_z"]] = _slate_z(fr_prob_in)
        fin_fr = np.isfinite(fr_prob_in)
        if fin_fr.any():
            log_p = np.full(k, np.nan, dtype=np.float64)
            log_p[fin_fr] = np.log(np.clip(fr_prob_in[fin_fr], 1e-6, 1.0))
            mat[fin_fr, _V5_COL_INDEX["fr_log_prob_gap"]] = log_p[fin_fr] - float(log_p[fin_fr].max())
    if fr_rank_in is not None:
        fin_r = np.isfinite(fr_rank_in)
        inv_fr = np.full(k, np.nan, dtype=np.float64)
        top1_fr = np.full(k, np.nan, dtype=np.float64)
        if fin_r.any():
            r_valid = fr_rank_in[fin_r]
            inv_fr[fin_r] = np.where(r_valid >= 1.0, 1.0 / np.maximum(r_valid, 1.0), 0.0)
            top1_fr[fin_r] = (r_valid == 1.0).astype(np.float64)
        mat[:, _V5_COL_INDEX["fr_inv_rank"]] = inv_fr
        mat[:, _V5_COL_INDEX["fr_is_top1"]] = top1_fr

    # 10b. Multi-scan echo-free judge features + 6 density-invariant structural features + `leader_spec_margin_z`.
    j_feats = _judge_features_v5(
        eff_cands,
        inputs,
        f_arrays,
        gtags,
        mat[:, _V5_COL_INDEX["tower_score_z"]],
        mat[:, _V5_COL_INDEX["fingerprint_separation_score_z"]],
        mat[:, _V5_COL_INDEX["fragment_explanation_z"]],
        rtr_z,
        mat[:, _V5_COL_INDEX["tower_score_formula_z"]],
        mat[:, _V5_COL_INDEX["fingerprint_separation_score_formula_z"]],
        mat[:, _V5_COL_INDEX["fragment_explanation_formula_z"]],
        rtr_fz,
    )
    for name, vec in j_feats.items():
        mat[:, _V5_COL_INDEX[name]] = vec

    tie_keys = [_canonical_tie_key(c) for c in eff_cands]
    spec_consensus = np.where(
        np.isfinite(j_feats["j_penta_agree_z"]),
        j_feats["j_penta_agree_z"],
        mat[:, _V5_COL_INDEX["penta_with_rtr_z"]],
    )
    judge_for_struct = np.where(
        np.isfinite(j_feats["j_net_z"]), j_feats["j_net_z"], mat[:, _V5_COL_INDEX["decoder_net_z"]]
    )
    struct6 = compute_shortlist_struct_6(
        smiles_list,
        gtags,
        tie_keys,
        spec_consensus,
        mat[:, _V5_COL_INDEX["fragment_explanation_z"]],
        judge_for_struct,
    )
    for name, vec in struct6.items():
        mat[:, _V5_COL_INDEX[name]] = vec

    lsm_val = 0.0
    if len(fin_idx) and int(np.isfinite(spec_consensus).sum()) >= 2:
        bi_lib = min(fin_idx.tolist(), key=lambda i: (-float(lib_arr[i]), tie_keys[i]))
        if float(lib_arr[bi_lib]) > 0.0 and math.isfinite(float(spec_consensus[bi_lib])):
            others = [
                float(spec_consensus[j]) for j in range(k) if j != bi_lib and math.isfinite(float(spec_consensus[j]))
            ]
            if others:
                lsm_val = float(spec_consensus[bi_lib]) - max(others)
    mat[:, _V5_COL_INDEX["leader_spec_margin_z"]] = lsm_val

    # 11. Doc-aware / PoolSelector-order columns (STRICTLY outside `WIDE_V5_DOCFREE_COLS`!).
    r_z, r_g, r_m, r_fl = _affine_stats_v5(raw_sel, f_arrays, with_margin=True)
    log_place = v2_mat[:, _V2_COL_INDEX["log_place"]]
    doc = np.asarray([0.0 if c.documentation is None else float(c.documentation) for c in eff_cands], dtype=np.float64)
    doc_z = _slate_z(doc)
    doc_sd = float(doc.std()) if len(doc) else 0.0
    _, doc_fl_raw = _formula_z_and_lead(doc, f_arrays)
    doc_fl = doc_fl_raw / doc_sd if doc_sd > 1e-12 else np.where(np.isfinite(doc_fl_raw), 0.0, np.nan)
    for name, vec in (
        ("log_place", log_place),
        ("within_group_log_place", v2_mat[:, _V2_COL_INDEX["within_group_log_place"]]),
        ("within_formula_log_place", v2_mat[:, _V2_COL_INDEX["within_formula_log_place"]]),
        ("raw_sel_z", r_z),
        ("raw_sel_gap_norm", r_g),
        ("raw_sel_margin_norm", r_m),
        ("raw_sel_formula_lead", r_fl),
        ("doc_rank_boost", spec_lp - log_place),
        ("documentation", doc),
        ("documentation_z", doc_z),
        ("documentation_formula_lead", doc_fl),
    ):
        mat[:, _V5_COL_INDEX[name]] = vec

    return mat, l_top3, l_few


def filter_active_ranking_groups(
    X: np.ndarray,
    y: np.ndarray,
    group_sizes: Sequence[int],
    query_weights: np.ndarray | None = None,
    *,
    places: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter ghost rows (`place <= 0`), all-zero unreachable queries (`y.sum() == 0`), and all-positive trivial
    queries (`y.sum() == len(y)`) AFTER applying query weights, normalizing active mean query weight to `1.0`."""
    sizes = np.asarray(group_sizes, dtype=np.int64)
    if int(sizes.sum()) != len(X) or len(y) != len(X):
        raise ValueError("group_sizes sum must equal len(X) and len(y)")
    q_weights = (
        np.ones(len(sizes), dtype=np.float64) if query_weights is None else np.asarray(query_weights, dtype=np.float64)
    )
    if len(q_weights) != len(sizes):
        raise ValueError("query_weights length must equal len(group_sizes)")
    y_arr = np.asarray(y, dtype=np.float64)
    place_arr = None if places is None else np.asarray(places, dtype=np.float64)
    if place_arr is not None and len(place_arr) != len(X):
        raise ValueError("places length must equal len(X)")

    starts = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=starts[1:])

    keep_rows: list[np.ndarray] = []
    keep_sizes: list[int] = []
    keep_weights: list[float] = []
    for q_idx in range(len(sizes)):
        lo, hi = int(starts[q_idx]), int(starts[q_idx + 1])
        rows = np.arange(lo, hi, dtype=np.int64)
        if place_arr is not None:
            rows = rows[place_arr[rows] > 0]
        if len(rows) < 2:
            continue
        yq = y_arr[rows]
        n_pos = float((yq > 0.0).sum())
        if n_pos <= 0.0 or n_pos >= len(rows):
            continue
        w = float(q_weights[q_idx])
        if not math.isfinite(w) or w <= 0.0:
            continue
        keep_rows.append(rows)
        keep_sizes.append(len(rows))
        keep_weights.append(w)

    if not keep_rows:
        raise ValueError("filter_active_ranking_groups found zero active queries with both positives and negatives")

    idx = np.concatenate(keep_rows)
    act_weights = np.asarray(keep_weights, dtype=np.float64)
    mean_w = float(act_weights.mean())
    if mean_w > 0.0:
        act_weights = act_weights / mean_w
    return (
        np.asarray(X[idx], dtype=np.float32),
        np.asarray(y_arr[idx], dtype=np.float32),
        np.asarray(keep_sizes, dtype=np.int64),
        act_weights,
    )


def mrr_listwise_softmax_fobj(
    group_sizes: Sequence[int],
    query_weights: np.ndarray,
    *,
    mrr_alpha: float = 1.0,
    top_k: int = 25,
) -> Callable[[np.ndarray, lgb.Dataset], tuple[np.ndarray, np.ndarray]]:
    """MRR@K-aligned top-weighted listwise softmax cross-entropy objective for LightGBM.

    For each active query `q`, let `r*` be the current 1-based rank of the highest-scoring positive candidate inside
    the query. Each query receives dynamic top-rank sensitivity weight `w_q * (1 + mrr_alpha / min(r*, top_k))`
    (`mrr_alpha == 0.0` reduces to standard listwise softmax cross-entropy), focusing split gain on ranks 1..5 where
    the majority of MRR@25 lives.
    """
    if mrr_alpha < 0.0 or not math.isfinite(mrr_alpha):
        raise ValueError(f"mrr_alpha must be finite and >= 0, got {mrr_alpha!r}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    sizes = np.asarray(group_sizes, dtype=np.int64)
    starts = np.zeros(len(sizes) + 1, dtype=np.int64)
    np.cumsum(sizes, out=starts[1:])
    q_weights = np.asarray(query_weights, dtype=np.float64)

    def _fobj(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        labels = train_data.get_label()
        grad = np.zeros_like(preds, dtype=np.float64)
        hess = np.zeros_like(preds, dtype=np.float64)
        for q_idx in range(len(sizes)):
            lo, hi = int(starts[q_idx]), int(starts[q_idx + 1])
            y = labels[lo:hi]
            pos_mask = y > 0.0
            pos_sum = float(y[pos_mask].sum()) if pos_mask.any() else 0.0
            if pos_sum <= 0.0:
                continue
            target = np.where(pos_mask, y / pos_sum, 0.0)
            s = preds[lo:hi]
            s_shift = s - float(np.max(s))
            exp_s = np.exp(s_shift)
            probs = exp_s / float(exp_s.sum())
            w = float(q_weights[q_idx])
            if mrr_alpha > 0.0:
                best_pos_score = float(np.max(s[pos_mask]))
                rank_1based = 1 + int(np.sum(s[~pos_mask] >= best_pos_score))
                w = w * (1.0 + mrr_alpha / float(min(rank_1based, top_k)))
            grad[lo:hi] = w * (probs - target)
            hess[lo:hi] = np.maximum(w * probs * (1.0 - probs), 1e-6)
        return grad, hess

    return _fobj


def _anchor_vector(X_full: np.ndarray, anchor: WideV5Anchor) -> np.ndarray | None:
    if anchor == "none":
        return None
    if anchor == "neg_spec_log_place":
        return -np.nan_to_num(X_full[:, _V5_COL_INDEX["spec_log_place"]], nan=0.0).astype(np.float64)
    if anchor == "neg_log_place":
        return -np.nan_to_num(X_full[:, _V5_COL_INDEX["log_place"]], nan=0.0).astype(np.float64)
    raise ValueError(f"unsupported wide-v5 anchor: {anchor!r}")


def train_wide_v5_lgb_member(
    X_full: np.ndarray,
    y: np.ndarray,
    group_sizes: Sequence[int],
    *,
    name: str,
    doc_free: bool = True,
    objective: WideV5Objective = "lambdarank",
    anchor: WideV5Anchor = "none",
    query_weights: np.ndarray | None = None,
    places: np.ndarray | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    num_boost_round: int = 250,
    num_leaves: int = 15,
    min_data_in_leaf: int = 80,
    learning_rate: float = 0.03,
    lambda_l2: float = 30.0,
    truncation_level: int = 25,
    mrr_alpha: float = 1.0,
    query_subsample: float = 0.8,
    num_threads: int = 1,
) -> WideV5MemberSpec:
    """Fit a ghost-filtered, Python whole-query-bagged `wide-v5` LightGBM member ready for 100% OOF `FF-NP-v2`     refitting."""
    if X_full.shape[1] != len(WIDE_V5_FULL_COLS):
        raise ValueError(f"X_full must have {len(WIDE_V5_FULL_COLS)} columns matching WIDE_V5_FULL_COLS")
    if doc_free and anchor == "neg_log_place":
        raise ValueError("doc_free=True members cannot use anchor='neg_log_place' (use 'none' or 'neg_spec_log_place')")
    if not seeds:
        raise ValueError("train_wide_v5_lgb_member requires at least one seed")

    X_act_full, y_act, act_sizes, act_weights = filter_active_ranking_groups(
        X_full, y, group_sizes, query_weights=query_weights, places=places
    )
    columns = WIDE_V5_DOCFREE_COLS if doc_free else WIDE_V5_FULL_COLS
    col_idx = _V5_DOCFREE_INDICES if doc_free else np.arange(len(WIDE_V5_FULL_COLS), dtype=np.int64)
    X_act = np.ascontiguousarray(X_act_full[:, col_idx], dtype=np.float32)
    init_score = _anchor_vector(X_act_full, anchor)

    n_queries = len(act_sizes)
    q_starts = np.zeros(n_queries + 1, dtype=np.int64)
    np.cumsum(act_sizes, out=q_starts[1:])
    do_qbag = n_queries > 1 and 0.0 < query_subsample < 1.0

    model_texts: list[str] = []
    for seed in seeds:
        if do_qbag:
            n_keep = max(1, round(query_subsample * n_queries))
            kept_q = np.sort(np.random.default_rng(int(seed) + 31).choice(n_queries, size=n_keep, replace=False))
            row_idx = np.concatenate([np.arange(q_starts[q], q_starts[q + 1], dtype=np.int64) for q in kept_q])
            X_bag = np.ascontiguousarray(X_act[row_idx], dtype=np.float32)
            y_bag = y_act[row_idx]
            sizes_bag = act_sizes[kept_q]
            weights_bag = act_weights[kept_q]
            init_bag = None if init_score is None else init_score[row_idx]
        else:
            X_bag, y_bag, sizes_bag, weights_bag, init_bag = X_act, y_act, act_sizes, act_weights, init_score

        row_weights = np.repeat(weights_bag, sizes_bag)
        params: dict[str, Any] = {
            "num_leaves": num_leaves,
            "min_data_in_leaf": min_data_in_leaf,
            "learning_rate": learning_rate,
            "lambda_l2": lambda_l2,
            "feature_fraction": 0.8,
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
            y_int = (y_bag > 0.0).astype(np.int32)
            dataset = lgb.Dataset(
                X_bag,
                label=y_int,
                group=sizes_bag,
                weight=row_weights,
                init_score=init_bag,
                feature_name=list(columns),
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
                feature_name=list(columns),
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
                feature_name=list(columns),
                free_raw_data=False,
            )
            params["objective"] = "binary"
        else:
            raise ValueError(f"unsupported objective: {objective!r}")

        booster = lgb.train(params, dataset, num_boost_round=num_boost_round)
        model_texts.append(booster.model_to_string())

    return WideV5MemberSpec(
        name=name,
        columns=columns,
        doc_free=doc_free,
        anchor=anchor,
        model_texts=tuple(model_texts),
    )


class WideV5CompositeRuntime:
    """Fork-safe pure-NumPy + LightGBM (`num_threads=1`) runtime for a `wide-v5` 2-regime composite."""

    def __init__(self, spec: WideV5CompositeSpec):
        self.spec = spec
        self.members: dict[str, WideV5MemberSpec] = {m.name: m for m in spec.members}
        self.member_boosters: dict[str, tuple[lgb.Booster, ...]] = {}
        self.member_col_indices: dict[str, np.ndarray] = {}
        for m in spec.members:
            boosters = tuple(lgb.Booster(model_str=text) for text in m.model_texts)
            for b in boosters:
                if tuple(b.feature_name()) != m.columns:
                    raise ValueError(f"wide-v5 member {m.name!r} booster feature_name does not match spec.columns")
            self.member_boosters[m.name] = boosters
            self.member_col_indices[m.name] = np.asarray([_V5_COL_INDEX[c] for c in m.columns], dtype=np.int64)
        self.set_reranker: NumpySetReranker | None = (
            spec.set_reranker.to_runtime() if spec.set_reranker is not None else None
        )
        self._set_reranker_col_indices: np.ndarray | None = (
            np.asarray([_V5_COL_INDEX[c] for c in spec.set_reranker.columns], dtype=np.int64)
            if spec.set_reranker is not None
            else None
        )
        self.last_gate_weight: float | None = None

    def gate_weight(
        self,
        full_mat: np.ndarray,
        leader_top3_covered: float,
        leader_few_pairs: float,
    ) -> float:
        """Compute the pure Arm-R spectral-corroborated `g_v5` gate weight in `[0.0, 1.0]` (zero writer inputs)."""
        g = float(
            np.clip(
                (leader_top3_covered - self.spec.gate_lo) / max(self.spec.gate_hi - self.spec.gate_lo, 1e-9),
                0.0,
                1.0,
            )
            * (1.0 - self.spec.gate_few_atten * leader_few_pairs)
        )
        if self.spec.gate_lib_lo is not None:
            lib_vec = full_mat[:, _V5_COL_INDEX["library_score"]]
            max_lib = float(np.nanmax(lib_vec)) if np.isfinite(lib_vec).any() else 0.0
            g_lib = float(
                np.clip(
                    (max_lib - self.spec.gate_lib_lo) / max(self.spec.gate_lib_hi - self.spec.gate_lib_lo, 1e-9),
                    0.0,
                    1.0,
                )
            )
            g *= g_lib
        if self.spec.gate_spec_floor is not None:
            lsm_vec = full_mat[:, _V5_COL_INDEX["leader_spec_margin_z"]]
            lsm = float(lsm_vec[0]) if len(lsm_vec) and math.isfinite(float(lsm_vec[0])) else 0.0
            span = max(self.spec.gate_spec_hi - self.spec.gate_spec_lo, 1e-9)
            g_spec = float(np.clip((lsm - self.spec.gate_spec_lo) / span, self.spec.gate_spec_floor, 1.0))
            g *= g_spec
        return float(np.clip(g, 0.0, 1.0))

    @staticmethod
    def _mol_z(scores: np.ndarray) -> np.ndarray:
        sd = float(scores.std())
        return (scores - float(scores.mean())) / sd if sd > 1e-6 else np.zeros_like(scores)

    def validate_runtime_matrix(self, full_mat: np.ndarray) -> None:
        """Fail loudly if a model requires `AnalogMaxEvidence` or mass-error-free `formula_ranker` inputs that are
        completely absent (`all NaN`)."""
        if not len(full_mat):
            return
        if self.spec.requires_analog_max:
            idx = [_V5_COL_INDEX[c] for c in WIDE_V5_ANALOG_MAX_COLS[:3]]
            if not np.isfinite(full_mat[:, idx]).any():
                raise ValueError("wide-v5 model requires AnalogMaxEvidence inputs, but all analog_max columns are NaN")
        if self.spec.requires_formula_ranker:
            idx = [_V5_COL_INDEX[c] for c in WIDE_V5_FORMULA_RANKER_COLS]
            if not np.isfinite(full_mat[:, idx]).any():
                raise ValueError("wide-v5 model requires formula_ranker inputs, but all fr_* columns are NaN")

    def score_shortlist(
        self,
        full_mat: np.ndarray,
        smiles_list: Sequence[str | None],
        leader_top3_covered: float,
        leader_few_pairs: float,
        *,
        docfree_only: bool = False,
        strict_inputs: bool = False,
    ) -> np.ndarray:
        """Compute final within-molecule z-normalized 2-regime composite scores `[K]`."""
        k = len(full_mat)
        if not k:
            return np.empty(0, dtype=np.float64)
        if full_mat.shape[1] != len(WIDE_V5_FULL_COLS):
            raise ValueError(f"full_mat must have {len(WIDE_V5_FULL_COLS)} columns, got {full_mat.shape[1]}")
        if strict_inputs:
            self.validate_runtime_matrix(full_mat)

        z_scores: dict[str, np.ndarray] = {}
        for name, m_spec in self.members.items():
            if docfree_only and not m_spec.doc_free:
                continue
            x = np.ascontiguousarray(full_mat[:, self.member_col_indices[name]], dtype=np.float32)
            margin = np.mean([b.predict(x, raw_score=True, num_threads=1) for b in self.member_boosters[name]], axis=0)
            anchor_vec = _anchor_vector(full_mat, m_spec.anchor)
            raw = margin if anchor_vec is None else (anchor_vec + margin)
            z_scores[name] = self._mol_z(np.asarray(raw, dtype=np.float64))

        if self.set_reranker is not None:
            assert self._set_reranker_col_indices is not None
            st_mat = full_mat[:, self._set_reranker_col_indices]
            st_margin = self.set_reranker.predict_single(st_mat, smiles_list)
            st_anchor = _anchor_vector(full_mat, self.spec.set_reranker_anchor)
            st_raw = st_margin if st_anchor is None else (st_anchor + st_margin)
            z_scores["F4_set_tx_anc"] = self._mol_z(np.asarray(st_raw, dtype=np.float64))

        g = self.gate_weight(full_mat, leader_top3_covered, leader_few_pairs)
        self.last_gate_weight = g

        def _blend(weights: Mapping[str, float]) -> np.ndarray:
            active = [(m, float(w)) for m, w in weights.items() if m in z_scores]
            if not active:
                raise ValueError("no active wide-v5 members available to blend (check docfree_only weights)")
            w_sum = sum(w for _, w in active)
            scale = 1.0 / w_sum if (docfree_only and w_sum > 0.0) else 1.0
            return sum((w * scale) * z_scores[m] for m, w in active)

        return g * _blend(self.spec.weights_lib) + (1.0 - g) * _blend(self.spec.weights_nolib)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.spec.model_dump(mode="json")), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> WideV5CompositeRuntime:
        spec = WideV5CompositeSpec.model_validate_json(path.read_text(encoding="utf-8"))
        return cls(spec)
