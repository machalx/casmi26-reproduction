
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from pydantic import model_validator
from rdkit import DataStructs
from scipy.optimize import minimize

from src.candidates.dual_arm_fusion import morgan2_fingerprint
from src.candidates.listwise_bagging import query_offsets, subsample_query_groups
from src.candidates.wide_v5_features import mrr_listwise_softmax_fobj
from src.common.datamodels import FrozenModel
from src.forward.datamodels import PeakEvidence
from src.forward.ensemble_predictor import EnsemblePeakResult

CROSS_RANKER_LINEAR_COLS: tuple[str, ...] = (
    "z_base_fg",
    "z_base_fg_np",
    "z_base_fg_gen",
    "z_base_prec",
    "z_base_min_scan",
    "z_base_idf",
    "z_base_dec_spec",
    "z_base_dec_net",
    "fg_excl_net_vs_base",
    "d_fg_vs_base_max",
    "both_writers",
    "zipf_inv_rank",
    "is_crossover",
    "is_cross_beamxbeam",
    "is_cross_poolxpool",
    "cross_x_d_fg_vs_base",
)

CROSS_RANKER_LGB_COLS: tuple[str, ...] = (
    "fg_score",
    "fg_np",
    "fg_gen",
    "fg_pred_prec",
    "fg_excl_net_vs_base",
    "fg_excl_gain_vs_base",
    "fg_excl_loss_vs_base",
    "fg_meas_rec",
    "fg_idf_cosine",
    "fg_min_scan",
    "z_base_fg",
    "z_base_prec",
    "d_fg_vs_base_max",
    "d_prec_vs_base_max",
    "dec_net",
    "dec_spectra",
    "dec_formula",
    "dec_net_per_tok",
    "z_base_dec_net",
    "z_base_dec_spec",
    "d_decn_vs_base_max",
    "d_decs_vs_base_max",
    "is_crossover",
    "in_wr1",
    "in_fp4",
    "both_writers",
    "zipf_inv_rank",
    "wr1_inv_rank",
    "fp4_inv_rank",
    "log_formula_prob",
    "is_cross_beamxpool",
    "is_cross_poolxpool",
    "is_cross_beamxbeam",
    "cross_pool_inv_rank",
    "cross_beam_inv_rank",
    "cross_frag_balance",
    "cross_x_d_fg_vs_base",
    "cross_x_fg_excl_net_vs_base",
    "tan_to_pure_base1",
    "max_tan_beam5_other",
    "max_tan_pool15",
)

FORBIDDEN_CROSS_RANKER_COLS: frozenset[str] = frozenset(
    (
        "documentation",
        "documentation_z",
        "documentation_gap",
        "natural_likeness",
        "mass_error_ppm",
        "library_score",
        "analog_score",
        "rte_score",
        "fp_sep_score",
        "stage1_score",
        "r0_stage2_score",
        "z_base_rte",
        "z_base_fp_sep",
    )
)


class BeamCandidateProvenance(FrozenModel):
    """Pre-repair `ENS(wr1 + ws-fp4)` beam provenance for one base candidate connectivity key."""

    in_wr1: bool = False
    in_fp4: bool = False
    ens_zipf_rank: int = 999
    wr1_formula_rank: int = 999
    fp4_formula_rank: int = 999
    formula_prob: float = math.nan


class CrossCandidateInput(FrozenModel):
    """Candidate-level raw signals required to compute Option-Z `CrossArmDRanker` features."""

    connectivity_key: str
    smiles: str
    is_crossover: bool = False
    fg_score: float = math.nan
    fg_np: float = math.nan
    fg_gen: float = math.nan
    fg_pred_prec: float = math.nan
    fg_meas_rec: float = math.nan
    fg_idf_cosine: float = math.nan
    fg_min_scan: float = math.nan
    fg_excl_gain_vs_base: float = math.nan
    fg_excl_loss_vs_base: float = math.nan
    fg_excl_net_vs_base: float = math.nan
    dec_spectra: float = math.nan
    dec_formula: float = math.nan
    dec_net: float = math.nan
    ws_tokens: float = math.nan
    in_wr1: bool = False
    in_fp4: bool = False
    ens_zipf_rank: int = 999
    wr1_formula_rank: int = 999
    fp4_formula_rank: int = 999
    formula_prob: float = math.nan
    cross_pair_type: str = "none"
    cross_min_beam_rank: int = 99
    cross_min_pool_rank: int = 99
    cross_frag_balance: float = math.nan
    tan_to_pure_base1: float = math.nan
    max_tan_beam5_other: float = math.nan
    max_tan_pool15: float = math.nan


def _safe_z_anchored(arr: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
    """Population z-score anchored on `ref_mask` (fallback to all finite values when `ref_mask` has < 2 finite)."""
    out = np.zeros(len(arr), dtype=np.float64)
    ref_fin = ref_mask & np.isfinite(arr)
    all_fin = np.isfinite(arr)
    if not all_fin.any():
        return out
    vals = arr[ref_fin] if ref_fin.any() else arr[all_fin]
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    if sd <= 1e-8:
        return out
    out[all_fin] = (arr[all_fin] - mu) / sd
    return out


def _safe_dmax_anchored(arr: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
    """Difference `arr - max(arr[ref_mask])` (0.0 for non-finite entries)."""
    out = np.zeros(len(arr), dtype=np.float64)
    ref_fin = ref_mask & np.isfinite(arr)
    all_fin = np.isfinite(arr)
    if not all_fin.any():
        return out
    mx = float(np.max(arr[ref_fin])) if ref_fin.any() else float(np.max(arr[all_fin]))
    out[all_fin] = arr[all_fin] - mx
    return out


def _mol_z(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if not len(arr):
        return np.zeros(0, dtype=np.float64)
    sd = float(np.std(arr))
    return (arr - float(np.mean(arr))) / sd if sd > 1e-8 else np.zeros_like(arr)


def _inv_rank(flags: Sequence[bool], ranks: Sequence[int], *, max_rank: int, offset: float) -> np.ndarray:
    return np.asarray(
        [1.0 / (offset + rk) if (flag and rk < max_rank) else 0.0 for flag, rk in zip(flags, ranks, strict=True)],
        dtype=np.float64,
    )


def _pair_flag(candidates: Sequence[CrossCandidateInput], pair_type: str) -> np.ndarray:
    return np.asarray(
        [1.0 if (c.is_crossover and c.cross_pair_type == pair_type) else 0.0 for c in candidates],
        dtype=np.float64,
    )


def build_cross_arm_d_features(candidates: Sequence[CrossCandidateInput]) -> dict[str, np.ndarray]:
    """Compute all base-anchored, permutation-invariant Option-Z features for one molecule's candidate slate."""
    n = len(candidates)
    if n == 0:
        all_cols = set(CROSS_RANKER_LINEAR_COLS) | set(CROSS_RANKER_LGB_COLS)
        return {col: np.zeros(0, dtype=np.float64) for col in all_cols}

    is_c = np.asarray([1.0 if c.is_crossover else 0.0 for c in candidates], dtype=np.float64)
    is_base = [not c.is_crossover for c in candidates]
    is_cross = [bool(c.is_crossover) for c in candidates]
    base_mask = is_c == 0.0

    fg = np.asarray([c.fg_score for c in candidates], dtype=np.float64)
    fg_np = np.asarray([c.fg_np for c in candidates], dtype=np.float64)
    fg_gen = np.asarray([c.fg_gen for c in candidates], dtype=np.float64)
    prec = np.asarray([c.fg_pred_prec for c in candidates], dtype=np.float64)
    meas_rec = np.asarray([c.fg_meas_rec for c in candidates], dtype=np.float64)
    idf_cos = np.asarray([c.fg_idf_cosine for c in candidates], dtype=np.float64)
    min_scan = np.asarray([c.fg_min_scan for c in candidates], dtype=np.float64)
    excl_g = np.asarray([c.fg_excl_gain_vs_base for c in candidates], dtype=np.float64)
    excl_l = np.asarray([c.fg_excl_loss_vs_base for c in candidates], dtype=np.float64)
    excl_b = np.asarray([c.fg_excl_net_vs_base for c in candidates], dtype=np.float64)

    dec_s = np.asarray([c.dec_spectra for c in candidates], dtype=np.float64)
    dec_f = np.asarray([c.dec_formula for c in candidates], dtype=np.float64)
    dec_n = np.asarray([c.dec_net for c in candidates], dtype=np.float64)
    ws_tok = np.asarray(
        [c.ws_tokens if (math.isfinite(c.ws_tokens) and c.ws_tokens > 0.0) else math.nan for c in candidates],
        dtype=np.float64,
    )
    dec_net_per_tok = dec_n / ws_tok

    in_wr1 = np.asarray([1.0 if (not c.is_crossover and c.in_wr1) else 0.0 for c in candidates], dtype=np.float64)
    in_fp4 = np.asarray([1.0 if (not c.is_crossover and c.in_fp4) else 0.0 for c in candidates], dtype=np.float64)
    both_writers = in_wr1 * in_fp4

    zipf_inv = _inv_rank(is_base, [c.ens_zipf_rank for c in candidates], max_rank=900, offset=2.0)
    wr1_inv = _inv_rank(is_base, [c.wr1_formula_rank for c in candidates], max_rank=900, offset=2.0)
    fp4_inv = _inv_rank(is_base, [c.fp4_formula_rank for c in candidates], max_rank=900, offset=2.0)
    f_prob = np.asarray(
        [min(max(c.formula_prob, 1e-6), 1.0) if math.isfinite(c.formula_prob) else 1e-4 for c in candidates],
        dtype=np.float64,
    )
    log_formula_prob = np.log(f_prob)

    is_bxp = _pair_flag(candidates, "beamxpool")
    is_pxp = _pair_flag(candidates, "poolxpool")
    is_bxb = _pair_flag(candidates, "beamxbeam")
    cp_inv = _inv_rank(is_cross, [c.cross_min_pool_rank for c in candidates], max_rank=90, offset=1.0)
    cb_inv = _inv_rank(is_cross, [c.cross_min_beam_rank for c in candidates], max_rank=90, offset=1.0)
    frag_bal = np.asarray([c.cross_frag_balance if c.is_crossover else math.nan for c in candidates], dtype=np.float64)

    d_fg_max = _safe_dmax_anchored(fg, base_mask)
    d_prec_max = _safe_dmax_anchored(prec, base_mask)
    d_decn_max = _safe_dmax_anchored(dec_n, base_mask)
    d_decs_max = _safe_dmax_anchored(dec_s, base_mask)

    return {
        "fg_score": fg,
        "fg_np": fg_np,
        "fg_gen": fg_gen,
        "fg_pred_prec": prec,
        "fg_meas_rec": meas_rec,
        "fg_idf_cosine": idf_cos,
        "fg_min_scan": min_scan,
        "fg_excl_gain_vs_base": excl_g,
        "fg_excl_loss_vs_base": excl_l,
        "fg_excl_net_vs_base": excl_b,
        "dec_spectra": dec_s,
        "dec_formula": dec_f,
        "dec_net": dec_n,
        "dec_net_per_tok": dec_net_per_tok,
        "z_base_fg": _safe_z_anchored(fg, base_mask),
        "z_base_fg_np": _safe_z_anchored(fg_np, base_mask),
        "z_base_fg_gen": _safe_z_anchored(fg_gen, base_mask),
        "z_base_prec": _safe_z_anchored(prec, base_mask),
        "z_base_min_scan": _safe_z_anchored(min_scan, base_mask),
        "z_base_idf": _safe_z_anchored(idf_cos, base_mask),
        "z_base_dec_net": _safe_z_anchored(dec_n, base_mask),
        "z_base_dec_spec": _safe_z_anchored(dec_s, base_mask),
        "d_fg_vs_base_max": d_fg_max,
        "d_prec_vs_base_max": d_prec_max,
        "d_decn_vs_base_max": d_decn_max,
        "d_decs_vs_base_max": d_decs_max,
        "is_crossover": is_c,
        "in_wr1": in_wr1,
        "in_fp4": in_fp4,
        "both_writers": both_writers,
        "zipf_inv_rank": zipf_inv,
        "wr1_inv_rank": wr1_inv,
        "fp4_inv_rank": fp4_inv,
        "log_formula_prob": log_formula_prob,
        "is_cross_beamxpool": is_bxp,
        "is_cross_poolxpool": is_pxp,
        "is_cross_beamxbeam": is_bxb,
        "cross_pool_inv_rank": cp_inv,
        "cross_beam_inv_rank": cb_inv,
        "cross_frag_balance": frag_bal,
        "cross_x_d_fg_vs_base": is_c * d_fg_max,
        "cross_x_fg_excl_net_vs_base": is_c * np.nan_to_num(excl_b, nan=0.0),
        "tan_to_pure_base1": np.asarray([c.tan_to_pure_base1 for c in candidates], dtype=np.float64),
        "max_tan_beam5_other": np.asarray([c.max_tan_beam5_other for c in candidates], dtype=np.float64),
        "max_tan_pool15": np.asarray([c.max_tan_pool15 for c in candidates], dtype=np.float64),
    }


def _peak_metrics_vs_base(
    evidence: PeakEvidence | None,
    fg_scores: np.ndarray,
    base_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute scan-level and vs-base exclusive peak evidence from `PeakEvidence` (zero GPU cost)."""
    k = len(fg_scores)
    out = {
        "fg_meas_rec": np.full(k, math.nan, dtype=np.float64),
        "fg_idf_cosine": np.full(k, math.nan, dtype=np.float64),
        "fg_min_scan": np.full(k, math.nan, dtype=np.float64),
        "fg_excl_gain_vs_base": np.full(k, math.nan, dtype=np.float64),
        "fg_excl_loss_vs_base": np.full(k, math.nan, dtype=np.float64),
        "fg_excl_net_vs_base": np.full(k, math.nan, dtype=np.float64),
    }
    if evidence is None or k == 0 or not evidence.spectra:
        return out

    valid = np.asarray(evidence.generated[:k], dtype=bool)
    if not valid.any():
        return out

    base_valid = np.flatnonzero(base_mask[:k] & np.isfinite(fg_scores[:k]))
    base_lead = int(base_valid[int(np.argmax(fg_scores[base_valid]))]) if len(base_valid) else None

    n_scans = len(evidence.spectra)
    scan_cos = np.full((n_scans, k), math.nan, dtype=np.float64)
    scan_rec = np.full((n_scans, k), math.nan, dtype=np.float64)
    scan_idf = np.full((n_scans, k), math.nan, dtype=np.float64)
    scan_eg = np.full((n_scans, k), math.nan, dtype=np.float64)
    scan_el = np.full((n_scans, k), math.nan, dtype=np.float64)

    n_valid = int(valid.sum())
    for s_i, sp in enumerate(evidence.spectra):
        m = np.asarray(sp.shares, dtype=np.float64)
        lnd = np.asarray(evidence.landed[s_i], dtype=np.float64)[:k]
        m_sum = float(m.sum())
        if not len(m) or m_sum <= 0.0:
            continue
        m_norm = m / m_sum
        cos_v = np.sum(np.sqrt(np.maximum(m_norm[None, :] * lnd, 0.0)), axis=1)
        expl = lnd > 0.01
        rec_v = np.sum(m_norm[None, :] * expl, axis=1)

        df = np.sum(expl[valid], axis=0)
        idf_w = np.log((n_valid + 1.0) / (df + 1.0))
        m_idf = m_norm * idf_w
        if float(m_idf.sum()) > 1e-12:
            m_idf_norm = m_idf / float(m_idf.sum())
            idf_v = np.sum(np.sqrt(np.maximum(m_idf_norm[None, :] * lnd, 0.0)), axis=1)
        else:
            idf_v = cos_v

        scan_cos[s_i, valid] = cos_v[valid]
        scan_rec[s_i, valid] = rec_v[valid]
        scan_idf[s_i, valid] = idf_v[valid]
        if base_lead is not None:
            eb = expl[base_lead]
            scan_eg[s_i, valid] = np.sum(m_norm[None, :] * (expl[valid] & (~eb)[None, :]), axis=1)
            scan_el[s_i, valid] = np.sum(m_norm[None, :] * ((~expl[valid]) & eb[None, :]), axis=1)

    has_any = np.sum(np.isfinite(scan_cos), axis=0) > 0
    if has_any.any():
        out["fg_meas_rec"][has_any] = np.nanmean(scan_rec[:, has_any], axis=0)
        out["fg_idf_cosine"][has_any] = np.nanmean(scan_idf[:, has_any], axis=0)
        out["fg_min_scan"][has_any] = np.nanmin(scan_cos[:, has_any], axis=0)
        if base_lead is not None:
            eg_b = np.nanmean(scan_eg[:, has_any], axis=0)
            el_b = np.nanmean(scan_el[:, has_any], axis=0)
            out["fg_excl_gain_vs_base"][has_any] = eg_b
            out["fg_excl_loss_vs_base"][has_any] = el_b
            out["fg_excl_net_vs_base"][has_any] = eg_b - el_b
    return out


def extract_cross_arm_d_inputs(
    *,
    connectivity_keys: Sequence[str],
    smiles: Sequence[str],
    is_crossover: Sequence[bool],
    pure_untouched_scores: Sequence[float],
    ens_peak_result: EnsemblePeakResult | None,
    fg_pred_prec: Sequence[float],
    dec_spectra: Sequence[float],
    dec_formula: Sequence[float],
    dec_net: Sequence[float],
    ws_tokens: Sequence[float] | None = None,
    beam_provenance: Mapping[str, BeamCandidateProvenance] | None = None,
    cross_provenance: Mapping[str, tuple[str, int, int, float | None]] | None = None,
    pool_smiles: Sequence[str] = (),
) -> list[CrossCandidateInput]:
    """Assemble `CrossCandidateInput` records from a single Stage-2 evaluation pass (permutation-invariant)."""
    n = len(smiles)
    if not n:
        return []

    base_mask = np.asarray([not bool(flag) for flag in is_crossover], dtype=bool)
    if ens_peak_result is not None and ens_peak_result.scores is not None:
        fg_scores = np.asarray(ens_peak_result.scores, dtype=np.float64)
        fg_np = (
            np.asarray(ens_peak_result.member_scores[0], dtype=np.float64)
            if len(ens_peak_result.member_scores) > 0 and ens_peak_result.member_scores[0] is not None
            else np.full(n, math.nan)
        )
        fg_gen = (
            np.asarray(ens_peak_result.member_scores[1], dtype=np.float64)
            if len(ens_peak_result.member_scores) > 1 and ens_peak_result.member_scores[1] is not None
            else np.full(n, math.nan)
        )
        pk = _peak_metrics_vs_base(ens_peak_result.evidence, fg_scores, base_mask)
    else:
        fg_scores = np.full(n, math.nan)
        fg_np = np.full(n, math.nan)
        fg_gen = np.full(n, math.nan)
        pk = _peak_metrics_vs_base(None, fg_scores, base_mask)

    # Canonically order base candidates by `(-pure_untouched_score, ck, smiles)` so Tanimoto features are
    # 100% invariant to slate input permutation and strictly Option-Z RTE-free.
    base_indices = [i for i in range(n) if not is_crossover[i]]
    base_indices.sort(key=lambda i: (-float(pure_untouched_scores[i]), connectivity_keys[i], smiles[i]))

    cand_fps = [morgan2_fingerprint(s) for s in smiles]
    base_top5 = [(connectivity_keys[i], cand_fps[i]) for i in base_indices[:5] if cand_fps[i] is not None]
    base1_fp = cand_fps[base_indices[0]] if base_indices else None
    pool_fps = [fp for s in pool_smiles if (fp := morgan2_fingerprint(s)) is not None]

    b_prov = beam_provenance or {}
    c_prov = cross_provenance or {}
    out: list[CrossCandidateInput] = []
    for i in range(n):
        ck = connectivity_keys[i]
        smi = smiles[i]
        fp = cand_fps[i]
        tan_b1 = (
            float(DataStructs.TanimotoSimilarity(fp, base1_fp))
            if (fp is not None and base1_fp is not None)
            else math.nan
        )
        b5_fps = [bfp for bck, bfp in base_top5 if bck != ck]
        max_b5 = float(max(DataStructs.BulkTanimotoSimilarity(fp, b5_fps))) if (fp is not None and b5_fps) else math.nan
        max_p15 = (
            float(max(DataStructs.BulkTanimotoSimilarity(fp, pool_fps))) if (fp is not None and pool_fps) else math.nan
        )

        bm = b_prov.get(ck)
        cm = c_prov.get(ck)
        ptype, min_b_rk, min_p_rk, f_bal = cm if cm is not None else ("none", 99, 99, None)
        out.append(
            CrossCandidateInput(
                connectivity_key=ck,
                smiles=smi,
                is_crossover=bool(is_crossover[i]),
                fg_score=float(fg_scores[i]) if math.isfinite(fg_scores[i]) else math.nan,
                fg_np=float(fg_np[i]) if math.isfinite(fg_np[i]) else math.nan,
                fg_gen=float(fg_gen[i]) if math.isfinite(fg_gen[i]) else math.nan,
                fg_pred_prec=float(fg_pred_prec[i]) if math.isfinite(fg_pred_prec[i]) else math.nan,
                fg_meas_rec=float(pk["fg_meas_rec"][i]) if math.isfinite(pk["fg_meas_rec"][i]) else math.nan,
                fg_idf_cosine=float(pk["fg_idf_cosine"][i]) if math.isfinite(pk["fg_idf_cosine"][i]) else math.nan,
                fg_min_scan=float(pk["fg_min_scan"][i]) if math.isfinite(pk["fg_min_scan"][i]) else math.nan,
                fg_excl_gain_vs_base=(
                    float(pk["fg_excl_gain_vs_base"][i]) if math.isfinite(pk["fg_excl_gain_vs_base"][i]) else math.nan
                ),
                fg_excl_loss_vs_base=(
                    float(pk["fg_excl_loss_vs_base"][i]) if math.isfinite(pk["fg_excl_loss_vs_base"][i]) else math.nan
                ),
                fg_excl_net_vs_base=(
                    float(pk["fg_excl_net_vs_base"][i]) if math.isfinite(pk["fg_excl_net_vs_base"][i]) else math.nan
                ),
                dec_spectra=float(dec_spectra[i]) if math.isfinite(dec_spectra[i]) else math.nan,
                dec_formula=float(dec_formula[i]) if math.isfinite(dec_formula[i]) else math.nan,
                dec_net=float(dec_net[i]) if math.isfinite(dec_net[i]) else math.nan,
                ws_tokens=float(ws_tokens[i]) if (ws_tokens is not None and math.isfinite(ws_tokens[i])) else math.nan,
                in_wr1=bm.in_wr1 if bm is not None else False,
                in_fp4=bm.in_fp4 if bm is not None else False,
                ens_zipf_rank=bm.ens_zipf_rank if bm is not None else 999,
                wr1_formula_rank=bm.wr1_formula_rank if bm is not None else 999,
                fp4_formula_rank=bm.fp4_formula_rank if bm is not None else 999,
                formula_prob=bm.formula_prob if bm is not None else math.nan,
                cross_pair_type=ptype or "none",
                cross_min_beam_rank=int(min_b_rk),
                cross_min_pool_rank=int(min_p_rk),
                cross_frag_balance=float(f_bal) if f_bal is not None else math.nan,
                tan_to_pure_base1=tan_b1,
                max_tan_beam5_other=max_b5,
                max_tan_pool15=max_p15,
            )
        )
    return out


class CrossArmDRankerSpec(FrozenModel):
    """Self-contained JSON-serializable specification for `CrossArmDRanker`."""

    schema_version: int = 1
    linear_cols: tuple[str, ...] = CROSS_RANKER_LINEAR_COLS
    linear_mean: tuple[float, ...]
    linear_std: tuple[float, ...]
    linear_coef: tuple[float, ...]
    lgb_cols: tuple[str, ...] = CROSS_RANKER_LGB_COLS
    lgb_model_texts: tuple[str, ...]
    linear_weight: float = 0.6
    bxb_weak_penalty: float = 1.5
    bxb_fg_margin: float = 0.02
    notes: str = ""

    @model_validator(mode="after")
    def _validate_invariants(self) -> CrossArmDRankerSpec:
        if not (0.0 <= self.linear_weight <= 1.0):
            raise ValueError(f"linear_weight must lie in [0, 1], got {self.linear_weight!r}")
        if self.bxb_weak_penalty < 0.0:
            raise ValueError(f"bxb_weak_penalty must be >= 0, got {self.bxb_weak_penalty!r}")
        n_lin = len(self.linear_cols)
        if not n_lin or any(len(arr) != n_lin for arr in (self.linear_mean, self.linear_std, self.linear_coef)):
            raise ValueError("linear_cols, linear_mean, linear_std, and linear_coef must share non-zero length")
        if not self.lgb_cols or not self.lgb_model_texts:
            raise ValueError("lgb_cols and lgb_model_texts must be non-empty")
        leaked = (set(self.linear_cols) | set(self.lgb_cols)) & FORBIDDEN_CROSS_RANKER_COLS
        if leaked:
            raise ValueError(f"CrossArmDRankerSpec cannot contain forbidden/leaky/RTE columns: {sorted(leaked)}")
        for idx, text in enumerate(self.lgb_model_texts):
            if "bagging_by_query: 1" in text:
                raise ValueError(f"lgb_model_texts[{idx}] violates LightGBM 4.7.0 whole-query bagging rule")
        return self


class CrossArmDRanker:
    """Fork-safe pure-NumPy + LightGBM (`num_threads=1`) runtime for Option-Z `R0 U R_cross_only` ranking."""

    def __init__(self, spec: CrossArmDRankerSpec):
        self.spec = spec
        self.linear_mean = np.asarray(spec.linear_mean, dtype=np.float64)
        self.linear_std = np.where(np.asarray(spec.linear_std, dtype=np.float64) > 1e-6, spec.linear_std, 1.0)
        self.linear_coef = np.asarray(spec.linear_coef, dtype=np.float64)
        self.boosters = tuple(lgb.Booster(model_str=text) for text in spec.lgb_model_texts)
        for idx, booster in enumerate(self.boosters):
            if tuple(booster.feature_name()) != spec.lgb_cols:
                raise ValueError(f"lgb booster[{idx}] feature_name does not match spec.lgb_cols")

    def score_feature_dict(self, features: Mapping[str, np.ndarray]) -> np.ndarray:
        """Compute calibrated Arm-D scores `[N]` for one molecule's candidate feature dict."""
        first = next(iter(features.values()), None)
        n = len(first) if first is not None else 0
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        x_lin_raw = np.column_stack([np.asarray(features[c], dtype=np.float64) for c in self.spec.linear_cols])
        x_lin_raw = np.nan_to_num(x_lin_raw, nan=0.0, posinf=0.0, neginf=0.0)
        x_lin = np.clip((x_lin_raw - self.linear_mean) / self.linear_std, -8.0, 8.0)
        s_lin = x_lin @ self.linear_coef

        x_lgb = np.ascontiguousarray(
            np.column_stack([np.asarray(features[c], dtype=np.float64) for c in self.spec.lgb_cols]),
            dtype=np.float32,
        )
        s_lgb = np.mean(
            [b.predict(x_lgb, raw_score=True, num_threads=1) for b in self.boosters],
            axis=0,
            dtype=np.float64,
        )

        w = self.spec.linear_weight
        scores = w * _mol_z(s_lin) + (1.0 - w) * _mol_z(s_lgb)
        if self.spec.bxb_weak_penalty > 0.0:
            is_bxb = np.asarray(features["is_cross_beamxbeam"], dtype=np.float64) >= 0.5
            d_fg = np.asarray(features["d_fg_vs_base_max"], dtype=np.float64)
            weak_bxb = is_bxb & np.isfinite(d_fg) & (d_fg <= self.spec.bxb_fg_margin)
            scores = np.where(weak_bxb, scores - self.spec.bxb_weak_penalty, scores)
        return np.asarray(scores, dtype=np.float64)

    def score_candidates(self, candidates: Sequence[CrossCandidateInput]) -> np.ndarray:
        """Compute calibrated Arm-D scores `[N]` from raw `CrossCandidateInput` entries."""
        if not candidates:
            return np.zeros(0, dtype=np.float64)
        return self.score_feature_dict(build_cross_arm_d_features(candidates))

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.spec.model_dump(mode="json")), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> CrossArmDRanker:
        spec = CrossArmDRankerSpec.model_validate_json(path.read_text(encoding="utf-8"))
        return cls(spec)


def _filter_active_queries(
    y: np.ndarray,
    group_sizes: Sequence[int],
    query_weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sizes = np.asarray(group_sizes, dtype=np.int64)
    offsets = query_offsets(sizes)
    q_weights = (
        np.ones(len(sizes), dtype=np.float64) if query_weights is None else np.asarray(query_weights, dtype=np.float64)
    )
    if len(q_weights) != len(sizes):
        raise ValueError("query_weights length must equal len(group_sizes)")

    keep_rows: list[np.ndarray] = []
    keep_sizes: list[int] = []
    keep_weights: list[float] = []
    for q_idx, sz in enumerate(sizes):
        lo = int(offsets[q_idx])
        hi = lo + int(sz)
        yq = y[lo:hi]
        pos = float((yq > 0.0).sum())
        if sz < 2 or pos <= 0.0 or pos >= sz:
            continue
        w = float(q_weights[q_idx])
        if not math.isfinite(w) or w <= 0.0:
            continue
        keep_rows.append(np.arange(lo, hi, dtype=np.int64))
        keep_sizes.append(int(sz))
        keep_weights.append(w)

    if not keep_rows:
        raise ValueError("training requires at least one active query with both positives and negatives")
    act_weights = np.asarray(keep_weights, dtype=np.float64)
    act_weights /= float(np.mean(act_weights))
    return np.concatenate(keep_rows), np.asarray(keep_sizes, dtype=np.int64), act_weights


def train_l2_listwise_linear(
    x_raw: np.ndarray,
    y: np.ndarray,
    group_sizes: Sequence[int],
    *,
    l2: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit convex L2-regularized query-level listwise softmax weights `(mean, std, coef)`."""
    row_idx, act_sizes, _ = _filter_active_queries(y, group_sizes, None)
    x_act = np.nan_to_num(np.asarray(x_raw[row_idx], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_act = np.asarray(y[row_idx], dtype=np.float64)

    mu = np.mean(x_act, axis=0)
    sd = np.std(x_act, axis=0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    x_norm = np.clip((x_act - mu) / sd, -8.0, 8.0)

    offsets = query_offsets(act_sizes)
    slices = [(int(offsets[q]), int(offsets[q] + act_sizes[q])) for q in range(len(act_sizes))]
    n_q = len(slices)

    def _loss_grad(coef: np.ndarray) -> tuple[float, np.ndarray]:
        scores = x_norm @ coef
        loss = 0.0
        grad_s = np.zeros_like(scores)
        for lo, hi in slices:
            yq = y_act[lo:hi]
            ysum = float(yq.sum())
            target = yq / ysum
            s = scores[lo:hi]
            s_shift = s - float(np.max(s))
            exp_s = np.exp(s_shift)
            probs = exp_s / float(np.sum(exp_s))
            loss -= float(np.sum(target * np.log(np.clip(probs, 1e-12, 1.0))))
            grad_s[lo:hi] = (probs - target) / n_q
        loss = loss / n_q + 0.5 * (l2 / n_q) * float(np.sum(coef * coef))
        grad = x_norm.T @ grad_s + (l2 / n_q) * coef
        return loss, grad

    res = minimize(_loss_grad, np.zeros(x_norm.shape[1], dtype=np.float64), jac=True, method="L-BFGS-B")
    return mu, sd, np.asarray(res.x, dtype=np.float64)


def train_lgb_mrr_bagged(
    x_lgb: np.ndarray,
    y: np.ndarray,
    group_sizes: Sequence[int],
    feature_names: tuple[str, ...] = CROSS_RANKER_LGB_COLS,
    *,
    query_weights: np.ndarray | None = None,
    seeds: Sequence[int] = (0, 1, 2, 3, 4, 5, 6),
    num_boost_round: int = 150,
    max_depth: int = 2,
    num_leaves: int = 4,
    min_data_in_leaf: int = 50,
    learning_rate: float = 0.03,
    lambda_l2: float = 30.0,
    feature_fraction: float = 0.8,
    query_subsample: float = 0.8,
    mrr_alpha: float = 1.0,
    num_threads: int = 1,
) -> tuple[str, ...]:
    """Fit Python whole-query-bagged shallow LightGBM (`listwise_mrr`) boosters (NEVER C++ `bagging_by_query`)."""
    if not seeds:
        raise ValueError("train_lgb_mrr_bagged requires at least one seed")
    row_idx, act_sizes, act_weights = _filter_active_queries(y, group_sizes, query_weights)
    x_act = np.ascontiguousarray(x_lgb[row_idx], dtype=np.float32)
    y_act = np.asarray(y[row_idx], dtype=np.float32)

    texts: list[str] = []
    for seed in seeds:
        q_idx, bag_rows = subsample_query_groups(act_sizes, fraction=query_subsample, seed=int(seed) + 101)
        m_sizes = act_sizes[q_idx]
        m_weights = act_weights[q_idx]
        ds = lgb.Dataset(
            np.ascontiguousarray(x_act[bag_rows], dtype=np.float32),
            label=y_act[bag_rows],
            feature_name=list(feature_names),
            free_raw_data=False,
        )
        params: dict[str, Any] = {
            "num_leaves": num_leaves,
            "max_depth": max_depth,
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
            "objective": mrr_listwise_softmax_fobj(m_sizes, m_weights, mrr_alpha=mrr_alpha, top_k=25),
        }
        booster = lgb.train(params, ds, num_boost_round=num_boost_round)
        texts.append(booster.model_to_string())
    return tuple(texts)


def train_cross_arm_d_ranker(
    x_linear: np.ndarray,
    x_lgb: np.ndarray,
    y: np.ndarray,
    group_sizes: Sequence[int],
    *,
    linear_cols: tuple[str, ...] = CROSS_RANKER_LINEAR_COLS,
    lgb_cols: tuple[str, ...] = CROSS_RANKER_LGB_COLS,
    query_weights: np.ndarray | None = None,
    linear_l2: float = 8.0,
    linear_weight: float = 0.6,
    bxb_weak_penalty: float = 1.5,
    bxb_fg_margin: float = 0.02,
    seeds: Sequence[int] = (0, 1, 2, 3, 4, 5, 6),
    num_boost_round: int = 150,
    max_depth: int = 2,
    num_leaves: int = 4,
    min_data_in_leaf: int = 50,
    lambda_l2: float = 30.0,
    notes: str = "",
) -> CrossArmDRanker:
    """Train a complete `CrossArmDRanker` (`A_Rich` L2 listwise + `B1_mrr_d2_slim` LightGBM + `G_bxb` guard)."""
    mu, sd, coef = train_l2_listwise_linear(x_linear, y, group_sizes, l2=linear_l2)
    lgb_texts = train_lgb_mrr_bagged(
        x_lgb,
        y,
        group_sizes,
        feature_names=lgb_cols,
        query_weights=query_weights,
        seeds=seeds,
        num_boost_round=num_boost_round,
        max_depth=max_depth,
        num_leaves=num_leaves,
        min_data_in_leaf=min_data_in_leaf,
        lambda_l2=lambda_l2,
    )
    spec = CrossArmDRankerSpec(
        linear_cols=linear_cols,
        linear_mean=tuple(float(v) for v in mu),
        linear_std=tuple(float(v) for v in sd),
        linear_coef=tuple(float(v) for v in coef),
        lgb_cols=lgb_cols,
        lgb_model_texts=lgb_texts,
        linear_weight=linear_weight,
        bxb_weak_penalty=bxb_weak_penalty,
        bxb_fg_margin=bxb_fg_margin,
        notes=notes,
    )
    return CrossArmDRanker(spec)
