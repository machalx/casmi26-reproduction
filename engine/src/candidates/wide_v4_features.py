
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import lightgbm as lgb
import numpy as np
from pydantic import ConfigDict

from src.candidates.analog_max_evidence import MoleculeAnalogs
from src.candidates.analog_struct_features import (
    ANALOG_STRUCT_COLS,
    AnalogStructConfig,
    _formula_z_and_lead,
    _margin_to_best_other,
    _slate_z,
    analog_struct_feature_matrix,
)
from src.candidates.datamodels import (
    FormulaScoringConfig,
    MassEvidence,
    PooledCandidate,
    ReferenceReadings,
)
from src.candidates.formula_spectrum_scorer import FormulaSpectrumScorer
from src.candidates.peak_reader import PEAKS
from src.candidates.selector_rank_correction import (
    _cached_smiles_formula,
    _formula_group_arrays,
    feature_columns_for,
    rank_features_for,
)
from src.candidates.set_reranker import NumpySetReranker, SerializedSetReranker
from src.chem.adduct import adduct_named
from src.chem.fingerprint import StructureFingerprinter
from src.chem.formula import FORMULA_ELEMENTS, smiles_formula_vector
from src.chem.fragment_formula import FragmentExplainer
from src.common.datamodels import FrozenModel
from src.forward.datamodels import PeakEvidence
from src.spectra.datamodels import ElementSignConfig, Spectrum
from src.spectra.element_signs import ElementSignReader, _finite_peaks

WIDE_V4_EVIDENCE_SET = "wide-v4"
WIDE_V4_5_EVIDENCE_SET = "wide-v4.5"

AFF_SEL_COLS = (
    "raw_sel_z",
    "raw_sel_gap_norm",
    "raw_sel_margin_norm",
    "raw_sel_formula_lead",
    "spec_sel_z",
    "spec_sel_gap_norm",
    "spec_sel_formula_lead",
    "pr_z",
    "pr_gap_norm",
    "pr_formula_lead",
)

LANDED_COLS = (
    "fg_pred_prec",
    "fg_meas_rec",
    "fg_idf_cosine",
    "fg_excl_gain",
    "fg_excl_loss",
    "fg_excl_net",
    "fg_min_scan",
    "fg_scan_spread",
    "fg_pred_prec_fmargin",
    "fg_idf_cosine_fmargin",
    "fg_meas_rec_fmargin",
    "fg_min_scan_fmargin",
)

FORMULA_PHYSICS_COLS = (
    "formula_explained",
    "formula_explained_gap",
    "formula_log_ways",
    "cl_br_iso_ratio",
    "br_neg_ion",
)

CROSS_MODAL_COLS = (
    "tri_rte_sep_fg_z",
    "quad_rte_sep_fg_dec_z",
    "tri_formula_z",
    "quad_formula_z",
    "lib_margin_other",
    "slate_max_lib",
    "slate_second_lib",
    "is_lib_leader",
)

RR_FEATURE_COLS = (
    "rr_matched_log",
    "rr_entropy",
    "rr_query_explained",
    "rr_top3_covered",
    "rr_few_pairs",
    "rr_named_twice",
    "rr_gap",
    "leader_top3_covered",
    "leader_few_pairs",
)

FG2_RTR_COLS = (
    "fg_np_z",
    "fg_gen_z",
    "fg2_min",
    "fg2_min_z",
    "fg2_min_formula_z",
    "fg2_spread",
    "fg_pred_prec_new",
    "fg_pred_prec_new_z",
    "fg_excl_net_new",
    "fg_excl_net_new_z",
    "rtr_d2z_z",
    "rtr_d2z_group_lead",
    "rtr_d2z_formula_z",
    "rtr_d2z_formula_lead",
    "rtr_d2z_margin_other",
    "rtr_minus_rte_z",
    "rtr_available",
    "penta_with_rtr_z",
    "penta_formula_z",
)

DOC_COLS = ("documentation", "documentation_z", "documentation_formula_lead")

WIDE_V4_DOCFREE_COLS: tuple[str, ...] = (
    *feature_columns_for("wide-v2"),
    *AFF_SEL_COLS,
    *LANDED_COLS,
    *FORMULA_PHYSICS_COLS,
    *CROSS_MODAL_COLS,
    *RR_FEATURE_COLS,
    *FG2_RTR_COLS,
)
WIDE_V4_FULL_COLS: tuple[str, ...] = (*WIDE_V4_DOCFREE_COLS, *DOC_COLS)
WIDE_V4_5_DOCFREE_COLS: tuple[str, ...] = (*WIDE_V4_DOCFREE_COLS, *ANALOG_STRUCT_COLS)
WIDE_V4_5_FULL_COLS: tuple[str, ...] = (*WIDE_V4_5_DOCFREE_COLS, *DOC_COLS)
_ALLOWED_COMPOSITE_SCHEMAS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (WIDE_V4_FULL_COLS, WIDE_V4_DOCFREE_COLS),
    (WIDE_V4_5_FULL_COLS, WIDE_V4_5_DOCFREE_COLS),
)
_COL_INDEX = {name: i for i, name in enumerate(WIDE_V4_FULL_COLS)}
_DOCFREE_INDICES = np.asarray([_COL_INDEX[c] for c in WIDE_V4_DOCFREE_COLS], dtype=np.int64)

_FORMULA_SCORER = FormulaSpectrumScorer(FragmentExplainer(), FormulaScoringConfig())
_SIGN_CONFIG = ElementSignConfig()
_SIGN_READER = ElementSignReader(_SIGN_CONFIG)


class WideV4CompositeSpec(FrozenModel):
    """Self-contained JSON-serializable `wide-v4` 2-regime composite stored inside `FittedRankCorrection`."""

    full_columns: tuple[str, ...]
    docfree_columns: tuple[str, ...]
    weights_nolib: dict[str, float]
    weights_lib: dict[str, float]
    gate_lo: float = 0.55
    gate_hi: float = 0.80
    gate_few_atten: float = 0.5
    lgb_members: dict[str, tuple[str, ...]]
    set_reranker: SerializedSetReranker


class WideV4ShortlistInputs(FrozenModel):
    """Shortlist-aligned runtime inputs for one molecule's `K <= 50` finalists."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    raw_selector_score: np.ndarray
    spectral_selector_score: np.ndarray
    peak_reader_score: np.ndarray
    spectra: Sequence[Spectrum]
    peak_evidence: PeakEvidence | None = None
    fg_np_score: np.ndarray | None = None
    fg_gen_score: np.ndarray | None = None
    fg_pred_prec_new: np.ndarray | None = None
    fg_excl_net_new: np.ndarray | None = None
    rtr_d2z_score: np.ndarray | None = None
    base_rte_score: np.ndarray | None = None
    reference_readings: Mapping[str, ReferenceReadings] | None = None
    molecule_analogs: MoleculeAnalogs | Sequence[tuple[str, float]] | None = None
    structure_fingerprinter: StructureFingerprinter | None = None


def _affine_stats(arr: np.ndarray, f_arrays: list[np.ndarray], *, with_margin: bool = False) -> tuple[np.ndarray, ...]:
    """Strictly positive-affine-invariant per-molecule stats: `f(alpha * s + c) == f(s)` for all `alpha > 0, c in R`."""
    n = len(arr)
    z = np.full(n, np.nan, dtype=np.float64)
    gap_n = np.full(n, np.nan, dtype=np.float64)
    marg_n = np.full(n, np.nan, dtype=np.float64)
    flead = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if not valid.any():
        return (z, gap_n, marg_n, flead) if with_margin else (z, gap_n, flead)
    v = arr[valid]
    std = float(v.std())
    if std <= 1e-12:
        z[valid] = 0.0
        gap_n[valid] = 0.0
        if with_margin:
            marg_n[valid] = 0.0
        flead[valid] = 0.0
        return (z, gap_n, marg_n, flead) if with_margin else (z, gap_n, flead)

    s_max = float(v.max())
    z[valid] = (v - float(v.mean())) / std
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


def _group_lead_by_tags(values: np.ndarray, group_tags: list[str]) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    by_g: dict[str, list[int]] = {}
    for i, tag in enumerate(group_tags):
        by_g.setdefault(tag, []).append(i)
    for idxs in by_g.values():
        pos = np.asarray(idxs, dtype=np.int64)
        v = values[pos]
        fin = np.isfinite(v)
        if fin.any():
            out[pos[fin]] = v[fin] - float(v[fin].max())
    return out


def peak_evidence_prec_excl_net(
    scores: np.ndarray | None,
    evidence: PeakEvidence | None,
    share_floor: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(fg_pred_prec_new, fg_excl_net_new)` from `PeakEvidence` (matching `frozen_pool_rescore.py`)."""
    if scores is None or evidence is None or not evidence.spectra:
        n = 0 if scores is None else len(scores)
        return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)
    n = len(scores)
    by_cond: dict[object, list[int]] = {}
    for s_i, sp in enumerate(evidence.spectra):
        by_cond.setdefault(sp.condition, []).append(s_i)
    groups = list(by_cond.values())
    n_scans = len(evidence.spectra)
    prec_per_scan = [evidence.landed[s].sum(axis=1) for s in range(n_scans)]

    def _cmean(vals: list[float]) -> float:
        return float(np.mean([np.mean([vals[s] for s in grp]) for grp in groups]))

    fg_pred_prec = np.asarray(
        [_cmean([float(prec_per_scan[s][i]) for s in range(n_scans)]) for i in range(n)],
        dtype=np.float64,
    )
    valid_scores = np.flatnonzero(np.isfinite(scores))
    if not len(valid_scores):
        return fg_pred_prec, np.full(n, np.nan, dtype=np.float64)
    leader = int(valid_scores[int(np.argmax(scores[valid_scores]))])
    explained = [evidence.landed[s] > share_floor for s in range(n_scans)]
    measured_shares = [np.asarray(evidence.spectra[s].shares, dtype=np.float64) for s in range(n_scans)]
    fg_excl_net = np.empty(n, dtype=np.float64)
    for i in range(n):
        per_scan_net: list[float] = []
        for s in range(n_scans):
            cand_e = explained[s][i]
            lead_e = explained[s][leader]
            ms = measured_shares[s]
            per_scan_net.append(float(ms[cand_e & ~lead_e].sum()) - float(ms[lead_e & ~cand_e].sum()))
        fg_excl_net[i] = _cmean(per_scan_net)
    return fg_pred_prec, fg_excl_net


def _peak_evidence_features(
    peak_evidence: PeakEvidence | None,
    k: int,
    f_arrays: list[np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute top-16 peak-level `PeakEvidence` decomposition aligned bit-exact with offline `kept_landed`."""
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
            order = sorted(v_grp, key=lambda p: cos_v[p], reverse=True)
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


def _soft_element_signs(spectra: Sequence[Spectrum]) -> tuple[float, float]:
    iso_ratio = 0.0
    br_share = 0.0
    cfg = _SIGN_CONFIG
    for spec in spectra:
        mzs, ints = _finite_peaks(spec)
        if not len(mzs):
            continue
        max_i = float(ints.max())
        if max_i <= 0.0:
            continue
        if spec.adduct in cfg.partner_adducts:
            prec = _SIGN_READER._strongest_near(mzs, ints, spec.precursor_mz)
            if prec is not None and ints[prec] >= cfg.precursor_share * max_i:
                part = _SIGN_READER._strongest_near(mzs, ints, mzs[prec] + cfg.partner_shift)
                if part is not None:
                    iso_ratio = max(iso_ratio, float(min(ints[part] / ints[prec], 2.0)))
        if spec.adduct in cfg.bromide_adducts:
            near = np.abs(mzs - cfg.bromide_mz) <= cfg.bromide_tolerance
            if near.any():
                br_share = max(br_share, float(ints[near].max() / max_i))
    return iso_ratio, br_share


def _formula_physics(
    spectra: Sequence[Spectrum],
    smiles_list: Sequence[str | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k = len(smiles_list)
    f_expl = np.full(k, np.nan, dtype=np.float64)
    f_gap = np.full(k, np.nan, dtype=np.float64)
    f_lways = np.full(k, np.nan, dtype=np.float64)
    cl_br = np.zeros(k, dtype=np.float64)
    br_ion = np.zeros(k, dtype=np.float64)
    if not k or not spectra:
        return f_expl, f_gap, f_lways, cl_br, br_ion

    iso_ratio, br_share = _soft_element_signs(spectra)
    cl_idx = FORMULA_ELEMENTS.index("Cl")
    br_idx = FORMULA_ELEMENTS.index("Br")

    uniq_vecs: dict[str, np.ndarray] = {}
    cand_form: list[str | None] = []
    for i, sm in enumerate(smiles_list):
        f_str = _cached_smiles_formula(sm) if isinstance(sm, str) and sm else None
        cand_form.append(f_str)
        if f_str is None:
            continue
        vec = uniq_vecs.get(f_str)
        if vec is None:
            v = smiles_formula_vector(sm)
            if v is not None:
                vec = v
                uniq_vecs[f_str] = v
        if vec is not None:
            if vec[cl_idx] > 0 or vec[br_idx] > 0:
                cl_br[i] = iso_ratio
            if vec[br_idx] > 0:
                br_ion[i] = br_share

    if uniq_vecs:
        try:
            adduct_objs = tuple(adduct_named(s.adduct) for s in spectra)
            ev = MassEvidence(
                molecule_id="",
                spectra=tuple(spectra),
                measured_spectra=tuple(spectra),
                adducts=adduct_objs,
                neutral_masses=tuple(0.0 for _ in spectra),
            )
            f_keys = list(uniq_vecs.keys())
            f_mat = np.vstack([uniq_vecs[fk] for fk in f_keys])
            fs = _FORMULA_SCORER.scores(ev, f_mat)
            expl_map = dict(zip(f_keys, fs.explained, strict=True))
            lways_map = dict(zip(f_keys, fs.log_ways, strict=True))
            for i, f_str in enumerate(cand_form):
                if f_str in expl_map:
                    f_expl[i] = float(expl_map[f_str])
                    f_lways[i] = float(lways_map[f_str])
        except Exception:
            pass

    fin = np.isfinite(f_expl)
    if fin.any():
        f_gap[fin] = f_expl[fin] - float(f_expl[fin].max())
    return f_expl, f_gap, f_lways, cl_br, br_ion


def wide_v4_feature_matrix(
    candidates: Sequence[PooledCandidate],
    inputs: WideV4ShortlistInputs,
) -> tuple[np.ndarray, float, float]:
    """Compute the exact `[K, 113]` strictly affine-invariant `wide-v4` (`View 2A`) feature matrix for one
    molecule's shortlisted candidates in selector order, plus `(leader_top3_covered, leader_few_pairs)`."""
    k = len(candidates)
    mat = np.full((k, len(WIDE_V4_FULL_COLS)), np.nan, dtype=np.float64)
    if not k:
        return mat, 0.0, 0.0

    # Replace `fragment_explanation` with 2-FG mean when member scores are provided so base `wide-v2` columns
    # (`fragment_explanation*`) match `View 2A` 1-to-1!
    fg_np = (
        np.asarray(inputs.fg_np_score, dtype=np.float64)
        if inputs.fg_np_score is not None
        else np.full(k, np.nan, dtype=np.float64)
    )
    fg_gen = (
        np.asarray(inputs.fg_gen_score, dtype=np.float64)
        if inputs.fg_gen_score is not None
        else np.full(k, np.nan, dtype=np.float64)
    )
    both2 = np.isfinite(fg_np) & np.isfinite(fg_gen)
    fg2_mean = np.where(both2, 0.5 * (fg_np + fg_gen), np.where(np.isfinite(fg_np), fg_np, fg_gen))
    if np.isfinite(fg2_mean).any():
        eff_cands = [
            c.model_copy(update={"fragment_explanation": float(fg2_mean[i]) if np.isfinite(fg2_mean[i]) else None})
            for i, c in enumerate(candidates)
        ]
    else:
        eff_cands = list(candidates)

    # 1. Exact `wide-v2` 47 columns (0..46)
    v2_mat = rank_features_for(eff_cands, "wide-v2")
    mat[:, : v2_mat.shape[1]] = v2_mat

    smiles_list = [c.smiles for c in eff_cands]
    f_arrays = _formula_group_arrays(smiles_list)

    # 2. Strictly affine-invariant unmasked selector features (47..56)
    r_z, r_g, r_m, r_fl = _affine_stats(
        np.asarray(inputs.raw_selector_score, dtype=np.float64), f_arrays, with_margin=True
    )
    s_z, s_g, s_fl = _affine_stats(
        np.asarray(inputs.spectral_selector_score, dtype=np.float64), f_arrays, with_margin=False
    )
    p_z, p_g, p_fl = _affine_stats(np.asarray(inputs.peak_reader_score, dtype=np.float64), f_arrays, with_margin=False)
    for name, vec in (
        ("raw_sel_z", r_z),
        ("raw_sel_gap_norm", r_g),
        ("raw_sel_margin_norm", r_m),
        ("raw_sel_formula_lead", r_fl),
        ("spec_sel_z", s_z),
        ("spec_sel_gap_norm", s_g),
        ("spec_sel_formula_lead", s_fl),
        ("pr_z", p_z),
        ("pr_gap_norm", p_g),
        ("pr_formula_lead", p_fl),
    ):
        mat[:, _COL_INDEX[name]] = vec

    # 3. Peak-level `PeakEvidence` decomposition + within-formula margins (57..68)
    lnd = _peak_evidence_features(inputs.peak_evidence, k, f_arrays)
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
        mat[:, _COL_INDEX[name]] = vec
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
        mat[:, _COL_INDEX[dst_name]] = fm

    # 4. Mass-error-free `FormulaSpectrumScorer` + soft `ElementSigns` (69..73)
    f_expl, f_gap, f_lways, cl_br, br_ion = _formula_physics(inputs.spectra, smiles_list)
    mat[:, _COL_INDEX["formula_explained"]] = f_expl
    mat[:, _COL_INDEX["formula_explained_gap"]] = f_gap
    mat[:, _COL_INDEX["formula_log_ways"]] = f_lways
    mat[:, _COL_INDEX["cl_br_iso_ratio"]] = cl_br
    mat[:, _COL_INDEX["br_neg_ion"]] = br_ion


    z_tw = np.nan_to_num(mat[:, _COL_INDEX["tower_score_z"]], nan=0.0)
    z_fp = np.nan_to_num(mat[:, _COL_INDEX["fingerprint_separation_score_z"]], nan=0.0)
    z_fg = np.nan_to_num(mat[:, _COL_INDEX["fragment_explanation_z"]], nan=0.0)
    z_dn = np.nan_to_num(mat[:, _COL_INDEX["decoder_net_z"]], nan=0.0)
    mat[:, _COL_INDEX["tri_rte_sep_fg_z"]] = z_tw + z_fp + z_fg
    mat[:, _COL_INDEX["quad_rte_sep_fg_dec_z"]] = z_tw + z_fp + z_fg + z_dn

    fz_tw = np.nan_to_num(mat[:, _COL_INDEX["tower_score_formula_z"]], nan=0.0)
    fz_fp = np.nan_to_num(mat[:, _COL_INDEX["fingerprint_separation_score_formula_z"]], nan=0.0)
    fz_fg = np.nan_to_num(mat[:, _COL_INDEX["fragment_explanation_formula_z"]], nan=0.0)
    fz_dn = np.nan_to_num(mat[:, _COL_INDEX["decoder_net_formula_z"]], nan=0.0)
    mat[:, _COL_INDEX["tri_formula_z"]] = fz_tw + fz_fp + fz_fg
    mat[:, _COL_INDEX["quad_formula_z"]] = fz_tw + fz_fp + fz_fg + fz_dn

    lib_arr = mat[:, _COL_INDEX["library_score"]]
    mat[:, _COL_INDEX["lib_margin_other"]] = _margin_to_best_other(lib_arr)
    fin_lib = np.sort(lib_arr[np.isfinite(lib_arr)])[::-1]
    m1 = float(fin_lib[0]) if len(fin_lib) >= 1 else 0.0
    m2 = float(fin_lib[1]) if len(fin_lib) >= 2 else 0.0
    mat[:, _COL_INDEX["slate_max_lib"]] = m1
    mat[:, _COL_INDEX["slate_second_lib"]] = m2
    mat[:, _COL_INDEX["is_lib_leader"]] = (
        (np.isfinite(lib_arr) & (lib_arr >= m1 - 1e-12)).astype(np.float64) if m1 >= 0.8 else np.zeros(k)
    )

    # 6. Soft `ReferenceReadings` quality features (82..90)
    rr_map = inputs.reference_readings or {}
    rr_matched = np.zeros(k, dtype=np.float64)
    rr_ent = np.full(k, np.nan, dtype=np.float64)
    rr_qexp = np.full(k, np.nan, dtype=np.float64)
    rr_top3 = np.full(k, np.nan, dtype=np.float64)
    rr_few = np.zeros(k, dtype=np.float64)
    rr_nt = np.zeros(k, dtype=np.float64)
    rr_gap = np.full(k, np.nan, dtype=np.float64)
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

    l_top3 = 0.0
    l_few = 0.0
    fin_idx = np.flatnonzero(np.isfinite(lib_arr))
    if len(fin_idx):
        bi = int(fin_idx[int(np.argmax(lib_arr[fin_idx]))])
        l_top3 = float(rr_top3[bi]) if np.isfinite(rr_top3[bi]) else 0.0
        l_few = float(rr_few[bi]) if np.isfinite(rr_few[bi]) else 0.0

    mat[:, _COL_INDEX["rr_matched_log"]] = rr_matched
    mat[:, _COL_INDEX["rr_entropy"]] = rr_ent
    mat[:, _COL_INDEX["rr_query_explained"]] = rr_qexp
    mat[:, _COL_INDEX["rr_top3_covered"]] = rr_top3
    mat[:, _COL_INDEX["rr_few_pairs"]] = rr_few
    mat[:, _COL_INDEX["rr_named_twice"]] = rr_nt
    mat[:, _COL_INDEX["rr_gap"]] = rr_gap
    mat[:, _COL_INDEX["leader_top3_covered"]] = l_top3
    mat[:, _COL_INDEX["leader_few_pairs"]] = l_few

    # 7. Per-member 2-FG + `fg_pred_prec/excl_net` + `rtr-d2z` features (91..109)
    fg2_min = np.where(both2, np.minimum(fg_np, fg_gen), np.where(np.isfinite(fg_np), fg_np, fg_gen))
    fg2_spread = np.where(both2, np.abs(fg_np - fg_gen), np.nan)
    fg2_min_fz, _ = _formula_z_and_lead(fg2_min, f_arrays)
    prec_new = (
        np.asarray(inputs.fg_pred_prec_new, dtype=np.float64)
        if inputs.fg_pred_prec_new is not None
        else lnd["fg_pred_prec"]
    )
    excl_new = np.asarray(inputs.fg_excl_net_new, dtype=np.float64) if inputs.fg_excl_net_new is not None else excl_net
    rtr = (
        np.asarray(inputs.rtr_d2z_score, dtype=np.float64)
        if inputs.rtr_d2z_score is not None
        else np.full(k, np.nan, dtype=np.float64)
    )
    gtags = ["+".join(sorted(g.value for g in c.groups)) for c in eff_cands]
    rtr_z = _slate_z(rtr)
    rtr_gl = _group_lead_by_tags(rtr, gtags)
    rtr_fz, rtr_fl = _formula_z_and_lead(rtr, f_arrays)
    rtr_m = _margin_to_best_other(rtr)

    mat[:, _COL_INDEX["fg_np_z"]] = _slate_z(fg_np)
    mat[:, _COL_INDEX["fg_gen_z"]] = _slate_z(fg_gen)
    mat[:, _COL_INDEX["fg2_min"]] = fg2_min
    mat[:, _COL_INDEX["fg2_min_z"]] = _slate_z(fg2_min)
    mat[:, _COL_INDEX["fg2_min_formula_z"]] = fg2_min_fz
    mat[:, _COL_INDEX["fg2_spread"]] = fg2_spread
    mat[:, _COL_INDEX["fg_pred_prec_new"]] = prec_new
    mat[:, _COL_INDEX["fg_pred_prec_new_z"]] = _slate_z(prec_new)
    mat[:, _COL_INDEX["fg_excl_net_new"]] = excl_new
    mat[:, _COL_INDEX["fg_excl_net_new_z"]] = _slate_z(excl_new)
    mat[:, _COL_INDEX["rtr_d2z_z"]] = rtr_z
    mat[:, _COL_INDEX["rtr_d2z_group_lead"]] = rtr_gl
    mat[:, _COL_INDEX["rtr_d2z_formula_z"]] = rtr_fz
    mat[:, _COL_INDEX["rtr_d2z_formula_lead"]] = rtr_fl
    mat[:, _COL_INDEX["rtr_d2z_margin_other"]] = rtr_m
    rte_ref_z = (
        _slate_z(np.asarray(inputs.base_rte_score, dtype=np.float64))
        if inputs.base_rte_score is not None
        else mat[:, _COL_INDEX["tower_score_z"]]
    )
    mat[:, _COL_INDEX["rtr_minus_rte_z"]] = rtr_z - rte_ref_z
    mat[:, _COL_INDEX["rtr_available"]] = np.isfinite(rtr).astype(np.float64)
    mat[:, _COL_INDEX["penta_with_rtr_z"]] = mat[:, _COL_INDEX["quad_rte_sep_fg_dec_z"]] + np.nan_to_num(rtr_z, nan=0.0)
    mat[:, _COL_INDEX["penta_formula_z"]] = mat[:, _COL_INDEX["quad_formula_z"]] + np.nan_to_num(rtr_fz, nan=0.0)

    # 8. Documentation columns (110..112)
    doc = np.asarray([0.0 if c.documentation is None else float(c.documentation) for c in eff_cands], dtype=np.float64)
    doc_z = _slate_z(doc)
    _, doc_fl = _formula_z_and_lead(doc, f_arrays)
    mat[:, _COL_INDEX["documentation"]] = doc
    mat[:, _COL_INDEX["documentation_z"]] = doc_z
    mat[:, _COL_INDEX["documentation_formula_lead"]] = doc_fl

    return mat, l_top3, l_few


def wide_v4_5_feature_matrix(
    candidates: Sequence[PooledCandidate],
    inputs: WideV4ShortlistInputs,
    *,
    analog_config: AnalogStructConfig | None = None,
) -> tuple[np.ndarray, float, float]:
    """Compute the `[K, 141]` opt-in `wide-v4.5` matrix (`110` `wide-v4` docfree + `28` non-NP `analog_struct` +
    `3` `doc`), keeping `wide-v4`'s 113-column schema bit-identical on prefix `[:110]` and suffix `[-3:]`."""
    v4_mat, l_top3, l_few = wide_v4_feature_matrix(candidates, inputs)
    k = len(candidates)
    if k == 0:
        return np.empty((0, len(WIDE_V4_5_FULL_COLS)), dtype=np.float64), l_top3, l_few
    f_arrays = _formula_group_arrays([c.smiles for c in candidates])
    as_mat = analog_struct_feature_matrix(
        candidates,
        inputs.molecule_analogs,
        formula_groups=f_arrays,
        config=analog_config,
        fingerprinter=inputs.structure_fingerprinter,
    )
    n_v4_docfree = len(WIDE_V4_DOCFREE_COLS)
    full_mat = np.concatenate((v4_mat[:, :n_v4_docfree], as_mat, v4_mat[:, n_v4_docfree:]), axis=1)
    return full_mat, l_top3, l_few


class WideV4CompositeRuntime:
    """Fork-safe pure-NumPy + LightGBM (`num_threads=1`) runtime for a `wide-v4` / `wide-v4.5` 2-regime composite."""

    def __init__(self, spec: WideV4CompositeSpec):
        full_cols = tuple(spec.full_columns)
        docfree_cols = tuple(spec.docfree_columns)
        if (full_cols, docfree_cols) not in _ALLOWED_COMPOSITE_SCHEMAS:
            raise ValueError("wide-v4 composite full_columns/docfree_columns mismatch")
        if tuple(spec.set_reranker.columns) != docfree_cols:
            raise ValueError("wide-v4 composite set_reranker columns must match docfree_columns")
        self.spec = spec
        col_index = {name: i for i, name in enumerate(full_cols)}
        self._docfree_indices = np.asarray([col_index[c] for c in docfree_cols], dtype=np.int64)
        self.lgb_members: dict[str, tuple[lgb.Booster, ...]] = {
            name: tuple(lgb.Booster(model_str=text) for text in texts) for name, texts in spec.lgb_members.items()
        }
        self.member_uses_full: dict[str, bool] = {}
        for name, boosters in self.lgb_members.items():
            fnames = tuple(boosters[0].feature_name())
            if fnames == full_cols:
                self.member_uses_full[name] = True
            elif fnames == docfree_cols:
                self.member_uses_full[name] = False
            else:
                raise ValueError(f"wide-v4 member {name!r} fitted on unexpected feature columns")
        self.set_reranker: NumpySetReranker = spec.set_reranker.to_runtime()

    @staticmethod
    def _mol_z(scores: np.ndarray) -> np.ndarray:
        sd = float(scores.std())
        return (scores - float(scores.mean())) / sd if sd > 1e-6 else np.zeros_like(scores)

    def score_shortlist(
        self,
        full_mat: np.ndarray,
        smiles_list: Sequence[str | None],
        leader_top3_covered: float,
        leader_few_pairs: float,
    ) -> np.ndarray:
        """Compute final within-molecule z-normalized 2-regime composite scores `[K]`."""
        k = len(full_mat)
        if not k:
            return np.empty(0, dtype=np.float64)
        neg_log_place = -full_mat[:, 0]
        docfree_mat = full_mat[:, self._docfree_indices]

        z_scores: dict[str, np.ndarray] = {}
        for name, boosters in self.lgb_members.items():
            x = full_mat if self.member_uses_full[name] else docfree_mat
            margin = np.mean([b.predict(x, raw_score=True, num_threads=1) for b in boosters], axis=0)
            z_scores[name] = self._mol_z(neg_log_place + margin)

        st_margin = self.set_reranker.predict_single(docfree_mat, smiles_list)
        z_scores["F4_set_tx_anc"] = self._mol_z(neg_log_place + st_margin)

        g = float(
            np.clip(
                (leader_top3_covered - self.spec.gate_lo) / max(self.spec.gate_hi - self.spec.gate_lo, 1e-9),
                0.0,
                1.0,
            )
            * (1.0 - self.spec.gate_few_atten * leader_few_pairs)
        )
        s_nolib = sum(w * z_scores[m] for m, w in self.spec.weights_nolib.items())
        s_lib = sum(w * z_scores[m] for m, w in self.spec.weights_lib.items())
        return g * s_lib + (1.0 - g) * s_nolib
