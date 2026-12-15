"""CASMI step4 train eval wide v6."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import tempfile
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ConfigDict

from src.candidates.cross_arm_d_ranker import (
    CROSS_RANKER_LGB_COLS,
    CROSS_RANKER_LINEAR_COLS,
    CrossArmDRanker,
    CrossCandidateInput,
    build_cross_arm_d_features,
    train_cross_arm_d_ranker,
)
from src.candidates.datamodels import PooledCandidate, PoolGroupName
from src.candidates.dual_arm_fusion import morgan2_tanimoto, non_destructive_cluster_defer
from src.candidates.repository.selector_rank_correction_repository import (
    FittedRankCorrection,
    SelectorRankCorrectionRepository,
)
from src.candidates.wide_v5_features import _canonical_tie_key
from src.candidates.wide_v6_arbitrator import (
    _V6_D_COL_INDEX,
    _V6_R_COL_INDEX,
    M3_CLASS_MIX,
    MAX_ARBITRATOR_PRIOR_SHIFT_NATS,
    WIDE_V6_D_COLS,
    WIDE_V6_R_COLS,
    ArbitratorLogisticSpec,
    ArbitratorTemperatureSample,
    WideV6ArbitratorResult,
    WideV6ArbitratorRuntime,
    WideV6ArbitratorSpec,
    WideV6DInputs,
    _sigmoid,
    extract_arbitrator_query_features,
    fit_arbitrator_logistic,
    fit_joint_temperatures,
    train_wide_v6_d_member,
    train_wide_v6_r_member,
    union_bayes_probabilities,
)
from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel
from src.evaluation.b_panel import (
    CLASS_MIXES,
    DEVELOPMENT_FOLDS,
    ClassMix,
    clustered_mixed_reading,
    panel_fold,
)
from src.evaluation.paired_comparison import paired_difference

WIDE_V6_R_NO_AM_COLS: tuple[str, ...] = tuple(c for c in WIDE_V6_R_COLS if "analog_max" not in c)
_V6_R_NO_AM_IDX: np.ndarray = np.asarray([_V6_R_COL_INDEX[c] for c in WIDE_V6_R_NO_AM_COLS], dtype=np.int64)
WIDE_V6_CROSS_LGB_COLS: tuple[str, ...] = tuple(
    c for c in CROSS_RANKER_LGB_COLS if c not in ("wr1_inv_rank", "fp4_inv_rank", "log_formula_prob")
)
WIDE_V6_CROSS_LINEAR_COLS: tuple[str, ...] = CROSS_RANKER_LINEAR_COLS
WIDE_V6_D_OPTZ_COLS: tuple[str, ...] = tuple(
    c
    for c in WIDE_V6_D_COLS
    if c
    not in (
        "tower_score",
        "rtr_d2z",
        "rtr_minus_rte_z",
        "rte_z",
        "rte_gap",
        "rte_delta_max_r",
        "quad_agree_z",
        "quad_rte_sep_fg_dec_z",
        "penta_with_rtr_z",
    )
)

ALL_MIXES: tuple[ClassMix, ...] = (
    *CLASS_MIXES,
    ClassMix(name="m3-target", shares=M3_CLASS_MIX),
)

_R_GROUP_NAMES: dict[str, PoolGroupName] = {
    "is_pubchem": PoolGroupName.PUBCHEM,
    "is_edits": PoolGroupName.EDITS,
    "is_regioisomer": PoolGroupName.REGIOISOMERS,
    "is_pubchem_edit": PoolGroupName.PUBCHEM_EDITS,
}
_R_LIB_WEIGHTS = {"R_bin_a": 0.60, "R_rank_a": 0.40}
_R_NOLIB_WEIGHTS = {"R_lw_a": 0.40, "R_lw_b": 0.25, "R_rank_a": 0.15, "R_bin_a": 0.20}
_D_WEIGHTS = {"D_optz_lw": 0.55, "D_all_lw": 0.25, "D_optz_bin": 0.20}


class MolRecord(FrozenModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    split: str
    molecule_id: str
    world: str
    panel_fold: int
    true_ck: str
    true_smiles: str
    is_class3: bool
    is_fresh250: bool
    is_eval_only: bool
    max_lib: float
    rho_novel_cat: float
    n_raw_beam: int
    top1_in_cat: bool
    pc_rte_fg_tan: float
    leader_top3_covered: float
    leader_few_pairs: float
    s110_rr: float
    sel_r_oof_rr: float
    padding_cks: tuple[str, ...]
    # Arm R Top-40 aligned arrays
    r_cands: tuple[PooledCandidate, ...]
    r_cks: tuple[str, ...]
    r_y: np.ndarray
    X_r: np.ndarray
    r_fg: np.ndarray
    r_dec_net: np.ndarray
    # Arm D (base + crossover) aligned arrays
    d_cands: tuple[PooledCandidate, ...]
    d_cks: tuple[str, ...]
    d_y: np.ndarray
    d_is_cross: np.ndarray
    d_cross_pair_types: tuple[str, ...]
    d_bxb_weak: np.ndarray
    X_d: np.ndarray
    X_cross_lin: np.ndarray
    X_cross_lgb: np.ndarray
    d_fg: np.ndarray
    d_dec_net: np.ndarray
    d_pure_untouched: np.ndarray


def _safe_float(v: Any, default: float = math.nan) -> float:
    if v is None:
        return default
    fv = float(v)
    return fv if math.isfinite(fv) else default


def _finite_or_none(v: Any) -> float | None:
    if v is None:
        return None
    fv = float(v)
    return fv if math.isfinite(fv) else None


def _mol_z(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return np.empty(0, dtype=np.float64)
    sd = float(np.std(arr))
    return (arr - float(np.mean(arr))) / sd if sd > 1e-6 else np.zeros_like(arr)


def _rr_of_keys(ranked_keys: Sequence[str], padding_cks: Sequence[str], true_ck: str, top_k: int = 25) -> float:
    out_keys: list[str] = list(ranked_keys[:top_k])
    if len(out_keys) < top_k and padding_cks:
        seen = set(out_keys)
        for pk in padding_cks:
            if pk and pk not in seen:
                seen.add(pk)
                out_keys.append(pk)
                if len(out_keys) >= top_k:
                    break
    for rk, ck in enumerate(out_keys, start=1):
        if ck == true_ck:
            return 1.0 / rk
    return 0.0


def _world_class_of(mol: MolRecord) -> int:
    if mol.is_class3:
        return 3
    if mol.world == "references":
        return 1
    return 2


def _build_molecule_cache(
    dump_dir: Path,
    *,
    include_r_below_top40: bool = False,
    allowed_folds: frozenset[int] = DEVELOPMENT_FOLDS,
) -> list[MolRecord]:
    """Load `mol_summary`, `arm_r_features`, `arm_d_candidates` cleanly and assert fold hygiene."""
    t0 = time.perf_counter()
    mol_df = pd.read_parquet(dump_dir / "mol_summary.parquet")
    r_df = pd.read_parquet(dump_dir / "arm_r_features.parquet")
    d_df = pd.read_parquet(dump_dir / "arm_d_candidates.parquet")
    if "in_arm_r_below_top40" in d_df.columns and not include_r_below_top40:
        d_df = d_df[~d_df["in_arm_r_below_top40"].astype(bool)].reset_index(drop=True)

    folds_present = {int(f) for f in mol_df["panel_fold"].unique()}
    if not folds_present.issubset(allowed_folds):
        raise AssertionError(
            f"LEAKAGE DETECTED: unexpected panel_fold values present: {sorted(folds_present)} vs {sorted(allowed_folds)}"
        )
    for _, row in mol_df[["true_ck", "panel_fold"]].drop_duplicates().iterrows():
        exp_pf = panel_fold(str(row["true_ck"]))
        if int(row["panel_fold"]) != exp_pf or exp_pf not in allowed_folds:
            raise AssertionError(f"panel_fold mismatch on {row['true_ck']}: {row['panel_fold']} != {exp_pf}")

    r_groups_by_key: dict[tuple[str, str], pd.DataFrame] = {}
    if not r_df.empty:
        for (sp, mid), grp in r_df.groupby(["split", "molecule_id"], sort=False):
            r_groups_by_key[(str(sp), str(mid))] = grp.sort_values("arm_r_pos", kind="stable")

    d_groups_by_key: dict[tuple[str, str], pd.DataFrame] = {}
    if not d_df.empty:
        for (sp, mid), grp in d_df.groupby(["split", "molecule_id"], sort=False):
            d_groups_by_key[(str(sp), str(mid))] = grp

    r_col_list = list(WIDE_V6_R_COLS)
    d_col_list = list(WIDE_V6_D_COLS)

    records: list[MolRecord] = []
    for row in mol_df.itertuples(index=False):
        sp = str(row.split)
        mid = str(row.molecule_id)
        key = (sp, mid)
        pad_str = str(row.padding_cks or "")
        pad_cks = tuple(s for s in pad_str.split(";") if s)

        r_grp = r_groups_by_key.get(key)
        if r_grp is not None and not r_grp.empty:
            r_cands_list: list[PooledCandidate] = []
            for rr in r_grp.itertuples(index=False):
                groups: set[PoolGroupName] = set()
                for col_flag, gname in _R_GROUP_NAMES.items():
                    if float(getattr(rr, col_flag, 0.0) or 0.0) >= 0.5:
                        groups.add(gname)
                if not groups and float(getattr(rr, "is_database", 0.0) or 0.0) >= 0.5:
                    groups.add(PoolGroupName.DATABASE)
                r_cands_list.append(
                    PooledCandidate(
                        structure_key=str(rr.ck),
                        smiles=str(rr.smiles),
                        mass_error_ppm=0.0,
                        library_score=_finite_or_none(rr.library_score),
                        fragment_explanation=_finite_or_none(rr.fragment_explanation),
                        tower_score=_finite_or_none(rr.tower_score),
                        decoder_score=_finite_or_none(rr.decoder_score),
                        decoder_formula_score=_finite_or_none(rr.decoder_formula_score),
                        groups=frozenset(groups),
                        rho_novel_cat=_safe_float(row.rho_novel_cat, 0.0),
                        n_raw_beam=max(0, int(row.n_raw_beam)),
                        top1_in_cat=bool(row.top1_in_cat),
                        pc_rte_fg_tan=_finite_or_none(row.pc_rte_fg_tan),
                    )
                )
            r_cands = tuple(r_cands_list)
            r_cks = tuple(str(x) for x in r_grp["ck"].tolist())
            r_y = r_grp["is_true"].to_numpy(dtype=np.float64)
            X_r = r_grp[r_col_list].to_numpy(dtype=np.float64)
            r_fg = r_grp["fragment_explanation"].to_numpy(dtype=np.float64)
            r_dec_net = r_grp["dec_net"].to_numpy(dtype=np.float64)
        else:
            r_cands = ()
            r_cks = ()
            r_y = np.empty(0, dtype=np.float64)
            X_r = np.empty((0, len(r_col_list)), dtype=np.float64)
            r_fg = np.empty(0, dtype=np.float64)
            r_dec_net = np.empty(0, dtype=np.float64)

        d_grp = d_groups_by_key.get(key)
        if d_grp is not None and not d_grp.empty:
            d_cands_list: list[PooledCandidate] = []
            cross_inputs: list[CrossCandidateInput] = []
            for dr in d_grp.itertuples(index=False):
                is_cross = bool(dr.is_crossover)
                raw_beam_rank = (
                    int(dr.writer_beam_rank)
                    if (dr.writer_beam_rank is not None and not pd.isna(dr.writer_beam_rank))
                    else 0
                )
                raw_seq_rank = (
                    int(dr.writer_seq_rank)
                    if (dr.writer_seq_rank is not None and not pd.isna(dr.writer_seq_rank))
                    else 0
                )
                raw_share = _finite_or_none(dr.writer_member_share)
                eff_beam_rank = raw_beam_rank if (not is_cross and 0 < raw_beam_rank < 999) else None
                eff_seq_rank = raw_seq_rank if (not is_cross and 0 < raw_seq_rank < 999) else None
                eff_share = (
                    float(raw_share)
                    if (not is_cross and raw_share is not None and 0.0 < raw_share <= 1.0)
                    else None
                )
                d_cands_list.append(
                    PooledCandidate(
                        structure_key=str(dr.ck),
                        smiles=str(dr.smiles),
                        mass_error_ppm=0.0,
                        tower_score=_finite_or_none(dr.rte_score),
                        fragment_explanation=_finite_or_none(dr.fg_score),
                        decoder_score=_finite_or_none(dr.dec_spectra),
                        decoder_formula_score=_finite_or_none(dr.dec_formula),
                        fingerprint_separation_score=_finite_or_none(dr.fp_sep_score),
                        groups=frozenset({PoolGroupName.WRITTEN}),
                        in_wr1=bool(dr.in_wr1),
                        in_fp4=bool(dr.in_fp4),
                        writer_beam_rank=eff_beam_rank,
                        writer_zipf_weight=max(0.0, _safe_float(dr.writer_zipf_weight, 0.0)),
                        writer_member_share=eff_share,
                        writer_seq_score=_finite_or_none(dr.writer_seq_score),
                        writer_seq_rank=eff_seq_rank,
                        cbw_max_tan=_finite_or_none(dr.cbw_max_tan),
                        is_cbw_echo=bool(dr.is_cbw_echo),
                        rho_novel_cat=_safe_float(row.rho_novel_cat, 0.0),
                        n_raw_beam=max(0, int(row.n_raw_beam)),
                        top1_in_cat=bool(row.top1_in_cat),
                        pc_rte_fg_tan=_finite_or_none(row.pc_rte_fg_tan),
                    )
                )
                cross_inputs.append(
                    CrossCandidateInput(
                        connectivity_key=str(dr.ck),
                        smiles=str(dr.smiles),
                        is_crossover=bool(dr.is_crossover),
                        fg_score=_safe_float(dr.fg_score),
                        fg_np=_safe_float(dr.fg_np),
                        fg_gen=_safe_float(dr.fg_gen),
                        fg_pred_prec=_safe_float(dr.fg_pred_prec),
                        fg_meas_rec=_safe_float(dr.fg_meas_rec),
                        fg_idf_cosine=_safe_float(dr.fg_idf_cosine),
                        fg_min_scan=_safe_float(dr.fg_min_scan),
                        fg_excl_gain_vs_base=_safe_float(dr.fg_excl_gain_vs_base),
                        fg_excl_loss_vs_base=_safe_float(dr.fg_excl_loss_vs_base),
                        fg_excl_net_vs_base=_safe_float(dr.fg_excl_net_vs_base),
                        dec_spectra=_safe_float(dr.dec_spectra),
                        dec_formula=_safe_float(dr.dec_formula),
                        dec_net=_safe_float(dr.dec_net),
                        ws_tokens=_safe_float(dr.ws_tokens),
                        in_wr1=bool(dr.in_wr1),
                        in_fp4=bool(dr.in_fp4),
                        ens_zipf_rank=int(dr.base_zipf_order),
                        cross_pair_type=str(dr.cross_pair_type),
                        cross_min_beam_rank=int(dr.cross_min_beam_rank),
                        cross_min_pool_rank=int(dr.cross_min_pool_rank),
                        cross_frag_balance=_safe_float(dr.cross_frag_balance),
                        tan_to_pure_base1=_safe_float(dr.tan_to_pure_base1),
                        max_tan_beam5_other=_safe_float(dr.max_tan_beam5_other),
                        max_tan_pool15=_safe_float(dr.max_tan_pool15),
                    )
                )
            fdict = build_cross_arm_d_features(cross_inputs)
            X_cross_lin = np.column_stack([fdict[c] for c in WIDE_V6_CROSS_LINEAR_COLS])
            X_cross_lgb = np.column_stack([fdict[c] for c in WIDE_V6_CROSS_LGB_COLS])
            is_bxb = fdict["is_cross_beamxbeam"] >= 0.5
            d_fg_vs_b = fdict["d_fg_vs_base_max"]
            d_bxb_weak = is_bxb & np.isfinite(d_fg_vs_b) & (d_fg_vs_b <= 0.02)

            d_cands = tuple(d_cands_list)
            d_cks = tuple(str(x) for x in d_grp["ck"].tolist())
            d_y = d_grp["is_true"].to_numpy(dtype=np.float64)
            d_is_cross = d_grp["is_crossover"].fillna(False).to_numpy(dtype=bool)
            d_cross_pair_types = tuple(str(x) for x in d_grp["cross_pair_type"].tolist())
            X_d = d_grp[d_col_list].to_numpy(dtype=np.float64)
            d_fg = d_grp["fg_score"].to_numpy(dtype=np.float64)
            d_dec_net = d_grp["dec_net"].to_numpy(dtype=np.float64)
            d_pure_untouched = d_grp["stage2_pure_untouched"].to_numpy(dtype=np.float64)
        else:
            d_cands = ()
            d_cks = ()
            d_y = np.empty(0, dtype=np.float64)
            d_is_cross = np.empty(0, dtype=bool)
            d_cross_pair_types = ()
            d_bxb_weak = np.empty(0, dtype=bool)
            X_d = np.empty((0, len(d_col_list)), dtype=np.float64)
            X_cross_lin = np.empty((0, len(WIDE_V6_CROSS_LINEAR_COLS)), dtype=np.float64)
            X_cross_lgb = np.empty((0, len(WIDE_V6_CROSS_LGB_COLS)), dtype=np.float64)
            d_fg = np.empty(0, dtype=np.float64)
            d_dec_net = np.empty(0, dtype=np.float64)
            d_pure_untouched = np.empty(0, dtype=np.float64)

        records.append(
            MolRecord(
                split=sp,
                molecule_id=mid,
                world=str(row.world),
                panel_fold=int(row.panel_fold),
                true_ck=str(row.true_ck),
                true_smiles=str(row.true_smiles),
                is_class3=bool(row.is_class3),
                is_fresh250=bool(row.is_fresh250),
                is_eval_only=bool(row.is_eval_only),
                max_lib=_safe_float(row.max_lib, 0.0),
                rho_novel_cat=_safe_float(row.rho_novel_cat, 0.0),
                n_raw_beam=int(row.n_raw_beam),
                top1_in_cat=bool(row.top1_in_cat),
                pc_rte_fg_tan=_safe_float(row.pc_rte_fg_tan, math.nan),
                leader_top3_covered=_safe_float(row.leader_top3_covered, 0.0),
                leader_few_pairs=_safe_float(row.leader_few_pairs, 0.0),
                s110_rr=_safe_float(row.s110_rr, 0.0),
                sel_r_oof_rr=_safe_float(row.sel_r_oof_rr, 0.0),
                padding_cks=pad_cks,
                r_cands=r_cands,
                r_cks=r_cks,
                r_y=r_y,
                X_r=X_r,
                r_fg=r_fg,
                r_dec_net=r_dec_net,
                d_cands=d_cands,
                d_cks=d_cks,
                d_y=d_y,
                d_is_cross=d_is_cross,
                d_cross_pair_types=d_cross_pair_types,
                d_bxb_weak=d_bxb_weak,
                X_d=X_d,
                X_cross_lin=X_cross_lin,
                X_cross_lgb=X_cross_lgb,
                d_fg=d_fg,
                d_dec_net=d_dec_net,
                d_pure_untouched=d_pure_untouched,
            )
        )
    print(f"[CACHE] Loaded {len(records)} molecules from {dump_dir} in {time.perf_counter() - t0:.1f}s", flush=True)
    return records


def _balanced_split_weights(mols: Sequence[MolRecord], active_mask: Sequence[bool]) -> np.ndarray:
    """Equalize total weight per split within active queries (`mean=1.0`)."""
    counts: dict[str, int] = defaultdict(int)
    for q, ok in zip(mols, active_mask, strict=True):
        if ok:
            counts[q.split] += 1
    w = np.array([1.0 / max(1, counts[q.split]) if ok else 0.0 for q, ok in zip(mols, active_mask, strict=True)])
    pos = w[w > 0.0]
    if len(pos):
        w /= float(np.mean(pos))
    return w


def _fit_arm_r_members(train_mols: Sequence[MolRecord], *, fast: bool = False) -> tuple[Any, ...]:
    """Train the 4 Python whole-query-bagged `wide-v6_R` members strictly on non-Class-3 molecules."""
    cands_r = [q for q in train_mols if not q.is_class3 and len(q.r_cands) >= 2]
    active = [float(q.r_y.sum()) > 0.0 and float(q.r_y.sum()) < len(q.r_y) for q in cands_r]
    X = np.vstack([q.X_r[:, _V6_R_NO_AM_IDX] for q in cands_r])
    y = np.concatenate([q.r_y for q in cands_r])
    sizes = [len(q.r_cands) for q in cands_r]
    qw = _balanced_split_weights(cands_r, active)

    seeds = (0, 1) if fast else (0, 1, 2, 3, 4)
    n_rounds = 40 if fast else 300
    min_leaf = 2 if fast else 30
    q_sub = 1.0 if len(cands_r) < 20 else 0.8
    return (
        train_wide_v6_r_member(
            X,
            y,
            sizes,
            name="R_lw_a",
            columns=WIDE_V6_R_NO_AM_COLS,
            objective="listwise_mrr",
            anchor="neg_spec_log_place",
            query_weights=qw,
            seeds=seeds,
            num_boost_round=n_rounds,
            num_leaves=15,
            min_data_in_leaf=min_leaf,
            learning_rate=0.03,
            lambda_l2=15.0,
            feature_fraction=0.75,
            mrr_alpha=1.0,
            query_subsample=q_sub,
        ),
        train_wide_v6_r_member(
            X,
            y,
            sizes,
            name="R_lw_b",
            columns=WIDE_V6_R_NO_AM_COLS,
            objective="listwise_mrr",
            anchor="neg_spec_log_place",
            query_weights=qw,
            seeds=seeds,
            num_boost_round=n_rounds,
            num_leaves=12,
            min_data_in_leaf=2 if fast else 40,
            learning_rate=0.03,
            lambda_l2=25.0,
            feature_fraction=0.75,
            mrr_alpha=0.5,
            query_subsample=q_sub,
        ),
        train_wide_v6_r_member(
            X,
            y,
            sizes,
            name="R_rank_a",
            columns=WIDE_V6_R_NO_AM_COLS,
            objective="lambdarank",
            anchor="neg_spec_log_place",
            query_weights=qw,
            seeds=seeds,
            num_boost_round=n_rounds,
            num_leaves=15,
            min_data_in_leaf=min_leaf,
            learning_rate=0.03,
            lambda_l2=15.0,
            feature_fraction=0.75,
            query_subsample=q_sub,
        ),
        train_wide_v6_r_member(
            X,
            y,
            sizes,
            name="R_bin_a",
            columns=WIDE_V6_R_NO_AM_COLS,
            objective="binary",
            anchor="neg_spec_log_place",
            query_weights=qw,
            seeds=seeds,
            num_boost_round=n_rounds,
            num_leaves=15,
            min_data_in_leaf=min_leaf,
            learning_rate=0.03,
            lambda_l2=15.0,
            feature_fraction=0.75,
            query_subsample=q_sub,
        ),
    )


def _fit_cross_ranker(train_mols: Sequence[MolRecord], *, fast: bool = False) -> CrossArmDRanker:
    """Train aligned `CrossArmDRanker` strictly on Class-3 training queries."""
    cands_d = [q for q in train_mols if q.is_class3 and len(q.d_cands) >= 2]
    active = [float(q.d_y.sum()) > 0.0 and float(q.d_y.sum()) < len(q.d_y) for q in cands_d]
    x_lin = np.vstack([q.X_cross_lin for q in cands_d])
    x_lgb = np.vstack([q.X_cross_lgb for q in cands_d])
    y = np.concatenate([q.d_y for q in cands_d])
    sizes = [len(q.d_cands) for q in cands_d]
    qw = _balanced_split_weights(cands_d, active)
    return train_cross_arm_d_ranker(
        x_lin,
        x_lgb,
        y,
        sizes,
        linear_cols=WIDE_V6_CROSS_LINEAR_COLS,
        lgb_cols=WIDE_V6_CROSS_LGB_COLS,
        query_weights=qw,
        seeds=(0, 1) if fast else (0, 1, 2, 3, 4, 5, 6),
        num_boost_round=40 if fast else 150,
        min_data_in_leaf=2 if fast else 50,
        notes="wide-v6 OOF aligned CrossArmDRanker (dev folds {0,1,2} ONLY)",
    )


def _score_cross_ranker_mol(ranker: CrossArmDRanker, q: MolRecord) -> np.ndarray:
    if len(q.d_cands) == 0:
        return np.empty(0, dtype=np.float64)
    x_lin = np.nan_to_num(q.X_cross_lin, nan=0.0, posinf=0.0, neginf=0.0)
    x_lin_norm = np.clip((x_lin - ranker.linear_mean) / ranker.linear_std, -8.0, 8.0)
    s_lin = x_lin_norm @ ranker.linear_coef
    x_lgb = np.ascontiguousarray(q.X_cross_lgb, dtype=np.float32)
    s_lgb = np.mean(
        [b.predict(x_lgb, raw_score=True, num_threads=1) for b in ranker.boosters],
        axis=0,
        dtype=np.float64,
    )
    w = ranker.spec.linear_weight
    scores = w * _mol_z(s_lin) + (1.0 - w) * _mol_z(s_lgb)
    if ranker.spec.bxb_weak_penalty > 0.0:
        scores = np.where(q.d_bxb_weak, scores - ranker.spec.bxb_weak_penalty, scores)
    return np.asarray(scores, dtype=np.float64)


def _realigned_x_d(
    q: MolRecord,
    ordered_r_top1: PooledCandidate | None,
    cross_scores: np.ndarray,
) -> np.ndarray:
    """Update `r_star`-relative columns & `stage2_cross_score_z` in `X_d` for exact train/serve parity."""
    X_d = q.X_d.copy()
    if len(X_d) == 0:
        return X_d
    if len(cross_scores) == len(X_d) and np.isfinite(cross_scores).any():
        X_d[:, _V6_D_COL_INDEX["stage2_cross_score_z"]] = _mol_z(cross_scores)
    if ordered_r_top1 is not None:
        if ordered_r_top1.fragment_explanation is not None and math.isfinite(ordered_r_top1.fragment_explanation):
            X_d[:, _V6_D_COL_INDEX["fg_delta_r_star"]] = q.d_fg - float(ordered_r_top1.fragment_explanation)
        if (
            ordered_r_top1.decoder_score is not None
            and ordered_r_top1.decoder_formula_score is not None
            and math.isfinite(ordered_r_top1.decoder_score)
            and math.isfinite(ordered_r_top1.decoder_formula_score)
        ):
            r_dn = float(ordered_r_top1.decoder_score - ordered_r_top1.decoder_formula_score)
            X_d[:, _V6_D_COL_INDEX["dec_net_delta_r_star"]] = q.d_dec_net - r_dn
        if ordered_r_top1.smiles:
            X_d[:, _V6_D_COL_INDEX["tan_to_r_star"]] = np.asarray(
                [morgan2_tanimoto(c.smiles, ordered_r_top1.smiles) for c in q.d_cands], dtype=np.float64
            )
    return X_d


def _fit_arm_d_members(
    train_mols: Sequence[MolRecord],
    r_top1_map: dict[tuple[str, str], PooledCandidate | None],
    cross_scores_map: dict[tuple[str, str], np.ndarray],
    *,
    fast: bool = False,
) -> tuple[Any, ...]:
    """Train the 3 shallow regularized Python whole-query-bagged `wide-v6_D` members on Class-3 queries."""
    cands_d = [q for q in train_mols if q.is_class3 and len(q.d_cands) >= 2]
    active = [float(q.d_y.sum()) > 0.0 and float(q.d_y.sum()) < len(q.d_y) for q in cands_d]
    col_idx_optz = np.asarray([_V6_D_COL_INDEX[c] for c in WIDE_V6_D_OPTZ_COLS], dtype=np.int64)

    X_all_list: list[np.ndarray] = []
    for q in cands_d:
        key = (q.split, q.molecule_id)
        X_all_list.append(_realigned_x_d(q, r_top1_map.get(key), cross_scores_map[key]))
    X_all = np.vstack(X_all_list)
    X_optz = X_all[:, col_idx_optz]
    y = np.concatenate([q.d_y for q in cands_d])
    sizes = [len(q.d_cands) for q in cands_d]
    qw = _balanced_split_weights(cands_d, active)

    seeds = (0, 1) if fast else (0, 1, 2, 3, 4)
    n_rounds = 40 if fast else 150
    min_leaf = 2 if fast else 50
    q_sub = 1.0 if len(cands_d) < 20 else 0.8
    return (
        train_wide_v6_d_member(
            X_optz,
            y,
            sizes,
            name="D_optz_lw",
            columns=WIDE_V6_D_OPTZ_COLS,
            objective="listwise_mrr",
            query_weights=qw,
            seeds=seeds,
            num_boost_round=n_rounds,
            num_leaves=4,
            min_data_in_leaf=min_leaf,
            learning_rate=0.03,
            lambda_l2=40.0,
            feature_fraction=0.8,
            query_subsample=q_sub,
        ),
        train_wide_v6_d_member(
            X_all,
            y,
            sizes,
            name="D_all_lw",
            columns=WIDE_V6_D_COLS,
            objective="listwise_mrr",
            query_weights=qw,
            seeds=seeds,
            num_boost_round=n_rounds,
            num_leaves=5,
            min_data_in_leaf=2 if fast else 60,
            learning_rate=0.03,
            lambda_l2=50.0,
            feature_fraction=0.8,
            query_subsample=q_sub,
        ),
        train_wide_v6_d_member(
            X_optz,
            y,
            sizes,
            name="D_optz_bin",
            columns=WIDE_V6_D_OPTZ_COLS,
            objective="binary",
            query_weights=qw,
            seeds=seeds,
            num_boost_round=n_rounds,
            num_leaves=4,
            min_data_in_leaf=min_leaf,
            learning_rate=0.03,
            lambda_l2=40.0,
            feature_fraction=0.8,
            query_subsample=q_sub,
        ),
    )


def _dummy_spec(
    r_members: tuple[Any, ...],
    d_members: tuple[Any, ...],
    cross_ranker: CrossArmDRanker,
) -> WideV6ArbitratorSpec:
    from src.candidates.wide_v6_arbitrator import WIDE_V6_ARBITRATOR_COLS, ArbitratorLogisticSpec

    n_a = len(WIDE_V6_ARBITRATOR_COLS)
    dummy_arb = ArbitratorLogisticSpec(
        weights=(0.0,) * n_a,
        bias=0.0,
        prior_offset=0.0,
        feature_means=(0.0,) * n_a,
        feature_scales=(1.0,) * n_a,
        train_prior=0.5,
        target_prior=0.5,
    )
    r_names = {m.name for m in r_members}
    d_names = {m.name for m in d_members}
    r_lib_w = (
        _R_LIB_WEIGHTS if set(_R_LIB_WEIGHTS) <= r_names else {m.name: 1.0 / len(r_members) for m in r_members}
    )
    r_nolib_w = (
        _R_NOLIB_WEIGHTS if set(_R_NOLIB_WEIGHTS) <= r_names else {m.name: 1.0 / len(r_members) for m in r_members}
    )
    d_w = _D_WEIGHTS if set(_D_WEIGHTS) <= d_names else {m.name: 1.0 / len(d_members) for m in d_members}
    return WideV6ArbitratorSpec(
        arm_r_members=r_members,
        arm_r_weights_lib=r_lib_w,
        arm_r_weights_nolib=r_nolib_w,
        arm_d_members=d_members,
        arm_d_weights=d_w,
        arbitrator=dummy_arb,
        cross_ranker=cross_ranker.spec,
    )


def _rank_arm_r_only(
    runtime: WideV6ArbitratorRuntime,
    q: MolRecord,
) -> tuple[list[PooledCandidate], list[str], np.ndarray, np.ndarray, np.ndarray, float]:
    """Run exact `score_arm_r_matrix` + `union_bayes_probabilities(pi_d=0)` order on `q.r_cands`."""
    if not q.r_cands:
        e = np.empty(0, dtype=np.float64)
        return [], [], e, e, e, 0.0
    s_c1_raw, s_r_raw = runtime.score_arm_r_matrix(q.X_r)
    g_v5 = runtime._compute_g_v5(q.X_r, q.leader_top3_covered, q.leader_few_pairs, q.max_lib)
    p_r_raw, _ = union_bayes_probabilities(
        s_c1_raw,
        s_r_raw,
        np.empty(0, dtype=np.float64),
        g_v5=g_v5,
        pi_d=0.0,
        tau_c1=runtime.spec.tau_c1,
        tau_r=runtime.spec.tau_r,
        tau_d=runtime.spec.tau_d,
    )
    perm = sorted(range(len(q.r_cands)), key=lambda i: (-float(p_r_raw[i]), _canonical_tie_key(q.r_cands[i])))
    ordered_r = [q.r_cands[i] for i in perm]
    ordered_r_cks = [q.r_cks[i] for i in perm]
    return ordered_r, ordered_r_cks, s_c1_raw[perm], s_r_raw[perm], p_r_raw[perm], g_v5


def _inner_oof_stage12_scores(
    train_mols: Sequence[MolRecord],
    *,
    fast: bool = False,
) -> tuple[
    dict[tuple[str, str], tuple[list[PooledCandidate], list[str], np.ndarray, np.ndarray, float]],
    dict[tuple[str, str], tuple[list[PooledCandidate], list[str], np.ndarray, np.ndarray, np.ndarray]],
]:
    """Generate unbiased strictly-OOF Stage 1/2 signals across `train_mols` by `panel_fold`."""
    folds = sorted({q.panel_fold for q in train_mols})
    r_cache: dict[tuple[str, str], tuple[list[PooledCandidate], list[str], np.ndarray, np.ndarray, float]] = {}
    cross_cache: dict[tuple[str, str], np.ndarray] = {}
    r_top1_cache: dict[tuple[str, str], PooledCandidate | None] = {}

    if len(folds) <= 1:
        r_mems = _fit_arm_r_members(train_mols, fast=fast)
        c_rnk = _fit_cross_ranker(train_mols, fast=fast)
        d_mems_tmp = _fit_arm_d_members(
            train_mols,
            {(q.split, q.molecule_id): (q.r_cands[0] if q.r_cands else None) for q in train_mols},
            {(q.split, q.molecule_id): _score_cross_ranker_mol(c_rnk, q) for q in train_mols},
            fast=fast,
        )
        rt = WideV6ArbitratorRuntime(_dummy_spec(r_mems, d_mems_tmp, c_rnk))
        d_cache: dict[
            tuple[str, str], tuple[list[PooledCandidate], list[str], np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for q in train_mols:
            key = (q.split, q.molecule_id)
            ord_r, ord_r_cks, s_c1, s_r, _, g_v5 = _rank_arm_r_only(rt, q)
            r_cache[key] = (ord_r, ord_r_cks, s_c1, s_r, g_v5)
            r1 = ord_r[0] if ord_r else None
            cs = _score_cross_ranker_mol(c_rnk, q)
            X_d = _realigned_x_d(q, r1, cs)
            s_d_raw = rt.score_arm_d_matrix(X_d)
            d_cache[key] = _defer_and_slice_arm_d(q, s_d_raw)
        return r_cache, d_cache

    fold_r_mems: dict[int, tuple[Any, ...]] = {}
    fold_d_mems: dict[int, tuple[Any, ...]] = {}
    fold_cross_rnk: dict[int, CrossArmDRanker] = {}
    for held_f in folds:
        sub_tr = [q for q in train_mols if q.panel_fold != held_f]
        sub_ev = [q for q in train_mols if q.panel_fold == held_f]
        r_mems = _fit_arm_r_members(sub_tr, fast=fast)
        c_rnk = _fit_cross_ranker(sub_tr, fast=fast)
        fold_r_mems[held_f] = r_mems
        fold_cross_rnk[held_f] = c_rnk
        rt_r = WideV6ArbitratorRuntime(_dummy_spec(r_mems, _fit_stub_d_member(sub_tr), c_rnk))
        for q in sub_ev:
            key = (q.split, q.molecule_id)
            ord_r, ord_r_cks, s_c1, s_r, _, g_v5 = _rank_arm_r_only(rt_r, q)
            r_cache[key] = (ord_r, ord_r_cks, s_c1, s_r, g_v5)
            r_top1_cache[key] = ord_r[0] if ord_r else None
            cross_cache[key] = _score_cross_ranker_mol(c_rnk, q)

        tr_r1: dict[tuple[str, str], PooledCandidate | None] = {}
        tr_cs: dict[tuple[str, str], np.ndarray] = {}
        for q in sub_tr:
            if not q.is_class3 or len(q.d_cands) < 2:
                continue
            key = (q.split, q.molecule_id)
            ord_r_tr, _, _, _, _, _ = _rank_arm_r_only(rt_r, q)
            tr_r1[key] = ord_r_tr[0] if ord_r_tr else None
            tr_cs[key] = _score_cross_ranker_mol(c_rnk, q)
        fold_d_mems[held_f] = _fit_arm_d_members(sub_tr, tr_r1, tr_cs, fast=fast)

    d_cache = {}
    for held_f in folds:
        sub_ev = [q for q in train_mols if q.panel_fold == held_f]
        rt_d = WideV6ArbitratorRuntime(
            _dummy_spec(fold_r_mems[held_f], fold_d_mems[held_f], fold_cross_rnk[held_f])
        )
        for q in sub_ev:
            key = (q.split, q.molecule_id)
            X_d = _realigned_x_d(q, r_top1_cache[key], cross_cache[key])
            s_d_raw = rt_d.score_arm_d_matrix(X_d)
            d_cache[key] = _defer_and_slice_arm_d(q, s_d_raw)
    return r_cache, d_cache


def _defer_and_slice_arm_d(
    q: MolRecord,
    s_d_raw: np.ndarray,
    *,
    arm_d_cap: int = 30,
) -> tuple[list[PooledCandidate], list[str], np.ndarray, np.ndarray, np.ndarray]:
    if len(q.d_cands) == 0:
        e = np.empty(0, dtype=np.float64)
        return [], [], e, e, e
    perm = sorted(range(len(q.d_cands)), key=lambda i: (-float(s_d_raw[i]), _canonical_tie_key(q.d_cands[i])))
    pairs = non_destructive_cluster_defer(
        [(i, q.d_cands[i], q.d_cks[i], float(s_d_raw[i]), float(q.d_y[i]), q.d_cands[i].smiles) for i in perm],
        threshold=0.80,
        max_per_cluster=2,
        smiles_of=lambda t: t[5],
    )[:arm_d_cap]
    orig_idx = np.asarray([p[0] for p in pairs], dtype=np.int64)
    ordered_d = [p[1] for p in pairs]
    ordered_d_cks = [p[2] for p in pairs]
    s_d = np.asarray([p[3] for p in pairs], dtype=np.float64)
    y_d = np.asarray([p[4] for p in pairs], dtype=np.float64)
    return ordered_d, ordered_d_cks, s_d, y_d, orig_idx


def _fit_bundle_from_train_mols(
    train_mols: Sequence[MolRecord],
    *,
    fast: bool = False,
) -> tuple[WideV6ArbitratorSpec, CrossArmDRanker]:
    """Fit full `(wide-v6_R, CrossArmDRanker, wide-v6_D, 12-feat Arbitrator, 3 Temps)` cleanly using inner-OOF."""
    inner_r_map, inner_d_map = _inner_oof_stage12_scores(train_mols, fast=fast)

    # Fit Stage 3 (12-feat L2 Arbitrator + Joint Temperatures) on unbiased inner-OOF signals!
    x_arb_rows: list[np.ndarray] = []
    y_arb_rows: list[float] = []
    wc_arb_rows: list[int] = []
    sp_arb_rows: list[str] = []
    xq_by_mol: dict[tuple[str, str], np.ndarray] = {}

    for q in train_mols:
        key = (q.split, q.molecule_id)
        ord_r, ord_r_cks, _, s_r, _ = inner_r_map[key]
        ord_d, ord_d_cks, _, _, _ = inner_d_map[key]
        x_q = extract_arbitrator_query_features(
            ord_r,
            ord_d,
            s_r=s_r,
            rho_novel_cat=q.rho_novel_cat,
            top1_in_cat=q.top1_in_cat,
            n_raw_beam=q.n_raw_beam,
            pc_rte_fg_tan=q.pc_rte_fg_tan,
        )
        xq_by_mol[key] = x_q
        if q.max_lib >= 0.70:
            continue
        in_r = q.true_ck in set(ord_r_cks)
        in_d = q.true_ck in set(ord_d_cks)
        if not (in_r or in_d):
            continue
        y_val = 1.0 if (in_d and not in_r) else 0.0
        x_arb_rows.append(x_q)
        y_arb_rows.append(y_val)
        wc_arb_rows.append(3 if q.is_class3 else 2)
        sp_arb_rows.append(q.split)

    X_arb = np.vstack(x_arb_rows)
    y_arb = np.asarray(y_arb_rows, dtype=np.float64)
    # Balance split contributions within Class 2 & Class 3 so large splits don't dominate Arbitrator weights
    sp_counts: dict[str, int] = defaultdict(int)
    for sp in sp_arb_rows:
        sp_counts[sp] += 1
    w_arb = np.asarray([1.0 / max(1, sp_counts[sp]) for sp in sp_arb_rows], dtype=np.float64)
    w_arb /= float(np.mean(w_arb))

    arb_spec = fit_arbitrator_logistic(
        X_arb,
        y_arb,
        sample_weight=w_arb,
        l2=2.0,
        make_up=M3_CLASS_MIX,
        world_classes=wc_arb_rows,
    )

    # Joint temperature optimization `(tau_c1, tau_r, tau_d)` weighted to M3=(0.20, 0.27, 0.53)
    temp_samples: list[ArbitratorTemperatureSample] = []
    class_counts: dict[int, int] = defaultdict(int)
    for q in train_mols:
        key = (q.split, q.molecule_id)
        ord_r, ord_r_cks, _, _, _ = inner_r_map[key]
        ord_d, ord_d_cks, _, _, _ = inner_d_map[key]
        if q.true_ck in set(ord_r_cks) or q.true_ck in set(ord_d_cks):
            class_counts[_world_class_of(q)] += 1

    for q in train_mols:
        key = (q.split, q.molecule_id)
        ord_r, ord_r_cks, s_c1, s_r, g_v5 = inner_r_map[key]
        ord_d, ord_d_cks, s_d, y_d, _ = inner_d_map[key]
        y_r = np.asarray([1.0 if ck == q.true_ck else 0.0 for ck in ord_r_cks], dtype=np.float64)
        if y_r.sum() <= 0.0 and y_d.sum() <= 0.0:
            continue
        wc = _world_class_of(q)
        m_share = M3_CLASS_MIX[wc - 1]
        qw = m_share / max(1, class_counts[wc])
        pi_d = float(arb_spec.predict_proba(xq_by_mol[key])) if len(ord_d) else 0.0
        temp_samples.append(
            ArbitratorTemperatureSample(
                s_c1=s_c1,
                s_r=s_r,
                s_d=s_d,
                y_r=y_r,
                y_d=y_d,
                g_v5=g_v5,
                pi_d=pi_d,
                weight=qw,
            )
        )
    temps = fit_joint_temperatures(
        temp_samples,
        min_tau=0.08,
        max_tau=10.0,
        reg_l2=1e-3,
        init_taus=(0.4, 0.4, 0.4),
    )

    # Fit final ensemble members on ALL `train_mols`
    r_members = _fit_arm_r_members(train_mols, fast=fast)
    cross_ranker = _fit_cross_ranker(train_mols, fast=fast)
    r_tmp_rt = WideV6ArbitratorRuntime(_dummy_spec(r_members, _fit_stub_d_member(train_mols), cross_ranker))
    r_top1_all: dict[tuple[str, str], PooledCandidate | None] = {}
    cs_all: dict[tuple[str, str], np.ndarray] = {}
    for q in train_mols:
        if not q.is_class3 or len(q.d_cands) < 2:
            continue
        key = (q.split, q.molecule_id)
        ord_r, _, _, _, _, _ = _rank_arm_r_only(r_tmp_rt, q)
        r_top1_all[key] = ord_r[0] if ord_r else None
        cs_all[key] = _score_cross_ranker_mol(cross_ranker, q)
    d_members = _fit_arm_d_members(train_mols, r_top1_all, cs_all, fast=fast)

    spec = WideV6ArbitratorSpec(
        arm_r_members=r_members,
        arm_r_weights_lib=_R_LIB_WEIGHTS,
        arm_r_weights_nolib=_R_NOLIB_WEIGHTS,
        arm_d_members=d_members,
        arm_d_weights=_D_WEIGHTS,
        arbitrator=arb_spec,
        cross_ranker=cross_ranker.spec,
        tau_c1=temps.tau_c1,
        tau_r=temps.tau_r,
        tau_d=temps.tau_d,
    )
    return spec, cross_ranker


def _fit_stub_d_member(train_mols: Sequence[MolRecord]) -> tuple[Any, ...]:
    cands = [q for q in train_mols if q.is_class3 and len(q.d_cands) >= 2]
    return (
        train_wide_v6_d_member(
            np.vstack([q.X_d[:, :4] for q in cands]),
            np.concatenate([q.d_y for q in cands]),
            [len(q.d_cands) for q in cands],
            columns=WIDE_V6_D_OPTZ_COLS[:4],
            seeds=(0,),
            num_boost_round=1,
            min_data_in_leaf=5,
        ),
    )


def _final_emitted_keys(ranked_keys: Sequence[str], padding_cks: Sequence[str], top_k: int = 25) -> list[str]:
    out_keys: list[str] = list(ranked_keys[:top_k])
    if len(out_keys) < top_k and padding_cks:
        seen = set(out_keys)
        for pk in padding_cks:
            if pk and pk not in seen:
                seen.add(pk)
                out_keys.append(pk)
                if len(out_keys) >= top_k:
                    break
    return out_keys


def _arb_pre_offset_logit(arb: ArbitratorLogisticSpec, x_q: np.ndarray) -> float:
    means = np.asarray(arb.feature_means, dtype=np.float64)
    scales = np.asarray(arb.feature_scales, dtype=np.float64)
    w = np.asarray(arb.weights, dtype=np.float64)
    filled = np.where(np.isfinite(x_q), x_q, means)
    z = (filled - means) / scales
    return float(z @ w + float(arb.bias))


def _spec_sha256(spec: WideV6ArbitratorSpec) -> str:
    payload = json.dumps(spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_spectrum_rows_lookup(
    data_dir: Path | None, run_id: str, splits: Sequence[str]
) -> dict[tuple[str, str], list[int]]:
    if data_dir is None:
        return {}
    out: dict[tuple[str, str], list[int]] = {}
    for sp in sorted(set(splits)):
        km_p = data_dir / "validation/runs" / run_id / sp / "kept_molecules.parquet"
        if not km_p.is_file():
            continue
        km_df = pd.read_parquet(km_p, columns=["molecule_id", "spectrum_rows"])
        for row in km_df.itertuples(index=False):
            sr = row.spectrum_rows
            out[(sp, str(row.molecule_id))] = [int(x) for x in sr] if sr is not None else []
    return out


def _evaluate_bundle_on_mols(
    spec: WideV6ArbitratorSpec,
    cross_ranker: CrossArmDRanker,
    eval_mols: Sequence[MolRecord],
    *,
    capture_meta: dict[str, Any] | None = None,
    spectrum_rows_lookup: dict[tuple[str, str], list[int]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate `spec` via exact `WideV6ArbitratorRuntime` on `eval_mols` and collect leak-free capture rows."""
    rt = WideV6ArbitratorRuntime(spec)
    fold_spec_sha = _spec_sha256(spec)
    meta = capture_meta or {}
    sr_lookup = spectrum_rows_lookup or {}
    rows: list[dict[str, Any]] = []
    cap_rows: list[dict[str, Any]] = []
    for q in eval_mols:
        ord_r, ord_r_cks, s_c1_r, s_r_r, _, g_v5 = _rank_arm_r_only(rt, q)
        r_rr = _rr_of_keys(ord_r_cks, q.padding_cks, q.true_ck, 25)
        r_top1 = ord_r[0] if ord_r else None
        cs = _score_cross_ranker_mol(cross_ranker, q)
        X_d_re = _realigned_x_d(q, r_top1, cs)

        if len(q.d_cands):
            s_d_scores = rt.score_arm_d_matrix(X_d_re)
            d_perm = sorted(
                range(len(q.d_cands)),
                key=lambda i: (-float(s_d_scores[i]), _canonical_tie_key(q.d_cands[i])),
            )
            d_def = non_destructive_cluster_defer(
                [(q.d_cks[i], q.d_cands[i].smiles) for i in d_perm],
                threshold=0.80,
                max_per_cluster=2,
                smiles_of=lambda x: x[1],
            )[:30]
            d_solo_rr = _rr_of_keys([x[0] for x in d_def], (), q.true_ck, 25)
            cross_perm = sorted(
                range(len(q.d_cands)),
                key=lambda i: (-float(cs[i]), _canonical_tie_key(q.d_cands[i])),
            )
            cross_def = non_destructive_cluster_defer(
                [(q.d_cks[i], q.d_cands[i].smiles) for i in cross_perm],
                threshold=0.80,
                max_per_cluster=2,
                smiles_of=lambda x: x[1],
            )[:30]
            cross_solo_rr = _rr_of_keys([x[0] for x in cross_def], (), q.true_ck, 25)
        else:
            s_d_scores = np.empty(0, dtype=np.float64)
            d_solo_rr = 0.0
            cross_solo_rr = 0.0

        def _precomputed_d_scorer(
            clean_d: Sequence[PooledCandidate],
            ordered_r_list: Sequence[PooledCandidate],
            d_inputs: WideV6DInputs,
            *,
            _scores=s_d_scores,
            _orig=q.d_cands,
        ) -> np.ndarray:
            smi_to_pos = {c.smiles: idx for idx, c in enumerate(_orig)}
            return np.asarray([float(_scores[smi_to_pos[c.smiles]]) for c in clean_d], dtype=np.float64)

        d_map = {c.smiles: ck for c, ck in zip(q.d_cands, q.d_cks, strict=True)}
        r_map = {c.smiles: ck for c, ck in zip(ord_r, ord_r_cks, strict=True)}
        ck_map = {**d_map, **r_map}
        v6_d_inp = WideV6DInputs(
            is_crossover=q.d_is_cross if len(q.d_cands) else None,
            stage2_pure_untouched=q.d_pure_untouched if len(q.d_cands) else None,
        )
        res: WideV6ArbitratorResult = rt.arbitrate_from_scored_arm_r(
            ord_r,
            s_c1_r,
            s_r_r,
            g_v5=g_v5,
            max_lib=q.max_lib,
            arm_d_candidates=q.d_cands,
            v6_d_inputs=v6_d_inp,
            rho_novel_cat=q.rho_novel_cat,
            top1_in_cat=q.top1_in_cat,
            n_raw_beam=q.n_raw_beam,
            pc_rte_fg_tan=q.pc_rte_fg_tan if math.isfinite(q.pc_rte_fg_tan) else None,
            connectivity_key_of=ck_map,
            protected_catalog_top_k=spec.protected_catalog_top_k,
            top_k=spec.top_k,
            arm_d_scorer=_precomputed_d_scorer,
        )
        final_keys = _final_emitted_keys(res.ranked_keys, q.padding_cks, 25)
        v6_rr = _rr_of_keys(res.ranked_keys, q.padding_cks, q.true_ck, 25)

        if res.union.arm_d:
            x_q = extract_arbitrator_query_features(
                res.union.arm_r,
                res.union.arm_d,
                s_r=res.s_r,
                rho_novel_cat=q.rho_novel_cat,
                top1_in_cat=q.top1_in_cat,
                n_raw_beam=q.n_raw_beam,
                pc_rte_fg_tan=q.pc_rte_fg_tan if math.isfinite(q.pc_rte_fg_tan) else None,
                falsification_fg_margin=spec.falsification_fg_margin,
                falsification_rte_margin=spec.falsification_rte_margin,
                falsification_dec_margin=spec.falsification_dec_margin,
            )
            pre_logit = _arb_pre_offset_logit(spec.arbitrator, x_q)
            pi_check = _sigmoid(pre_logit + float(spec.arbitrator.prior_offset))
            assert abs(pi_check - float(res.pi_d)) < 1e-12, f"pi_d parity diff {pi_check} vs {res.pi_d}"
            d0 = res.union.arm_d[0]
            arm_d0_key: str | None = res.union.connectivity_keys[len(res.union.arm_r)]
            arm_d0_smiles: str | None = d0.smiles
            d_meta_by_smi = {
                c.smiles: (bool(is_c), cpt)
                for c, is_c, cpt in zip(q.d_cands, q.d_is_cross.tolist(), q.d_cross_pair_types, strict=True)
            }
            d0_is_cross, d0_cpt = d_meta_by_smi.get(d0.smiles, (False, "none"))
            d0_in_wr1 = bool(getattr(d0, "in_wr1", False))
            d0_in_fp4 = bool(getattr(d0, "in_fp4", False))
            d0_echo = bool(getattr(d0, "is_cbw_echo", False))
            raw_tan = getattr(d0, "cbw_max_tan", None)
            d0_cbw_tan = float(raw_tan) if (raw_tan is not None and math.isfinite(float(raw_tan))) else math.nan
            d0_seed_cov = bool(math.isfinite(d0_cbw_tan))
            d0_gs = getattr(d0, "decoder_score", None)
            d0_gf = getattr(d0, "decoder_formula_score", None)
            d0_dec_net = (
                float(d0_gs - d0_gf)
                if (
                    d0_gs is not None
                    and d0_gf is not None
                    and math.isfinite(float(d0_gs))
                    and math.isfinite(float(d0_gf))
                )
                else math.nan
            )
        else:
            pre_logit = math.nan
            arm_d0_key = None
            arm_d0_smiles = None
            d0_is_cross = False
            d0_cpt = "none"
            d0_in_wr1 = False
            d0_in_fp4 = False
            d0_echo = False
            d0_cbw_tan = math.nan
            d0_seed_cov = False
            d0_dec_net = math.nan

        cap_rows.append(
            {
                "run_id": str(meta.get("run_id", "W6-DEV-TWIN")),
                "profile_name": str(meta.get("profile_name", "s110-b-dual-arm-stage-a-twin")),
                "settings_fingerprint": str(meta.get("settings_fingerprint", "")),
                "run_fingerprint": str(meta.get("run_fingerprint", "")),
                "fold_spec_sha256": fold_spec_sha,
                "split": q.split,
                "world": q.world,
                "molecule_id": q.molecule_id,
                "outer_fold": int(q.panel_fold),
                "spectrum_rows": sr_lookup.get((q.split, q.molecule_id), []),
                "is_class3": bool(q.is_class3),
                "is_fresh250": bool(q.is_fresh250),
                "is_eval_only": bool(q.is_eval_only),
                "union_connectivity_keys": list(res.union.connectivity_keys),
                "union_smiles": [c.smiles for c in res.union.candidates],
                "union_arm_d_mask": [bool(v) for v in res.union.arm_d_mask],
                "union_probabilities": [float(v) for v in res.union_probabilities],
                "arm_d0_key": arm_d0_key,
                "arm_d0_smiles": arm_d0_smiles,
                "s_c1": [float(v) for v in res.s_c1.tolist()],
                "s_r": [float(v) for v in res.s_r.tolist()],
                "s_d": [float(v) for v in res.s_d.tolist()],
                "g_v5": float(res.g_v5),
                "pi_d": float(res.pi_d),
                "arb_logit_pre_offset": float(pre_logit),
                "prior_offset": float(spec.arbitrator.prior_offset),
                "tau_c1": float(spec.tau_c1),
                "tau_r": float(spec.tau_r),
                "tau_d": float(spec.tau_d),
                "tier": int(res.tier),
                "tier_reason": str(res.tier_reason),
                "max_lib_full_pool": float(res.max_lib),
                "gate_passed": bool(res.falsification.passed),
                "gate_reason": str(res.falsification.reason),
                "gate_delta_fg": float(res.falsification.delta_fg),
                "gate_delta_rte": float(res.falsification.delta_rte),
                "gate_delta_dec_net": float(res.falsification.delta_dec_net),
                "gate_is_cbw_echo": bool(res.falsification.is_cbw_echo),
                "d0_is_crossover": d0_is_cross,
                "d0_cross_pair_type": d0_cpt,
                "d0_in_wr1": d0_in_wr1,
                "d0_in_fp4": d0_in_fp4,
                "d0_is_cbw_echo": d0_echo,
                "d0_cbw_max_tan": float(d0_cbw_tan),
                "d0_cbw_seed_covered": d0_seed_cov,
                "d0_dec_net": float(d0_dec_net),
                "arbitrator_ranked_keys": list(res.ranked_keys),
                "arbitrator_ranked_smiles": [c.smiles for c in res.ranked_candidates],
                "arbitrator_ranked_is_arm_d": [bool(v) for v in res.ranked_is_arm_d],
                "arbitrator_ranked_probabilities": [float(v) for v in res.ranked_probabilities],
                "padding_cks": list(q.padding_cks),
                "final_emitted_keys": final_keys,
                "bypass_or_cutoff": False,
            }
        )
        rows.append(
            {
                "split": q.split,
                "molecule_id": q.molecule_id,
                "world": q.world,
                "panel_fold": q.panel_fold,
                "true_ck": q.true_ck,
                "true_smiles": q.true_smiles,
                "is_class3": q.is_class3,
                "is_fresh250": q.is_fresh250,
                "is_eval_only": q.is_eval_only,
                "tier": int(res.tier),
                "pi_d": float(res.pi_d),
                "g_v5": float(res.g_v5),
                "arm_d_top5": int(res.arm_d_in_top5),
                "arm_d_top25": int(res.arm_d_in_top25),
                "r_h1_changed": bool(
                    ord_r_cks and res.ranked_keys and res.ranked_keys[0] != ord_r_cks[0] and r_rr == 1.0
                ),
                "s110_rr": float(q.s110_rr),
                "sel_r_oof_rr": float(q.sel_r_oof_rr),
                "arm_r_rr": float(r_rr),
                "arm_d_solo_rr": float(d_solo_rr),
                "cross_solo_rr": float(cross_solo_rr),
                "v6_rr": float(v6_rr),
            }
        )
    return rows, cap_rows


def _verify_security_and_parity(
    spec: WideV6ArbitratorSpec,
    eval_mols: Sequence[MolRecord],
    oof_df: pd.DataFrame,
) -> dict[str, Any]:
    """Verify `0.0` writer-perturbation invariance, `doc=0`, decoy-flooding, and H@1 displacement."""
    rt = WideV6ArbitratorRuntime(spec)
    # 1. Writer-perturbation invariance on Arm R
    sample_r = [q for q in eval_mols if len(q.r_cands) >= 2][:25]
    max_writer_diff = 0.0
    from src.candidates.wide_v5_features import WideV5ShortlistInputs
    from src.candidates.wide_v6_arbitrator import wide_v6_r_feature_matrix

    for q in sample_r:
        nr = len(q.r_cands)
        z_arr = np.zeros(nr, dtype=np.float64)
        base_inp = WideV5ShortlistInputs(
            raw_selector_score=z_arr,
            spectral_selector_score=z_arr,
            peak_reader_score=z_arr,
            spectra=(),
        )
        pert_cands = [
            c.model_copy(
                update={
                    "writer_beam_rank": 1,
                    "writer_keep_score": 99.0,
                    "writer_member_share": 1.0,
                    "writer_seq_score": 50.0,
                    "in_wr1": True,
                    "in_fp4": True,
                }
            )
            for c in q.r_cands
        ]
        x1, l1, f1 = wide_v6_r_feature_matrix(q.r_cands, base_inp)
        x2, l2, f2 = wide_v6_r_feature_matrix(
            pert_cands,
            base_inp.model_copy(update={"writer_beam_rank": np.ones(nr, dtype=np.float64)}),
        )
        diff = float(np.nanmax(np.abs(np.nan_to_num(x1) - np.nan_to_num(x2))))
        max_writer_diff = max(max_writer_diff, diff, abs(l1 - l2), abs(f1 - f2))
        sc1_a, sr_a = rt.score_arm_r_matrix(x1)
        sc1_b, sr_b = rt.score_arm_r_matrix(x2)
        r_diff = max(float(np.max(np.abs(sc1_a - sc1_b))), float(np.max(np.abs(sr_a - sr_b))))
        max_writer_diff = max(max_writer_diff, r_diff)
    if max_writer_diff > 1e-12:
        raise AssertionError(f"Arm-R writer invariance violated: {max_writer_diff}")

    # 2. Zero-documentation (`doc=0`) check
    doc0_fails: list[str] = []
    for q in sample_r[:10]:
        nr = len(q.r_cands)
        z_arr = np.zeros(nr, dtype=np.float64)
        doc0_r = [c.model_copy(update={"documentation": None}) for c in q.r_cands]
        res0 = rt.rank_query(
            doc0_r,
            q.d_cands,
            WideV5ShortlistInputs(
                raw_selector_score=z_arr,
                spectral_selector_score=z_arr,
                peak_reader_score=z_arr,
                spectra=(),
            ),
        )
        if not res0.ranked_keys or any(not math.isfinite(p) for p in res0.ranked_probabilities):
            doc0_fails.append(q.molecule_id)
    if doc0_fails:
        raise AssertionError(f"doc=0 check failed on {doc0_fails}")

    # 3. Class-1 & Class-2 decoy-flooding & H@1 displacement checks
    c1_rows = oof_df[oof_df["split"].isin(("t1", "t1-own"))]
    c1_top5 = float(c1_rows["arm_d_top5"].mean()) if len(c1_rows) else 0.0
    c1_top25 = float(c1_rows["arm_d_top25"].mean()) if len(c1_rows) else 0.0
    c2_h1_splits = ("t2-far-pubchem", "s-timstof-held.database", "s-timstof-held.pubchem")
    c2_h1_disp = int(oof_df[oof_df["split"].isin(c2_h1_splits)]["r_h1_changed"].sum())
    return {
        "max_writer_diff": max_writer_diff,
        "doc0_fails": doc0_fails,
        "c1_arm_d_top5": c1_top5,
        "c1_arm_d_top25": c1_top25,
        "c2_h1_displaced": c2_h1_disp,
        "requires_analog_max": bool(rt.requires_analog_max),
    }


def _print_report(oof_df: pd.DataFrame, checks: dict[str, Any]) -> dict[str, Any]:
    print("\n================ WIDE-V6 OOF DEV RESULTS (`DEVELOPMENT_FOLDS = {0,1,2}` ONLY) ================")
    split_order = [
        ("t1", "C1 t1"),
        ("t1-own", "C1 t1-own [b-panel]"),
        ("t2-coconut", "C2 t2-coconut [b-panel]"),
        ("t2-far-pubchem", "C2 t2-far-pubchem"),
        ("s-public.database", "C2 s-public.database"),
        ("s-public.pubchem", "C2 s-public.pubchem"),
        ("s-timstof-fit.database_fit", "C2 cal_fit.database"),
        ("s-timstof-fit.pubchem_fit", "C2 cal_fit.pubchem"),
        ("s-timstof-fit.database_f250", "C2 fresh-250.db [BLIND]"),
        ("s-timstof-fit.pubchem_f250", "C2 fresh-250.pc [BLIND]"),
        ("s-timstof-held.database", "C2 s-timstof-held.db [HELD]"),
        ("s-timstof-held.pubchem", "C2 s-timstof-held.pc [HELD]"),
        ("o-new-held.database", "C2 o-new-held.db [HELD]"),
        ("o-new-held.pubchem", "C2 o-new-held.pc [HELD]"),
        ("o-new-held_ALL", "C2 o-new-held [b-panel]"),
        ("t3-far", "C3 t3-far [b-panel]"),
        ("s-public.nowhere", "C3 s-public.nowhere [b-panel]"),
        ("s-timstof-fit.nowhere_fit", "C3 cal_fit.nowhere"),
        ("s-timstof-fit.nowhere_f250", "C3 fresh-250.nw [BLIND]"),
        ("s-timstof-held.nowhere", "C3 s-timstof-held.nw [HELD]"),
        ("o-new-held.nowhere", "C3 o-new-held.nw [HELD]"),
    ]
    sub_views: dict[str, pd.DataFrame] = {}
    for sp, grp in oof_df.groupby("split", sort=False):
        sub_views[str(sp)] = grp
    for base in ("s-timstof-fit.database", "s-timstof-fit.pubchem", "s-timstof-fit.nowhere"):
        if base in sub_views:
            bdf = sub_views[base]
            sub_views[f"{base}_fit"] = bdf[~bdf["is_fresh250"]]
            sub_views[f"{base}_f250"] = bdf[bdf["is_fresh250"]]
    onew_names = ("o-new-held.database", "o-new-held.pubchem", "o-new-held.nowhere")
    onew_parts = [sub_views[s] for s in onew_names if s in sub_views]
    if onew_parts:
        sub_views["o-new-held_ALL"] = pd.concat(onew_parts, ignore_index=True)

    summary_rows: dict[str, dict[str, Any]] = {}
    for key, label in split_order:
        df = sub_views.get(key)
        if df is None or df.empty:
            continue
        v6 = df["v6_rr"].to_numpy(dtype=np.float64)
        s110 = df["s110_rr"].to_numpy(dtype=np.float64)
        armr = df["arm_r_rr"].to_numpy(dtype=np.float64)
        selr = df["sel_r_oof_rr"].to_numpy(dtype=np.float64)
        armd = df["arm_d_solo_rr"].to_numpy(dtype=np.float64)
        dcross = df["cross_solo_rr"].to_numpy(dtype=np.float64)
        mids = [str(m) for m in df["molecule_id"].tolist()]
        d_s110 = paired_difference(dict(zip(mids, s110, strict=True)), dict(zip(mids, v6, strict=True)))
        d_armr = paired_difference(dict(zip(mids, armr, strict=True)), dict(zip(mids, v6, strict=True)))
        h1 = float((v6 == 1.0).mean())
        h5 = float((v6 >= 0.2).mean())
        h25 = float((v6 > 0.0).mean())
        print(
            f"  {label:30s} n={len(df):4d} | V6={v6.mean():.4f} "
            f"(H@1/5/25={100 * h1:4.1f}/{100 * h5:4.1f}/{100 * h25:4.1f}) "
            f"SelR={selr.mean():.4f} ArmR={armr.mean():.4f} "
            f"D={armd.mean():.4f}(X={dcross.mean():.4f}) S110={s110.mean():.4f} | "
            f"dS110={d_s110.difference:+.4f}±{d_s110.standard_error:.4f} ({d_s110.better}W/{d_s110.worse}L) | "
            f"dArmR={d_armr.difference:+.4f}±{d_armr.standard_error:.4f}",
            flush=True,
        )
        summary_rows[key] = {
            "n": len(df),
            "v6_mrr": float(v6.mean()),
            "s110_mrr": float(s110.mean()),
            "arm_r_mrr": float(armr.mean()),
            "d_s110": float(d_s110.difference),
            "se_s110": float(d_s110.standard_error),
        }

    # Official b_panel clustered mix readings across ALL 4 mixes (28/20/52, 17/34/49, equal, M3=20/27/53)
    panel_cells = {
        "t1-own": sub_views.get("t1-own"),
        "t2-coconut": sub_views.get("t2-coconut"),
        "o-new-held": sub_views.get("o-new-held_ALL"),
        "t3-far": sub_views.get("t3-far"),
        "s-public.nowhere": sub_views.get("s-public.nowhere"),
    }
    mix_summary: dict[str, dict[str, Any]] = {}
    if all(v is not None and not v.empty for v in panel_cells.values()):
        print("\n--- Official b-panel Clustered Mix Readings ---", flush=True)
        diffs_vs_s110: dict[str, dict[str, float]] = {}
        diffs_vs_armr: dict[str, dict[str, float]] = {}
        for cname, cdf in panel_cells.items():
            assert cdf is not None
            m_s110: dict[str, float] = {}
            m_armr: dict[str, float] = {}
            for ak, grp in cdf.groupby("true_ck", sort=False):
                m_s110[str(ak)] = float((grp["v6_rr"] - grp["s110_rr"]).mean())
                m_armr[str(ak)] = float((grp["v6_rr"] - grp["arm_r_rr"]).mean())
            diffs_vs_s110[cname] = m_s110
            diffs_vs_armr[cname] = m_armr
        for mix in ALL_MIXES:
            r_s110 = clustered_mixed_reading(diffs_vs_s110, mix)
            r_armr = clustered_mixed_reading(diffs_vs_armr, mix)
            tag = f"{mix.name} [additional]" if mix.name == "m3-target" else mix.name
            print(
                f"  {tag:24s} {tuple(round(x, 2) for x in mix.shares)}: "
                f"vs S110 = {r_s110.delta:+.4f} ± {r_s110.se:.4f} | vs ArmR = {r_armr.delta:+.4f} ± {r_armr.se:.4f}",
                flush=True,
            )
            mix_summary[mix.name] = {
                "d_s110": float(r_s110.delta),
                "se_s110": float(r_s110.se),
                "d_armr": float(r_armr.delta),
                "se_armr": float(r_armr.se),
            }
    print(f"\n[SAFETY & PARITY CHECKS] {json.dumps(checks)}", flush=True)
    return {"splits": summary_rows, "mixes": mix_summary, "checks": checks}


def _export_dev_asset(
    *,
    data_dir: Path,
    asset_name: str,
    spec: WideV6ArbitratorSpec,
    training_keys: Sequence[str],
    eval_sample: Sequence[MolRecord],
    serving_only: bool = False,
) -> Path:
    from src.common.serving_model_metadata import SERVING_ONLY

    repo = SelectorRankCorrectionRepository(data_dir)
    out_path = repo.path(asset_name)
    if out_path.exists():
        out_path.unlink()
    fitted = FittedRankCorrection(
        training_keys=tuple(sorted(set(training_keys))),
        booster=spec.arm_r_members[0].model_texts[0],
        evidence_set="wide-v6",
        boosters=spec.arm_r_members[0].model_texts,
        separation_kind=None,
        shortlist_depth=40,
        wide_v6=spec,
    )
    saved_path = repo.save(asset_name, fitted)
    if serving_only:
        payload = json.loads(saved_path.read_text(encoding="utf-8"))
        payload[SERVING_ONLY] = True
        saved_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
        try:
            repo.load(asset_name, allow_serving_only=False)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{asset_name} must refuse allow_serving_only=False when serving_only=True")
    reloaded = repo.load(asset_name, allow_serving_only=serving_only)
    assert reloaded.wide_v6 is not None
    rt_orig = WideV6ArbitratorRuntime(spec)
    rt_load = WideV6ArbitratorRuntime(reloaded.wide_v6)
    max_diff = 0.0
    for q in eval_sample[:25]:
        if len(q.r_cands):
            c1_a, sr_a = rt_orig.score_arm_r_matrix(q.X_r)
            c1_b, sr_b = rt_load.score_arm_r_matrix(q.X_r)
            max_diff = max(max_diff, float(np.max(np.abs(c1_a - c1_b))), float(np.max(np.abs(sr_a - sr_b))))
        if len(q.d_cands):
            sd_a = rt_orig.score_arm_d_matrix(q.X_d)
            sd_b = rt_load.score_arm_d_matrix(q.X_d)
            max_diff = max(max_diff, float(np.max(np.abs(sd_a - sd_b))))
    if max_diff > 1e-12:
        raise AssertionError(f"Cold-reload parity diff {max_diff} > 1e-12")
    print(
        f"[SAVED & VERIFIED] {saved_path} (serving_only={serving_only}, cold reload max_diff={max_diff:.3e}, "
        f"training_keys={len(reloaded.training_keys)})",
        flush=True,
    )
    return saved_path


def _run_synthetic_smoke(*, full_e2e: bool = False) -> None:
    """Self-contained smoke test exercising schemas and optionally full OOF fit -> eval -> export round-trip."""
    print("[CANARY SMOKE] Verifying step4 helpers & Cold-load Round-Trip...", flush=True)
    assert not any(
        "documentation" in c or "writer" in c or "written" in c or "fr_" in c for c in WIDE_V6_R_NO_AM_COLS
    )
    assert not any("analog_max" in c for c in WIDE_V6_R_NO_AM_COLS)
    assert len(WIDE_V6_CROSS_LGB_COLS) == 38
    print(
        f"  R_NO_AM={len(WIDE_V6_R_NO_AM_COLS)}, D_OPTZ={len(WIDE_V6_D_OPTZ_COLS)}, "
        f"CROSS_LGB={len(WIDE_V6_CROSS_LGB_COLS)}",
        flush=True,
    )
    if not full_e2e:
        return

    rng = np.random.default_rng(7)
    r_smis = tuple("C" * (i + 2) for i in range(8))
    d_smis = tuple("C" * (i + 2) + "O" for i in range(8))
    synth: list[MolRecord] = []
    # Create 15 diverse synthetic dev molecules across C1 (t1-own), C2 (t2-coconut), C3 (t3-far) & folds 0,1,2
    idx_fg = _V6_D_COL_INDEX["fragment_explanation"]
    idx_ds = _V6_D_COL_INDEX["decoder_score"]
    idx_spec_lp = _V6_R_COL_INDEX["spec_log_place"]
    for k_i in range(36):
        pf = (k_i // 3) % 3
        kind = k_i % 3
        if kind == 0:
            sp, world, is_c3, max_lib, r_has, d_has = "t1-own", "references", False, 0.90, True, False
        elif kind == 1:
            sp, world, is_c3, max_lib, r_has, d_has = "t2-coconut", "pubchem", False, 0.15, (k_i % 2 == 0), True
        else:
            sp, world, is_c3, max_lib, r_has, d_has = "t3-far", "nowhere", True, 0.0, False, True
        tck = f"SYNTHKEY{k_i:06d}"
        tsmi = d_smis[0] if d_has else r_smis[0]
        kr, kd = 6, 6
        r_cands = tuple(
            PooledCandidate(
                structure_key=tck if (r_has and i == 0) else f"RKEY{k_i}_{i:04d}",
                smiles=r_smis[i],
                mass_error_ppm=0.0,
                library_score=0.9 if (kind == 0 and i == 0) else 0.1,
                fragment_explanation=0.9 if (r_has and i == 0) else float(rng.uniform(0.1, 0.4)),
                tower_score=0.5 if (r_has and i == 0) else 0.1,
                decoder_score=-1.0 if (r_has and i == 0) else -4.0,
                decoder_formula_score=-2.5,
                groups=frozenset({PoolGroupName.DATABASE if kind == 0 else PoolGroupName.PUBCHEM}),
            )
            for i in range(kr)
        )
        r_cks = tuple(c.structure_key for c in r_cands)
        r_y = np.asarray([1.0 if ck == tck else 0.0 for ck in r_cks], dtype=np.float64)
        X_r = rng.normal(0.0, 0.3, size=(kr, len(WIDE_V6_R_COLS)))
        X_r[:, idx_spec_lp] = np.log1p(np.arange(kr, dtype=np.float64))
        if r_has:
            X_r[0, 0] = 2.5

        d_cands = tuple(
            PooledCandidate(
                structure_key=tck if (d_has and i == 0 and not r_has) else f"DKEY{k_i}_{i:04d}",
                smiles=d_smis[i],
                mass_error_ppm=0.0,
                fragment_explanation=0.92 if (d_has and i == 0) else float(rng.uniform(0.1, 0.4)),
                tower_score=0.55 if (d_has and i == 0) else 0.05,
                decoder_score=-0.8 if (d_has and i == 0) else -4.2,
                decoder_formula_score=-2.5,
                fingerprint_separation_score=0.4,
                groups=frozenset({PoolGroupName.WRITTEN}),
                in_wr1=True,
                in_fp4=(i % 2 == 0),
                writer_zipf_weight=1.0 / (i + 1),
                writer_member_share=0.5,
            )
            for i in range(kd)
        )
        d_cks = tuple(c.structure_key for c in d_cands)
        d_y = np.asarray([1.0 if ck == tck else 0.0 for ck in d_cks], dtype=np.float64)
        X_d = rng.normal(0.0, 0.3, size=(kd, len(WIDE_V6_D_COLS)))
        X_d[:, idx_fg] = np.asarray([c.fragment_explanation for c in d_cands])
        X_d[:, idx_ds] = np.asarray([c.decoder_score for c in d_cands])
        if d_has:
            X_d[0, :] += 1.0
        X_c_lin = rng.normal(0.0, 0.3, size=(kd, len(WIDE_V6_CROSS_LINEAR_COLS)))
        X_c_lgb = rng.normal(0.0, 0.3, size=(kd, len(WIDE_V6_CROSS_LGB_COLS)))
        if d_has:
            X_c_lin[0, :] += 1.2
            X_c_lgb[0, :] += 1.2
        synth.append(
            MolRecord(
                split=sp,
                molecule_id=f"syn_{k_i}",
                world=world,
                panel_fold=pf,
                true_ck=tck,
                true_smiles=tsmi,
                is_class3=is_c3,
                is_fresh250=False,
                is_eval_only=False,
                max_lib=max_lib,
                rho_novel_cat=0.85 if is_c3 else 0.15,
                n_raw_beam=30,
                top1_in_cat=(kind == 0),
                pc_rte_fg_tan=0.8 if kind == 0 else 0.3,
                leader_top3_covered=0.9 if kind == 0 else 0.2,
                leader_few_pairs=0.0,
                s110_rr=0.5,
                sel_r_oof_rr=0.5 if r_has else 0.0,
                padding_cks=(),
                r_cands=r_cands,
                r_cks=r_cks,
                r_y=r_y,
                X_r=X_r,
                r_fg=np.asarray([c.fragment_explanation or 0.0 for c in r_cands]),
                r_dec_net=np.asarray(
                    [(c.decoder_score or 0.0) - (c.decoder_formula_score or 0.0) for c in r_cands]
                ),
                d_cands=d_cands,
                d_cks=d_cks,
                d_y=d_y,
                d_is_cross=np.asarray([i >= 4 for i in range(kd)], dtype=bool),
                d_cross_pair_types=tuple("beamxpool" if i >= 4 else "none" for i in range(kd)),
                d_bxb_weak=np.zeros(kd, dtype=bool),
                X_d=X_d,
                X_cross_lin=X_c_lin,
                X_cross_lgb=X_c_lgb,
                d_fg=np.asarray([c.fragment_explanation or 0.0 for c in d_cands]),
                d_dec_net=np.asarray(
                    [(c.decoder_score or 0.0) - (c.decoder_formula_score or 0.0) for c in d_cands]
                ),
                d_pure_untouched=np.linspace(2.0, -1.0, kd),
            )
        )
    spec_s, cross_s = _fit_bundle_from_train_mols(synth, fast=True)
    rows_s, cap_rows_s = _evaluate_bundle_on_mols(spec_s, cross_s, synth)
    sdf = pd.DataFrame(rows_s)
    cap_df_s = pd.DataFrame(cap_rows_s)
    assert not ({"true_ck", "true_smiles", "is_true"} & set(cap_df_s.columns)), "Truth column leaked into capture!"
    checks_s = _verify_security_and_parity(spec_s, synth, sdf)
    _print_report(sdf, checks_s)
    tmp_dir = Path(tempfile.mkdtemp(prefix="w6_step4_smoke_"))
    try:
        _export_dev_asset(
            data_dir=tmp_dir,
            asset_name="synth-wide-v6",
            spec=spec_s,
            training_keys=[q.true_ck for q in synth],
            eval_sample=synth,
        )
        _export_dev_asset(
            data_dir=tmp_dir,
            asset_name="synth-wide-v6-serving",
            spec=spec_s,
            training_keys=[q.true_ck for q in synth],
            eval_sample=synth,
            serving_only=True,
        )
        # Also round-trip synthetic `mol_summary` / `arm_r_features` / `arm_d_candidates` parquets with crossover
        # sentinel values (`writer_member_share=0.0`, `writer_beam_rank=999`, `writer_seq_rank=999`).
        dump_tmp = tmp_dir / "dump"
        dump_tmp.mkdir(parents=True, exist_ok=True)
        q0 = next(q for q in synth if panel_fold(q.true_ck) in DEVELOPMENT_FOLDS)
        q0_pf = panel_fold(q0.true_ck)
        pd.DataFrame(
            [
                {
                    "split": q0.split,
                    "molecule_id": q0.molecule_id,
                    "world": q0.world,
                    "panel_fold": q0_pf,
                    "true_ck": q0.true_ck,
                    "true_smiles": q0.true_smiles,
                    "is_class3": q0.is_class3,
                    "is_fresh250": q0.is_fresh250,
                    "is_eval_only": q0.is_eval_only,
                    "rho_novel_cat": q0.rho_novel_cat,
                    "n_raw_beam": q0.n_raw_beam,
                    "top1_in_cat": q0.top1_in_cat,
                    "pc_rte_fg_tan": q0.pc_rte_fg_tan,
                    "max_lib": q0.max_lib,
                    "leader_top3_covered": q0.leader_top3_covered,
                    "leader_few_pairs": q0.leader_few_pairs,
                    "padding_cks": "",
                    "s110_rr": q0.s110_rr,
                    "sel_r_oof_rr": q0.sel_r_oof_rr,
                }
            ]
        ).to_parquet(dump_tmp / "mol_summary.parquet", index=False)
        r_rows_tmp = []
        for idx_r, rc in enumerate(q0.r_cands):
            rr_d: dict[str, Any] = {
                "split": q0.split,
                "molecule_id": q0.molecule_id,
                "arm_r_pos": idx_r + 1,
                "ck": rc.structure_key,
                "smiles": rc.smiles,
                "is_true": rc.structure_key == q0.true_ck,
                "library_score": rc.library_score,
                "fragment_explanation": rc.fragment_explanation,
                "tower_score": rc.tower_score,
                "decoder_score": rc.decoder_score,
                "decoder_formula_score": rc.decoder_formula_score,
                "dec_net": (rc.decoder_score or 0.0) - (rc.decoder_formula_score or 0.0),
                "is_pubchem": PoolGroupName.PUBCHEM in rc.groups,
                "is_edits": PoolGroupName.EDITS in rc.groups,
                "is_regioisomer": PoolGroupName.REGIOISOMERS in rc.groups,
                "is_pubchem_edit": PoolGroupName.PUBCHEM_EDITS in rc.groups,
                "is_database": PoolGroupName.DATABASE in rc.groups,
            }
            for cj, cname in enumerate(WIDE_V6_R_COLS):
                rr_d.setdefault(cname, float(q0.X_r[idx_r, cj]))
            r_rows_tmp.append(rr_d)
        pd.DataFrame(r_rows_tmp).to_parquet(dump_tmp / "arm_r_features.parquet", index=False)
        d_rows_tmp = []
        for idx_d, dc in enumerate(q0.d_cands):
            is_c = idx_d >= 4
            dr_d: dict[str, Any] = {
                "split": q0.split,
                "molecule_id": q0.molecule_id,
                "ck": dc.structure_key,
                "smiles": dc.smiles,
                "is_true": dc.structure_key == q0.true_ck,
                "is_crossover": float(1.0 if is_c else 0.0),
                "in_arm_r_below_top40": False,
                "fg_score": dc.fragment_explanation,
                "fg_np": dc.fragment_explanation,
                "fg_gen": dc.fragment_explanation,
                "fg_pred_prec": 0.5,
                "fg_meas_rec": 0.5,
                "fg_idf_cosine": 0.5,
                "fg_min_scan": 0.5,
                "fg_excl_gain_vs_base": 0.0,
                "fg_excl_loss_vs_base": 0.0,
                "fg_excl_net_vs_base": 0.0,
                "dec_spectra": dc.decoder_score,
                "dec_formula": dc.decoder_formula_score,
                "dec_net": (dc.decoder_score or 0.0) - (dc.decoder_formula_score or 0.0),
                "ws_tokens": 20.0,
                "rte_score": dc.tower_score,
                "rtr_d2z_score": 0.1,
                "fp_sep_score": dc.fingerprint_separation_score,
                "stage2_pure_untouched": float(q0.d_pure_untouched[idx_d]),
                "in_wr1": bool(dc.in_wr1),
                "in_fp4": bool(dc.in_fp4),
                "writer_beam_rank": 999 if is_c else idx_d + 1,
                "writer_zipf_weight": 0.0 if is_c else float(dc.writer_zipf_weight or 0.0),
                "writer_member_share": 0.0 if is_c else float(dc.writer_member_share or 0.5),
                "writer_seq_score": math.nan if is_c else -3.0,
                "writer_seq_rank": 999 if is_c else idx_d + 1,
                "cbw_max_tan": math.nan,
                "is_cbw_echo": False,
                "base_zipf_order": 0 if is_c else idx_d + 1,
                "cross_pair_type": "beamxpool" if is_c else "none",
                "cross_min_beam_rank": 1 if is_c else 0,
                "cross_min_pool_rank": 1 if is_c else 0,
                "cross_frag_balance": 0.5 if is_c else 0.0,
                "tan_to_pure_base1": 0.5,
                "max_tan_beam5_other": 0.4,
                "max_tan_pool15": 0.4,
            }
            for cj, cname in enumerate(WIDE_V6_D_COLS):
                dr_d.setdefault(cname, float(q0.X_d[idx_d, cj]))
            d_rows_tmp.append(dr_d)
        pd.DataFrame(d_rows_tmp).to_parquet(dump_tmp / "arm_d_candidates.parquet", index=False)
        loaded_tmp = _build_molecule_cache(dump_tmp)
        assert len(loaded_tmp) == 1
        assert loaded_tmp[0].d_cands[4].writer_member_share is None
        assert loaded_tmp[0].d_cands[4].writer_beam_rank is None
        assert loaded_tmp[0].d_cands[0].writer_member_share is not None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[SYNTHETIC E2E PASSED] n_eval={len(rows_s)}, checks={checks_s}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--dump-dir", type=Path, default=Path("data/scratch/wide_v6/feature_dump"))
    parser.add_argument("--extra-dump-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/scratch/wide_v6/eval_out"))
    parser.add_argument("--capture-dir", type=Path, default=Path("data/scratch/wide_v6"))
    parser.add_argument("--asset-name", default="b-wide-v6-dual-arm-twin-dev")
    parser.add_argument("--include-r-below-top40", action="store_true")
    parser.add_argument("--all-folds-serving", action="store_true")
    parser.add_argument("--serving-only", action="store_true")
    parser.add_argument("--canary", action="store_true")
    parser.add_argument("--synthetic-test", action="store_true")
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    _run_synthetic_smoke(full_e2e=args.synthetic_test)
    if args.synthetic_test:
        return
    if args.canary and not (args.dump_dir / "mol_summary.parquet").is_file():
        print("[CANARY] No dump present at --dump-dir; schema smoke passed.", flush=True)
        return

    all_five = frozenset({0, 1, 2, 3, 4})
    allowed_folds = all_five if args.all_folds_serving else DEVELOPMENT_FOLDS
    all_mols = _build_molecule_cache(
        args.dump_dir,
        include_r_below_top40=args.include_r_below_top40,
        allowed_folds=allowed_folds,
    )
    if args.extra_dump_dir is not None:
        if not args.all_folds_serving:
            raise ValueError("--extra-dump-dir requires --all-folds-serving")
        extra_mols = _build_molecule_cache(
            args.extra_dump_dir,
            include_r_below_top40=args.include_r_below_top40,
            allowed_folds=allowed_folds,
        )
        seen_keys = {(q.split, q.molecule_id) for q in all_mols}
        for eq in extra_mols:
            if (eq.split, eq.molecule_id) in seen_keys:
                raise AssertionError(f"Duplicate (split, molecule_id) across dumps: {(eq.split, eq.molecule_id)}")
            seen_keys.add((eq.split, eq.molecule_id))
            all_mols.append(eq)
    if args.canary:
        print("[CANARY] Note: canary dump only has heldout splits; skipping full multi-class fit.", flush=True)
        return

    # Strictly keep fresh-250, s-timstof-held.*, o-new-held.*, and any overlapping CK OUT of training!
    held_cks = {q.true_ck for q in all_mols if q.is_fresh250 or q.is_eval_only}
    base_train_pool = [
        q for q in all_mols if not q.is_fresh250 and not q.is_eval_only and q.true_ck not in held_cks
    ]
    overlap_dropped = sum(1 for q in all_mols if not q.is_fresh250 and not q.is_eval_only and q.true_ck in held_cks)
    print(
        f"[SPLIT HYGIENE] total={len(all_mols)}, base_train_pool={len(base_train_pool)}, "
        f"held_cks_protected={len(held_cks)}, overlap_dropped_from_train={overlap_dropped}",
        flush=True,
    )

    if args.all_folds_serving:
        train_folds_present = {q.panel_fold for q in base_train_pool}
        assert train_folds_present == set(all_five), (
            f"100%-fold serving expected all 5 folds, got {sorted(train_folds_present)}"
        )
        t_full = time.perf_counter()
        print(
            f"[100%-FOLD SERVING FIT] Fitting {args.asset_name} on {len(base_train_pool)} dev+conf molecules...",
            flush=True,
        )
        full_spec, _ = _fit_bundle_from_train_mols(base_train_pool)
        print(
            f"[100%-FOLD SERVING FIT] Done in {time.perf_counter() - t_full:.1f}s | "
            f"arb_offset={full_spec.arbitrator.prior_offset:+.4f} "
            f"taus=({full_spec.tau_c1:.3f}, {full_spec.tau_r:.3f}, {full_spec.tau_d:.3f})",
            flush=True,
        )
        if not args.no_export:
            _export_dev_asset(
                data_dir=args.data_dir,
                asset_name=args.asset_name,
                spec=full_spec,
                training_keys=[q.true_ck for q in base_train_pool],
                eval_sample=base_train_pool,
                serving_only=True,
            )
        return

    w6_prof_p = args.data_dir / "validation/runs/W6-DEV-TWIN/profile.json"
    w6_prof_meta = json.loads(w6_prof_p.read_text(encoding="utf-8")) if w6_prof_p.is_file() else {}
    capture_meta = {
        "run_id": "W6-DEV-TWIN",
        "profile_name": str(w6_prof_meta.get("profile", {}).get("name", "s110-b-dual-arm-stage-a-twin")),
        "settings_fingerprint": str(w6_prof_meta.get("settings_fingerprint", "")),
        "run_fingerprint": str(w6_prof_meta.get("run_fingerprint", "")),
    }
    sr_lookup = _load_spectrum_rows_lookup(args.data_dir, "W6-DEV-TWIN", [q.split for q in all_mols])

    # 3-Fold `panel_fold ∈ {0, 1, 2}` Strictly Out-Of-Fold Fit + Eval across ALL splits!
    oof_rows: list[dict[str, Any]] = []
    oof_cap_rows: list[dict[str, Any]] = []
    fold_bundles: dict[int, tuple[WideV6ArbitratorSpec, CrossArmDRanker]] = {}
    for held_fold in sorted(DEVELOPMENT_FOLDS):
        tf0 = time.perf_counter()
        tr_mols = [q for q in base_train_pool if q.panel_fold != held_fold]
        ev_mols = [q for q in all_mols if q.panel_fold == held_fold]
        # Verify 0 connectivity-key overlap between train and eval in this fold!
        tr_cks = {q.true_ck for q in tr_mols}
        ev_cks = {q.true_ck for q in ev_mols}
        assert not (tr_cks & ev_cks), f"Fold {held_fold} leaked {len(tr_cks & ev_cks)} CKs!"
        print(f"[FOLD {held_fold}] Fitting OOF bundle (train={len(tr_mols)}, eval={len(ev_mols)})...", flush=True)
        spec_f, cross_f = _fit_bundle_from_train_mols(tr_mols)
        fold_bundles[held_fold] = (spec_f, cross_f)
        rows_f, cap_f = _evaluate_bundle_on_mols(
            spec_f,
            cross_f,
            ev_mols,
            capture_meta=capture_meta,
            spectrum_rows_lookup=sr_lookup,
        )
        oof_rows.extend(rows_f)
        oof_cap_rows.extend(cap_f)
        print(
            f"[FOLD {held_fold}] Done in {time.perf_counter() - tf0:.1f}s | "
            f"arb_offset={spec_f.arbitrator.prior_offset:+.4f} "
            f"taus=({spec_f.tau_c1:.3f}, {spec_f.tau_r:.3f}, {spec_f.tau_d:.3f})",
            flush=True,
        )
        gc.collect()

    oof_df = pd.DataFrame(oof_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(args.out_dir / "wide_v6_oof_eval.parquet", index=False)

    cap_df = pd.DataFrame(oof_cap_rows)
    assert not ({"true_ck", "true_smiles", "is_true"} & set(cap_df.columns)), "Truth column leaked into capture!"
    grading_cols = [
        "split",
        "molecule_id",
        "world",
        "panel_fold",
        "true_ck",
        "true_smiles",
        "is_class3",
        "is_fresh250",
        "is_eval_only",
        "s110_rr",
        "sel_r_oof_rr",
        "arm_r_rr",
        "arm_d_solo_rr",
        "cross_solo_rr",
        "v6_rr",
    ]
    args.capture_dir.mkdir(parents=True, exist_ok=True)
    cap_path = args.capture_dir / "s111_oof_promotion_capture.parquet"
    grade_path = args.capture_dir / "s111_oof_grading_table.parquet"
    manifest_path = args.capture_dir / "s111_oof_capture_manifest.json"
    cap_df.to_parquet(cap_path, index=False)
    oof_df[grading_cols].to_parquet(grade_path, index=False)

    # Whole-dev (`{0, 1, 2}` minus held_cks) serving preview fit + security/parity audit
    t_full = time.perf_counter()
    print(f"[FULL DEV FIT] Fitting {args.asset_name} on {len(base_train_pool)} clean dev molecules...", flush=True)
    full_spec, _ = _fit_bundle_from_train_mols(base_train_pool)
    print(
        f"[FULL DEV FIT] Done in {time.perf_counter() - t_full:.1f}s | "
        f"arb_offset={full_spec.arbitrator.prior_offset:+.4f} "
        f"taus=({full_spec.tau_c1:.3f}, {full_spec.tau_r:.3f}, {full_spec.tau_d:.3f})",
        flush=True,
    )
    checks = _verify_security_and_parity(full_spec, all_mols, oof_df)
    report = _print_report(oof_df, checks)
    (args.out_dir / "wide_v6_oof_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    pt_w = args.data_dir / "models/fingerprint/pt-fp-sep/weights.pt"
    pt_j = args.data_dir / "models/fingerprint/pt-fp-sep/model.json"
    sel_p = args.data_dir / "models/selector/w6-pool-sel-r-dev.json"
    manifest_payload = {
        **capture_meta,
        "asset_name": args.asset_name,
        "include_r_below_top40": bool(args.include_r_below_top40),
        "n_molecules": len(cap_df),
        "selector_name": "w6-pool-sel-r-dev",
        "selector_sha256": file_sha256(sel_p) if sel_p.is_file() else None,
        "pt_fp_sep_sha256": file_sha256(pt_w) if pt_w.is_file() else None,
        "pt_fp_sep_model_json_sha256": file_sha256(pt_j) if pt_j.is_file() else None,
        "full_dev_spec_sha256": _spec_sha256(full_spec),
        "max_shift_nats": float(MAX_ARBITRATOR_PRIOR_SHIFT_NATS),
        "folds": {
            str(f_id): {
                "fold_spec_sha256": _spec_sha256(sp_f),
                "prior_offset": float(sp_f.arbitrator.prior_offset),
                "train_prior": float(sp_f.arbitrator.train_prior),
                "target_prior": float(sp_f.arbitrator.target_prior),
                "tau_c1": float(sp_f.tau_c1),
                "tau_r": float(sp_f.tau_r),
                "tau_d": float(sp_f.tau_d),
                "tier0_gv5_threshold": float(sp_f.tier0_gv5_threshold),
                "tier0_max_lib_threshold": float(sp_f.tier0_max_lib_threshold),
                "tier1_pin_r": int(sp_f.tier1_pin_r),
                "top_k": int(sp_f.top_k),
                "protected_catalog_top_k": int(sp_f.protected_catalog_top_k),
                "arm_r_cap": int(sp_f.arm_r_cap),
                "arm_d_cap": int(sp_f.arm_d_cap),
            }
            for f_id, (sp_f, _) in sorted(fold_bundles.items())
        },
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[CAPTURE SAVED] {cap_path} ({len(cap_df)} rows), {grade_path}, {manifest_path}", flush=True)

    if not args.no_export:
        _export_dev_asset(
            data_dir=args.data_dir,
            asset_name=args.asset_name,
            spec=full_spec,
            training_keys=[q.true_ck for q in base_train_pool],
            eval_sample=all_mols,
        )


if __name__ == "__main__":
    main()
