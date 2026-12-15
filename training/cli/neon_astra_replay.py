"""CASMI neon astra replay."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import expit

from cli.astra_challengers import MIX
from cli.s111astra_replay import DEV, KEY, rr
from cli.s111astra_replay import fit as fit_legacy_duel
from src.candidates.astra_duel import SERVING_DUEL, duel_features
from src.candidates.astra_vote import VOTE_COLUMNS, AstraVote, AstraVoteSpec
from src.candidates.cross_arm_d_ranker import (
    CrossCandidateInput,
    build_cross_arm_d_features,
    train_cross_arm_d_ranker,
)
from src.candidates.datamodels import PooledCandidate, PoolGroupName
from src.candidates.dual_arm_fusion import FalsificationVerdict, morgan2_tanimoto
from src.candidates.dual_arm_promotion import softmax_over_tau
from src.candidates.neon_fusion import (
    ARM_D_LR_43_COLUMNS,
    ARM_D_LR_55_MR_COLUMNS,
    ARM_D_TREE_92_COLUMNS,
    ARM_R_CONSENSUS_5_COLUMNS,
    ARM_R_SEL1_B5_COLUMNS,
    ARM_R_SEL1_COLUMNS,
    FALSE_LIB_GATE_COLUMNS,
    NEON_B2_VOTE_COLUMNS,
    NEON_B5_PID_COLUMNS,
    NEON_B5_VOTE_COLUMNS,
    NEON_D_EXTRA_COLS,
    NEON_R_EXTRA_COLS,
    PI_D_CAL_COLUMNS,
    SLOT_CALIB_16_COLUMNS,
    WITHIN_ARM_D_COLUMNS,
    ArmDEmrrScorer,
    ArmDEmrrScorerSpec,
    ArmRConsensusSpec,
    ArmRSelJudgeSpec,
    BinaryClassifierSpec,
    CalibratedPiD,
    CalibratedPiDSpec,
    CalibratedThreeView,
    CalibratedThreeViewSpec,
    DirectLeaderAnchorSpec,
    EMRRConfig,
    ExtraJudgeReorderSpec,
    FalseLibraryGateSpec,
    LinearModelSpec,
    NeonArmDSignals,
    NeonFusionRuntime,
    NeonFusionSpec,
    NeonHeadConfig,
    NeonRetrievalSignals,
    NeonVoteConfig,
    PairClassifier,
    PairClassifierSpec,
    SlotCalibSpec,
    TailCalibSpec,
    ThreeViewClassifierSpec,
    WithinArmDRerankSpec,
    _apply_platt,
    _arm_r_regime,
    _extract_arm_scores,
    _prepare_emrr_state,
    _resolve_candidate_smiles,
    _resolve_r_fg_idf_cosine,
    apply_false_lib_gate,
    arm_r_cons_features,
    arm_r_sel_features,
    build_classifier,
    extract_arm_d_emrr_features,
    extract_arm_r_consensus_features,
    extract_slot_calib_features,
    false_lib_gate_features,
    neon_vote_features,
    pi_d_cal_features,
    resolve_fg2_mean,
    scale_offline_crossover_rte,
    score_arm_r_consensus,
    within_arm_d_pair_features,
)
from src.candidates.selector_rank_correction import _formula_group_arrays
from src.candidates.wide_v5_features import _affine_stats_v5
from src.candidates.wide_v6_arbitrator import QuotaUnion, WideV6ArbitratorResult
from src.common.settings import AppSettings
from src.evaluation.b_panel import panel_fold
from src.evaluation.repository.molecule_score_repository import read_molecule_scores

TRAIN_SPLITS = frozenset(MIX.keys())


def read_dev(path: Path, columns: list[str] | None = None, fold: str = "panel_fold") -> pd.DataFrame:
    return pq.read_table(
        path, columns=columns, filters=[(fold, "in", DEV), ("is_fresh250", "=", False)], use_threads=False
    ).to_pandas()


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_s = np.asarray(y_score, dtype=np.float64)
    pos = y_s[y_t > 0.5]
    neg = y_s[y_t <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(y_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_s) + 1)
    _, inv, cnts = np.unique(y_s, return_inverse=True, return_counts=True)
    if (cnts > 1).any():
        for u in np.where(cnts > 1)[0]:
            m = inv == u
            ranks[m] = ranks[m].mean()
    return float((ranks[y_t > 0.5].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y_t * np.log(p) + (1.0 - y_t) * np.log(1.0 - p)))


def _ece10(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_t = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    bi = np.clip(np.digitize(p, bins) - 1, 0, 9)
    return float(
        sum((bi == b).mean() * abs(p[bi == b].mean() - y_t[bi == b].mean()) for b in range(10) if (bi == b).any())
    )


def fit_l2_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    l2: float = 0.025,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Fit standardized L2 logistic regression on mean log-loss (`0.5 * l2 * ||beta||^2`)."""
    w = np.ones(len(x), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.mean()), 1e-12)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.01)
    design = np.column_stack([np.ones(len(x)), (x - center) / scale])

    def obj(beta: np.ndarray) -> tuple[float, np.ndarray]:
        t = design @ beta
        cost = float(np.mean(w * (np.logaddexp(0.0, t) - t * y))) + 0.5 * l2 * float(beta[1:] @ beta[1:])
        grad = design.T @ (w * (expit(t) - y)) / len(y)
        grad[1:] += l2 * beta[1:]
        return cost, grad

    res = minimize(obj, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True)
    if not res.success:
        raise ValueError(f"Logistic fit failed: {res.message}")
    return center, scale, float(res.x[0]), res.x[1:]


def fit_pair_spec(
    x: np.ndarray,
    y: np.ndarray,
    columns: tuple[str, ...],
    *,
    weights: np.ndarray | None = None,
    l2: float = 0.025,
    num_boost_round: int = 60,
    num_leaves: int = 7,
    max_depth: int = 3,
    min_data_in_leaf: int = 35,
    lambda_l2: float = 3.0,
    feature_fraction: float = 1.0,
) -> PairClassifierSpec:
    """Fit a standardized L2 Logistic + shallow deterministic LightGBM (`num_threads=1`) pair."""
    w = np.ones(len(x), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.mean()), 1e-12)
    center, scale, intercept, coefs = fit_l2_logistic(x, y, weights=w, l2=l2)
    params: dict[str, Any] = {
        "objective": "binary",
        "learning_rate": 0.05,
        "verbosity": -1,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_data_in_leaf": min_data_in_leaf,
        "lambda_l2": lambda_l2,
        "num_threads": 1,
        "force_col_wise": True,
        "deterministic": True,
        "seed": 111,
    }
    if feature_fraction < 1.0:
        params["feature_fraction"] = feature_fraction
        params["feature_fraction_seed"] = 111
    model = lgb.train(params, lgb.Dataset(x, label=y, weight=w), num_boost_round=num_boost_round)
    return PairClassifierSpec(
        columns=columns,
        center=tuple(float(v) for v in center),
        scale=tuple(float(v) for v in scale),
        intercept=intercept,
        coefficients=tuple(float(v) for v in coefs),
        booster=model.model_to_string(),
    )


SEEDS_5: tuple[int, ...] = (11, 29, 47, 73, 111)


def fit_three_view_spec(
    x: np.ndarray,
    y: np.ndarray,
    columns: tuple[str, ...],
    *,
    weights: np.ndarray | None = None,
    l2_grid: tuple[float, ...] = (0.02, 0.05, 0.15),
    gb_rounds: int = 80,
    et_rounds: int = 100,
    num_leaves: int = 5,
    max_depth: int = 3,
    gb_min_data_in_leaf: int = 25,
    et_min_data_in_leaf: int = 20,
    lambda_l2: float = 5.0,
    gb_feature_fraction: float = 0.75,
    et_feature_fraction: float = 0.70,
    bagging_fraction: float = 0.80,
    seeds: tuple[int, ...] = SEEDS_5,
    combine_mode: Literal["min_lr_tree_mean", "min3", "geom3", "mean3"] = "min_lr_tree_mean",
) -> ThreeViewClassifierSpec:
    """Fit a fork-safe 3-view ensemble: multi-L2 LR + 5-seed LightGBM + 5-seed ExtraTrees LightGBM."""
    w = np.ones(len(x), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.mean()), 1e-12)
    lr_models: list[LinearModelSpec] = []
    for l2 in l2_grid:
        center, scale, intercept, coefs = fit_l2_logistic(x, y, weights=w, l2=l2)
        lr_models.append(
            LinearModelSpec(
                center=tuple(float(v) for v in center),
                scale=tuple(float(v) for v in scale),
                intercept=intercept,
                coefficients=tuple(float(v) for v in coefs),
            )
        )

    def _fit_bag(
        *,
        rounds: int,
        min_data: int,
        ff: float,
        extra_trees: bool,
    ) -> tuple[str, ...]:
        boosters: list[str] = []
        for sd in seeds:
            params: dict[str, Any] = {
                "objective": "binary",
                "learning_rate": 0.05,
                "verbosity": -1,
                "num_leaves": num_leaves,
                "max_depth": max_depth,
                "min_data_in_leaf": min_data,
                "lambda_l2": lambda_l2,
                "feature_fraction": ff,
                "feature_fraction_seed": sd,
                "num_threads": 1,
                "force_col_wise": True,
                "deterministic": True,
                "seed": sd,
            }
            if bagging_fraction < 1.0:
                params["bagging_fraction"] = bagging_fraction
                params["bagging_freq"] = 1
                params["bagging_seed"] = sd + 1000
            if extra_trees:
                params["extra_trees"] = True
                params["extra_seed"] = sd + 2000
            model = lgb.train(params, lgb.Dataset(x, label=y, weight=w), num_boost_round=rounds)
            boosters.append(model.model_to_string())
        return tuple(boosters)

    gb_boosters = _fit_bag(
        rounds=gb_rounds, min_data=gb_min_data_in_leaf, ff=gb_feature_fraction, extra_trees=False
    )
    et_boosters = _fit_bag(rounds=et_rounds, min_data=et_min_data_in_leaf, ff=et_feature_fraction, extra_trees=True)
    return ThreeViewClassifierSpec(
        columns=columns,
        lr_models=tuple(lr_models),
        gb_boosters=gb_boosters,
        et_boosters=et_boosters,
        combine_mode=combine_mode,
    )


def _mol_z(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if not len(a):
        return a
    sd = float(a.std())
    return (a - float(a.mean())) / sd if sd > 1e-6 else np.zeros_like(a)


def _balanced_split_weights(splits: list[str], active: list[bool]) -> np.ndarray:
    counts: dict[str, int] = defaultdict(int)
    for sp, act in zip(splits, active, strict=True):
        if act:
            counts[sp] += 1
    raw = np.asarray(
        [1.0 / max(1, counts[sp]) if act else 0.0 for sp, act in zip(splits, active, strict=True)],
        dtype=np.float64,
    )
    pos = raw[raw > 0.0]
    return raw / float(pos.mean()) if len(pos) > 0 else raw


def _compute_oof_cross_z(d_tbl: pd.DataFrame, served_json: Path) -> np.ndarray:
    """Fit strictly connectivity-grouped 3-fold OOF `CrossArmDRanker` (`[B2-2]`), checking served JSON parity."""
    served_cr = json.loads(served_json.read_text(encoding="utf-8"))["wide_v6"]["cross_ranker"]
    lin_cols = tuple(served_cr["linear_cols"])
    lgb_cols = tuple(served_cr["lgb_cols"])

    feat_dicts: list[dict[str, np.ndarray]] = []
    q_meta: list[tuple[str, str, int, bool, bool, str]] = []
    q_sizes: list[int] = []
    q_slices: list[tuple[int, int]] = []
    y_list: list[np.ndarray] = []
    pos = 0
    for (sp, mid), grp in d_tbl.groupby(KEY, sort=False):
        cands = [
            CrossCandidateInput(
                connectivity_key=str(x.ck),
                smiles=str(x.smiles),
                is_crossover=bool(x.is_crossover == 1),
                fg_score=float(x.fg_score) if pd.notna(x.fg_score) else math.nan,
                fg_np=float(x.fg_np) if pd.notna(x.fg_np) else math.nan,
                fg_gen=float(x.fg_gen) if pd.notna(x.fg_gen) else math.nan,
                fg_pred_prec=float(x.fg_pred_prec) if pd.notna(x.fg_pred_prec) else math.nan,
                fg_meas_rec=float(x.fg_meas_rec) if pd.notna(x.fg_meas_rec) else math.nan,
                fg_idf_cosine=float(x.fg_idf_cosine) if pd.notna(x.fg_idf_cosine) else math.nan,
                fg_min_scan=float(x.fg_min_scan) if pd.notna(x.fg_min_scan) else math.nan,
                fg_excl_gain_vs_base=float(x.fg_excl_gain_vs_base)
                if pd.notna(x.fg_excl_gain_vs_base)
                else math.nan,
                fg_excl_loss_vs_base=float(x.fg_excl_loss_vs_base)
                if pd.notna(x.fg_excl_loss_vs_base)
                else math.nan,
                fg_excl_net_vs_base=float(x.fg_excl_net_vs_base) if pd.notna(x.fg_excl_net_vs_base) else math.nan,
                dec_spectra=float(x.dec_spectra) if pd.notna(x.dec_spectra) else math.nan,
                dec_formula=float(x.dec_formula) if pd.notna(x.dec_formula) else math.nan,
                dec_net=float(x.dec_net) if pd.notna(x.dec_net) else math.nan,
                ws_tokens=float(x.ws_tokens) if pd.notna(x.ws_tokens) else math.nan,
                in_wr1=bool(x.in_wr1),
                in_fp4=bool(x.in_fp4),
                ens_zipf_rank=int(x.base_zipf_order) if pd.notna(x.base_zipf_order) else 999,
                cross_pair_type=str(x.cross_pair_type) if pd.notna(x.cross_pair_type) else "none",
                cross_min_beam_rank=int(x.cross_min_beam_rank) if pd.notna(x.cross_min_beam_rank) else 99,
                cross_min_pool_rank=int(x.cross_min_pool_rank) if pd.notna(x.cross_min_pool_rank) else 99,
                cross_frag_balance=float(x.cross_frag_balance) if pd.notna(x.cross_frag_balance) else math.nan,
                tan_to_pure_base1=float(x.tan_to_pure_base1) if pd.notna(x.tan_to_pure_base1) else math.nan,
                max_tan_beam5_other=float(x.max_tan_beam5_other) if pd.notna(x.max_tan_beam5_other) else math.nan,
                max_tan_pool15=float(x.max_tan_pool15) if pd.notna(x.max_tan_pool15) else math.nan,
            )
            for x in grp.itertuples(index=False)
        ]
        feat_dicts.append(build_cross_arm_d_features(cands))
        n = len(cands)
        first = grp.iloc[0]
        q_meta.append(
            (
                str(sp),
                str(mid),
                int(first["panel_fold"]),
                bool(first["is_eval_only"]),
                bool(first["is_class3"]),
                str(first["true_ck"]),
            )
        )
        q_sizes.append(n)
        y_list.append(grp["is_true"].to_numpy(dtype=np.float64))
        q_slices.append((pos, pos + n))
        pos += n

    all_c = sorted(set(lin_cols) | set(lgb_cols) | {"is_cross_beamxbeam", "d_fg_vs_base_max"})
    flat = {c: np.concatenate([fd[c] for fd in feat_dicts]) for c in all_c}
    x_lin = np.column_stack([flat[c] for c in lin_cols])
    x_lgb = np.column_stack([flat[c] for c in lgb_cols])
    y_vec = np.concatenate(y_list)
    q_sizes_arr = np.asarray(q_sizes, dtype=np.int64)

    oof_z = np.zeros(len(y_vec), dtype=np.float64)
    for fold in DEV:
        tr_q = [
            i
            for i, m in enumerate(q_meta)
            if (m[2] != fold) and (not m[3]) and m[4] and (m[0] in TRAIN_SPLITS) and q_sizes[i] >= 2
        ]
        te_q = [i for i, m in enumerate(q_meta) if m[2] == fold]
        assert not ({q_meta[i][5] for i in tr_q} & {q_meta[i][5] for i in te_q}), (
            f"CrossArmDRanker overlap fold {fold}"
        )
        tr_rows = np.concatenate([np.arange(q_slices[i][0], q_slices[i][1]) for i in tr_q])
        act = [float(y_list[i].sum()) > 0.0 and float(y_list[i].sum()) < q_sizes[i] for i in tr_q]
        qw = _balanced_split_weights([q_meta[i][0] for i in tr_q], act)
        cr_f = train_cross_arm_d_ranker(
            x_lin[tr_rows],
            x_lgb[tr_rows],
            y_vec[tr_rows],
            q_sizes_arr[tr_q],
            linear_cols=lin_cols,
            lgb_cols=lgb_cols,
            query_weights=qw,
            seeds=(0, 1, 2, 3, 4, 5, 6),
            num_boost_round=150,
            min_data_in_leaf=50,
        )
        for i in te_q:
            lo, hi = q_slices[i]
            oof_z[lo:hi] = _mol_z(cr_f.score_feature_dict(feat_dicts[i]))
    print(f"[B2-2 CrossArmDRanker] Computed 3-fold OOF stage2_cross_score_z across {len(q_meta)} queries.")
    return oof_z


def _compute_fixed_rte_parity6(d_tbl: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recompute per-query `rte_z`, `rtr_minus_rte_z`, and `penta_with_rtr_z` with fixed `0.05x` crossover RTE.

    Matches live `wide_v6_d_feature_matrix` to `0.00e+00` (`rtr_minus_rte_z`) and `<= 2e-15` (`penta_with_rtr_z`,
    exact sum of `fg_z + rte_z + fp_sep_z + dec_net_z + rtr_z`).
    """
    rte_fix = np.where(
        d_tbl["is_crossover"].to_numpy() == 1,
        d_tbl["rte_score"].to_numpy(dtype=np.float64) * 0.05,
        d_tbl["rte_score"].to_numpy(dtype=np.float64),
    )
    rtr_raw = d_tbl["rtr_d2z"].to_numpy(dtype=np.float64)
    rte_z_out = np.full(len(d_tbl), math.nan, dtype=np.float64)
    rtr_z_out = np.full(len(d_tbl), math.nan, dtype=np.float64)
    smiles_arr = d_tbl["smiles"].to_numpy()
    for _, idx in d_tbl.groupby(KEY, sort=False).indices.items():
        smis = [str(smiles_arr[i]) for i in idx]
        f_arr = _formula_group_arrays(smis)
        rte_z_out[idx] = _affine_stats_v5(rte_fix[idx], f_arr, with_margin=False)[0]
        rtr_z_out[idx] = _affine_stats_v5(rtr_raw[idx], f_arr, with_margin=False)[0]
    rtr_minus_rte_z = rtr_z_out - rte_z_out
    penta_with_rtr_z = (
        np.nan_to_num(d_tbl["fg_z"].to_numpy(dtype=np.float64), nan=0.0)
        + np.nan_to_num(rte_z_out, nan=0.0)
        + np.nan_to_num(d_tbl["fp_sep_z"].to_numpy(dtype=np.float64), nan=0.0)
        + np.nan_to_num(d_tbl["dec_net_z"].to_numpy(dtype=np.float64), nan=0.0)
        + np.nan_to_num(rtr_z_out, nan=0.0)
    )
    return rte_z_out, rtr_minus_rte_z, penta_with_rtr_z


def load_training_capture(root: Path, runs: Path, *, load_b2_donors: bool = True) -> dict[str, Any]:
    """Load the frozen 4,538 dev capture, Arm-R/Arm-D feature tables, and exact reconstructed serving objects."""
    capture = read_dev(root / "s111_oof_promotion_capture.parquet", fold="outer_fold")
    grades = read_dev(root / "s111_oof_grading_table.parquet", [*KEY, "panel_fold", "true_ck", "v6_rr"])
    df = capture.merge(grades, on=KEY, how="inner", validate="one_to_one")
    df["panel"] = df.split.where(~df.split.str.startswith("o-new-held."), "o-new-held")
    has_mh_map: dict[tuple[str, str], bool] = {}
    w6_twin_dir = runs / "W6-DEV-TWIN"
    if w6_twin_dir.exists():
        for panel_dir in sorted(w6_twin_dir.iterdir()):
            kp = panel_dir / "kept_spectra.parquet"
            if kp.exists():
                sp_df = pd.read_parquet(kp, columns=["molecule_id", "adduct"])
                for mid, grp in sp_df.groupby("molecule_id", sort=False)["adduct"]:
                    has_mh_map[(panel_dir.name, str(mid))] = bool((grp == "[M+H]+").any())
    df["has_mh"] = [has_mh_map.get((str(r.panel), str(r.molecule_id)), True) for r in df.itertuples(index=False)]
    if (
        len(df) != 4538
        or not ((df.outer_fold == df.panel_fold) & (df.true_ck.map(panel_fold) == df.panel_fold)).all()
    ):
        raise ValueError("Expected frozen 4,538 dev rows with matching answer-key folds")
    if set(df.loc[df.is_eval_only, "true_ck"]) & set(df.loc[~df.is_eval_only, "true_ck"]):
        raise ValueError("HYGIENE VIOLATION: evaluation-only connectivity key present in training")

    r_cols = [
        *KEY,
        "ck",
        "smiles",
        "arm_r_pos",
        "is_pubchem",
        "is_database",
        "library_score",
        "fragment_explanation",
        "tower_score",
        "fingerprint_separation_score",
        "decoder_score",
        "dec_net",
    ]
    if load_b2_donors:
        r_cols = list(
            dict.fromkeys(
                [*r_cols, "j_spec_min_z", "fg_idf_cosine", "rtr_d2z_z", "spec_sel_z", "pr_z", *NEON_R_EXTRA_COLS]
            )
        )
    r_tbl = read_dev(root / "feature_dump/arm_r_features.parquet", r_cols).sort_values("arm_r_pos")

    d_cols = [
        *KEY,
        "ck",
        "smiles",
        "is_crossover",
        "in_arm_r_below_top40",
        "fg_score",
        "fg_np",
        "fg_gen",
        "dec_spectra",
        "dec_formula",
        "dec_net",
        "rte_score",
        "fp_sep_score",
        "in_wr1",
        "in_fp4",
        "writer_zipf_weight",
        "cbw_max_tan",
        "is_cbw_echo",
    ]
    if load_b2_donors:
        d_cols = list(
            dict.fromkeys(
                [
                    *d_cols,
                    "panel_fold",
                    "true_ck",
                    "is_eval_only",
                    "is_class3",
                    "is_true",
                    "base_zipf_order",
                    "cross_pair_type",
                    "cross_min_beam_rank",
                    "cross_min_pool_rank",
                    "cross_frag_balance",
                    "fg_pred_prec",
                    "fg_meas_rec",
                    "fg_idf_cosine",
                    "fg_min_scan",
                    "fg_excl_gain_vs_base",
                    "fg_excl_loss_vs_base",
                    "fg_excl_net_vs_base",
                    "ws_tokens",
                    "tan_to_pure_base1",
                    "max_tan_pool15",
                    "max_tan_beam5_other",
                    "j_spec_min_z",
                    "j_spec_std_z",
                    "dec_net_per_heavy",
                    "fg_z",
                    "fg_gap",
                    "fp_sep_z",
                    "fp_sep_gap",
                    "dec_spec_z",
                    "dec_net_z",
                    "d_decs_vs_base_max",
                    "writer_seq_inv_rank",
                    *NEON_D_EXTRA_COLS,
                ]
            )
        )
    d_tbl = read_dev(root / "feature_dump/arm_d_candidates.parquet", d_cols)
    d_tbl = d_tbl.loc[d_tbl.in_arm_r_below_top40 != 1].copy()

    if load_b2_donors:
        d_tbl = d_tbl.sort_values([*KEY, "is_crossover", "base_zipf_order", "ck"]).reset_index(drop=True)
        served_json = AppSettings().data_dir / "models/rank_correction/b-wide-v6-dual-arm-twin-dev.json"
        d_tbl["oof_cross_z"] = _compute_oof_cross_z(d_tbl, served_json)
        rte_z_fix, rtr_m_rte_fix, penta_fix = _compute_fixed_rte_parity6(d_tbl)
        d_tbl["rte_z_fixed"] = rte_z_fix
        d_tbl["rtr_minus_rte_z_fixed"] = rtr_m_rte_fix
        d_tbl["penta_with_rtr_z_fixed"] = penta_fix

    # Fast lookup maps
    r_rows = list(r_tbl.itertuples(index=False))
    r_groups = r_tbl.groupby(KEY).indices
    d_echoes = set(d_tbl.loc[d_tbl.is_cbw_echo.eq(1), [*KEY, "ck"]].itertuples(index=False, name=None))
    d_lookup = {(r.split, r.molecule_id, r.ck): r for r in d_tbl.itertuples(index=False)}

    results: list[WideV6ArbitratorResult] = []
    selectors: list[list[str]] = []
    signals_list: list[dict[str, NeonRetrievalSignals]] = []
    arm_d_signals_list: list[dict[str, NeonArmDSignals]] = []
    d1_signals_list: list[NeonArmDSignals | None] = []
    tails: list[tuple[str, ...]] = []
    d0_is_crossover: list[bool] = []
    true_r_rk: list[int] = []
    true_d_rk: list[int] = []
    y_true_lib: list[float] = []

    def _extra_tuple(obj: Any, cols: tuple[str, ...]) -> tuple[float, ...]:
        vals: list[float] = []
        for col in cols:
            v = getattr(obj, col)
            if v is not None:
                fv = float(v)
                vals.append(fv if math.isfinite(fv) else math.nan)
            else:
                vals.append(math.nan)
        return tuple(vals)

    for row in df.itertuples(index=False):
        qkey = (row.split, row.molecule_id)
        ret = [r_rows[i] for i in r_groups.get(qkey, ())]
        if ret and ret[0].arm_r_pos != 1:
            raise ValueError("Missing selector leader in Arm-R table")
        by_r_key = {a.ck: a for a in ret}
        true_a = next((a for a in ret if a.ck == row.true_ck), None)
        y_true_lib.append(
            1.0
            if (
                true_a is not None
                and true_a.library_score is not None
                and math.isfinite(float(true_a.library_score))
                and float(true_a.library_score) > 0.1
            )
            else 0.0
        )
        keys = tuple(row.union_connectivity_keys)
        n_r = len(row.s_r)
        r_keys = keys[:n_r]
        d_keys = keys[n_r:]
        true_r_rk.append(r_keys.index(row.true_ck) + 1 if row.true_ck in r_keys else 0)
        true_d_rk.append(d_keys.index(row.true_ck) + 1 if row.true_ck in d_keys else 0)

        r1_smiles = str(by_r_key[r_keys[0]].smiles) if r_keys and pd.notna(by_r_key[r_keys[0]].smiles) else None

        sig_map: dict[str, NeonRetrievalSignals] = {}
        d_sig_map: dict[str, NeonArmDSignals] = {}
        cands: list[PooledCandidate] = []
        d1_sig: NeonArmDSignals | None = None
        d0_cross = False

        for i, key in enumerate(keys):
            if i < n_r:
                a = by_r_key[key]
                grp = (
                    PoolGroupName.PUBCHEM
                    if a.is_pubchem
                    else PoolGroupName.DATABASE
                    if a.is_database
                    else PoolGroupName.EDITS
                )
                fields: dict[str, Any] = {
                    "groups": frozenset({grp}),
                    "library_score": _opt_float(a.library_score),
                    "tower_score": _opt_float(a.tower_score),
                    "fragment_explanation": _opt_float(a.fragment_explanation),
                    "fingerprint_separation_score": _opt_float(a.fingerprint_separation_score),
                    "decoder_score": _opt_float(a.dec_net),
                    "decoder_formula_score": 0.0,
                }
                sig_map[key] = NeonRetrievalSignals(
                    position=int(a.arm_r_pos),
                    decoder_score=float(a.decoder_score) if a.decoder_score is not None else math.nan,
                    dec_net=float(a.dec_net) if a.dec_net is not None else math.nan,
                    fragment_explanation=(
                        float(a.fragment_explanation) if a.fragment_explanation is not None else math.nan
                    ),
                    tower_score=float(a.tower_score) if a.tower_score is not None else math.nan,
                    fingerprint_separation_score=(
                        float(a.fingerprint_separation_score)
                        if a.fingerprint_separation_score is not None
                        else math.nan
                    ),
                    library_score=float(a.library_score) if a.library_score is not None else math.nan,
                    is_database=float(a.is_database),
                    is_pubchem=float(a.is_pubchem),
                    j_spec_min_z=(
                        float(a.j_spec_min_z)
                        if (load_b2_donors and a.j_spec_min_z is not None and math.isfinite(float(a.j_spec_min_z)))
                        else math.nan
                    ),
                    fg_idf_cosine=(
                        float(a.fg_idf_cosine)
                        if (
                            load_b2_donors and a.fg_idf_cosine is not None and math.isfinite(float(a.fg_idf_cosine))
                        )
                        else math.nan
                    ),
                    rtr_d2z_z=(
                        float(a.rtr_d2z_z)
                        if (load_b2_donors and a.rtr_d2z_z is not None and math.isfinite(float(a.rtr_d2z_z)))
                        else math.nan
                    ),
                    spec_sel_z=(
                        float(a.spec_sel_z)
                        if (load_b2_donors and a.spec_sel_z is not None and math.isfinite(float(a.spec_sel_z)))
                        else math.nan
                    ),
                    pr_z=(
                        float(a.pr_z)
                        if (load_b2_donors and a.pr_z is not None and math.isfinite(float(a.pr_z)))
                        else math.nan
                    ),
                    s_c1=float(row.s_c1[i]) if i < len(row.s_c1) else math.nan,
                    s_r=float(row.s_r[i]) if i < len(row.s_r) else math.nan,
                    smiles=str(a.smiles) if pd.notna(a.smiles) else "",
                    extra=_extra_tuple(a, NEON_R_EXTRA_COLS) if load_b2_donors else (),
                )
            elif i == n_r or load_b2_donors:
                d_idx = i - n_r
                if i == n_r and key != row.arm_d0_key:
                    raise ValueError("Arm D leader misaligned")
                d_row = d_lookup.get((row.split, row.molecule_id, key))
                if d_row is None:
                    fields = {"is_cbw_echo": (row.split, row.molecule_id, key) in d_echoes}
                else:
                    is_c = bool(d_row.is_crossover == 1)
                    if i == n_r:
                        d0_cross = is_c
                    in_wr1 = row.d0_in_wr1 if i == n_r else bool(d_row.in_wr1 == 1)
                    in_fp4 = row.d0_in_fp4 if i == n_r else bool(d_row.in_fp4 == 1)
                    is_echo = row.d0_is_cbw_echo if i == n_r else bool(d_row.is_cbw_echo == 1)
                    fields = {
                        "in_wr1": in_wr1,
                        "in_fp4": in_fp4,
                        "is_cbw_echo": is_echo,
                        "cbw_max_tan": _opt_float(d_row.cbw_max_tan),
                        "decoder_score": _opt_float(d_row.dec_spectra),
                        "decoder_formula_score": _opt_float(d_row.dec_formula),
                        "fragment_explanation": _opt_float(d_row.fg_score),
                        "tower_score": _opt_float(d_row.rte_score),
                        "fingerprint_separation_score": _opt_float(d_row.fp_sep_score),
                        "writer_zipf_weight": _opt_float(d_row.writer_zipf_weight),
                    }
                    # Trap-1 exact tan_to_r_star vs R1 (NOT SelR1!) when Batch-2 donors are enabled.
                    tan_r1 = (
                        morgan2_tanimoto(str(d_row.smiles), r1_smiles)
                        if (load_b2_donors and r1_smiles and pd.notna(d_row.smiles))
                        else math.nan
                    )
                    d_sig = NeonArmDSignals(
                        fg2_mean=resolve_fg2_mean(d_row.fg_score, d_row.fg_np, d_row.fg_gen),
                        tan_to_r_star=tan_r1,
                        tan_to_pure_base1=(
                            float(d_row.tan_to_pure_base1)
                            if (load_b2_donors and pd.notna(d_row.tan_to_pure_base1))
                            else math.nan
                        ),
                        max_tan_pool15=(
                            float(d_row.max_tan_pool15)
                            if (load_b2_donors and pd.notna(d_row.max_tan_pool15))
                            else math.nan
                        ),
                        max_tan_beam5_other=(
                            float(d_row.max_tan_beam5_other)
                            if (load_b2_donors and pd.notna(d_row.max_tan_beam5_other))
                            else math.nan
                        ),
                        stage2_cross_score_z=(
                            float(d_row.oof_cross_z)
                            if (load_b2_donors and pd.notna(d_row.oof_cross_z))
                            else math.nan
                        ),
                        is_crossover=1.0 if is_c else 0.0,
                        cross_frag_balance=(
                            float(d_row.cross_frag_balance)
                            if (load_b2_donors and pd.notna(d_row.cross_frag_balance))
                            else math.nan
                        ),
                        j_spec_min_z=(
                            float(d_row.j_spec_min_z)
                            if (load_b2_donors and pd.notna(d_row.j_spec_min_z))
                            else math.nan
                        ),
                        j_spec_std_z=(
                            float(d_row.j_spec_std_z)
                            if (load_b2_donors and pd.notna(d_row.j_spec_std_z))
                            else math.nan
                        ),
                        dec_net_per_heavy=(
                            float(d_row.dec_net_per_heavy)
                            if (load_b2_donors and pd.notna(d_row.dec_net_per_heavy))
                            else math.nan
                        ),
                        fg_z=float(d_row.fg_z) if (load_b2_donors and pd.notna(d_row.fg_z)) else math.nan,
                        fg_gap=float(d_row.fg_gap) if (load_b2_donors and pd.notna(d_row.fg_gap)) else math.nan,
                        rte_z=(
                            float(d_row.rte_z_fixed)
                            if (load_b2_donors and pd.notna(d_row.rte_z_fixed))
                            else math.nan
                        ),
                        fp_sep_z=float(d_row.fp_sep_z)
                        if (load_b2_donors and pd.notna(d_row.fp_sep_z))
                        else math.nan,
                        dec_spec_z=(
                            float(d_row.dec_spec_z) if (load_b2_donors and pd.notna(d_row.dec_spec_z)) else math.nan
                        ),
                        dec_net_z=(
                            float(d_row.dec_net_z) if (load_b2_donors and pd.notna(d_row.dec_net_z)) else math.nan
                        ),
                        writer_seq_inv_rank=(
                            float(d_row.writer_seq_inv_rank)
                            if (load_b2_donors and pd.notna(d_row.writer_seq_inv_rank))
                            else math.nan
                        ),
                        arm_d_score=float(row.s_d[d_idx]) if d_idx < len(row.s_d) else math.nan,
                        rtr_minus_rte_z=(
                            float(d_row.rtr_minus_rte_z_fixed)
                            if (load_b2_donors and pd.notna(d_row.rtr_minus_rte_z_fixed))
                            else math.nan
                        ),
                        penta_with_rtr_z=(
                            float(d_row.penta_with_rtr_z_fixed)
                            if (load_b2_donors and pd.notna(d_row.penta_with_rtr_z_fixed))
                            else math.nan
                        ),
                        d_decs_vs_base_max=(
                            float(d_row.d_decs_vs_base_max)
                            if (load_b2_donors and pd.notna(d_row.d_decs_vs_base_max))
                            else math.nan
                        ),
                        fp_sep_gap=(
                            float(d_row.fp_sep_gap) if (load_b2_donors and pd.notna(d_row.fp_sep_gap)) else math.nan
                        ),
                        rte_scaled=scale_offline_crossover_rte(d_row.rte_score, is_c),
                        smiles=str(d_row.smiles) if pd.notna(d_row.smiles) else "",
                        extra=_extra_tuple(d_row, NEON_D_EXTRA_COLS) if load_b2_donors else (),
                    )
                    d_sig_map[key] = d_sig
                    if i == n_r:
                        d1_sig = d_sig
            else:
                fields = {"is_cbw_echo": (row.split, row.molecule_id, key) in d_echoes}
            cands.append(
                PooledCandidate.model_construct(smiles=key, structure_key=key, mass_error_ppm=0.0, **fields)
            )

        lookup = dict(zip(keys, cands, strict=True))
        union = QuotaUnion(
            arm_r=tuple(cands[:n_r]),
            arm_d=tuple(cands[n_r:]),
            candidates=tuple(cands),
            connectivity_keys=keys,
            arm_d_mask=tuple(row.union_arm_d_mask),
        )
        flags = tuple(row.arbitrator_ranked_is_arm_d)
        res = WideV6ArbitratorResult(
            ranked_candidates=tuple(lookup[k] for k in row.arbitrator_ranked_keys),
            ranked_keys=tuple(row.arbitrator_ranked_keys),
            ranked_is_arm_d=flags,
            ranked_probabilities=tuple(row.arbitrator_ranked_probabilities),
            union=union,
            union_probabilities=tuple(row.union_probabilities),
            s_c1=np.asarray(row.s_c1, dtype=np.float64),
            s_r=np.asarray(row.s_r, dtype=np.float64),
            s_d=np.asarray(row.s_d, dtype=np.float64),
            g_v5=float(row.g_v5),
            max_lib=float(row.max_lib_full_pool),
            pi_d=float(row.pi_d),
            tier=int(row.tier),
            tier_reason=str(row.tier_reason),
            falsification=FalsificationVerdict(
                passed=bool(row.gate_passed),
                delta_fg=float(row.gate_delta_fg),
                delta_rte=float(row.gate_delta_rte),
                delta_dec_net=float(row.gate_delta_dec_net),
                is_cbw_echo=bool(row.gate_is_cbw_echo),
                max_lib=float(row.max_lib_full_pool),
                reason=str(row.gate_reason),
            ),
            arm_d_in_top5=sum(flags[:5]),
            arm_d_in_top20=sum(flags[:20]),
            arm_d_in_top25=sum(flags[:25]),
        )
        ctrl = tuple(row.final_emitted_keys)
        tail = ctrl[len(res.ranked_keys) :]
        if res.ranked_keys + tail != ctrl or not math.isclose(rr(ctrl, row.true_ck), row.v6_rr, abs_tol=1e-7):
            raise ValueError("BASE control mismatch")
        results.append(res)
        selectors.append([a.ck for a in ret])
        signals_list.append(sig_map)
        arm_d_signals_list.append(d_sig_map)
        d1_signals_list.append(d1_sig)
        tails.append(tail)
        d0_is_crossover.append(d0_cross)

    df["d0_cross"] = d0_is_crossover
    df["true_r_rk"] = true_r_rk
    df["true_d_rk"] = true_d_rk
    df["true_in_r"] = df.true_r_rk > 0
    df["true_in_d"] = df.true_d_rk > 0
    df["true_in_u"] = df.true_in_r | df.true_in_d
    df["y_true_lib"] = y_true_lib

    return {
        "df": df,
        "results": results,
        "selectors": selectors,
        "signals": signals_list,
        "arm_d_signals": arm_d_signals_list,
        "d1_signals": d1_signals_list,
        "tails": tails,
    }


def load_dev_bundle(root: Path, runs: Path, *, load_b2_donors: bool = True) -> dict[str, Any]:
    """Attach the historical predictions for the strict replay checks only."""
    bundle = load_training_capture(root, runs, load_b2_donors=load_b2_donors)
    df = bundle["df"]
    # Load saved reference runs for parity & paired comparisons
    ref_runs = [("BASE", "ASTRA-OOF-BASE"), ("C", "ASTRA-OOF-C"), ("DVOTE", "ASTRA-D-VOTE")]
    if (runs / "NEON-ASTRA-B1").exists():
        ref_runs.append(("B1", "NEON-ASTRA-B1"))
    if (runs / "NEON-ASTRA-B2").exists():
        ref_runs.append(("B2", "NEON-ASTRA-B2"))
    if (runs / "NEON-ASTRA-B3").exists():
        ref_runs.append(("B3", "NEON-ASTRA-B3"))
    if (runs / "NEON-ASTRA-B4").exists():
        ref_runs.append(("B4", "NEON-ASTRA-B4"))
    if (runs / "NEON-ASTRA-B5").exists():
        ref_runs.append(("B5", "NEON-ASTRA-B5"))
    if (runs / "NEON-ASTRA-B6").exists():
        ref_runs.append(("B6", "NEON-ASTRA-B6"))
    if (runs / "NEON-ASTRA-B7").exists():
        ref_runs.append(("B7", "NEON-ASTRA-B7"))
    if (runs / "NEON-ASTRA-B8").exists():
        ref_runs.append(("B8", "NEON-ASTRA-B8"))
    if (runs / "NEON-ASTRA-B9").exists():
        ref_runs.append(("B9", "NEON-ASTRA-B9"))
    if (runs / "NEON-ASTRA-B10").exists():
        ref_runs.append(("B10", "NEON-ASTRA-B10"))
    if (runs / "NEON-ASTRA-B11").exists():
        ref_runs.append(("B11", "NEON-ASTRA-B11"))
    if (runs / "NEON-ASTRA-B12").exists():
        ref_runs.append(("B12", "NEON-ASTRA-B12"))
    if (runs / "S116-J3").exists():
        ref_runs.append(("S116_J3", "S116-J3"))
    for tag, run_id in ref_runs:
        scores: dict[tuple[str, str], float] = {}
        orders: dict[tuple[str, str], list[str]] = {}
        for panel in df.panel.unique():
            folder = runs / run_id / panel
            sc = read_molecule_scores(folder / "molecule_scores.csv", strict=True)
            rk = pd.read_parquet(folder / "connectivity_order.parquet")
            for ck, val in sc.items():
                scores[(panel, ck)] = float(val)
            for ck, ks in zip(rk.ck, rk.ordered_keys, strict=True):
                orders[(panel, ck)] = list(ks)
        df[f"rr_{tag}"] = [scores[(p, ck)] for p, ck in zip(df.panel, df.true_ck, strict=True)]
        df[f"keys_{tag}"] = [orders[(p, ck)] for p, ck in zip(df.panel, df.true_ck, strict=True)]

    return bundle


def verify_dvote_parity(bundle: dict[str, Any]) -> None:
    """Assert exact 0.00e+00 reproduction of ASTRA-D-VOTE via serving AstraVote + ASTRA-OOF-C."""
    df = bundle["df"]
    results = bundle["results"]
    signals = bundle["signals"]
    d1_sigs = bundle["d1_signals"]

    # Build legacy VOTE_COLUMNS matrix (unfixed crossover RTE, raw fg_score) to verify bit-exact parity
    x_rows = []
    valid = []
    for res, sig in zip(results, signals, strict=True):
        if res.union.arm_r and res.union.arm_d and all(c.smiles in sig for c in res.union.arm_r):
            # Replicate exact astra_vote.vote_features (raw fg_score, raw tower_score)
            x_rows.append(neon_vote_features(res, sig, d1_signals=None, use_unified_fg2_mean=False))
            valid.append(True)
        else:
            x_rows.append(np.zeros(len(VOTE_COLUMNS), dtype=np.float64))
            valid.append(False)
    # Wait: normalize_serving_rte inside neon_vote_features(d1_signals=None) scales >2.0 crossovers;

    from src.candidates.astra_vote import vote_features as legacy_vote_features

    x_legacy = np.vstack(
        [
            legacy_vote_features(res, sig) if ok else np.zeros(len(VOTE_COLUMNS), dtype=np.float64)
            for res, sig, ok in zip(results, signals, valid, strict=True)
        ]
    )
    r1_ck = np.array([res.union.connectivity_keys[0] if res.union.arm_r else None for res in results])
    d1_ck = np.array(
        [res.union.connectivity_keys[len(res.union.arm_r)] if res.union.arm_d else None for res in results]
    )
    true_ck = df["true_ck"].to_numpy()
    decisive = (
        (~df.is_eval_only.to_numpy())
        & df.split.isin(TRAIN_SPLITS).to_numpy()
        & np.array(valid)
        & (~df.gate_is_cbw_echo.to_numpy())
        & ((r1_ck == true_ck) | (d1_ck == true_ck))
    )
    y = (d1_ck == true_ck).astype(np.float64)
    folds = df["panel_fold"].to_numpy()

    vote_by_fold: dict[int, AstraVote] = {}
    for f in DEV:
        held = folds == f
        tr = decisive & (~held)
        assert not (set(true_ck[tr]) & set(true_ck[held])), f"Overlap in fold {f}"
        pspec = fit_pair_spec(x_legacy[tr], y[tr], VOTE_COLUMNS)
        vote_by_fold[f] = AstraVote(
            AstraVoteSpec(
                columns=pspec.columns,
                center=pspec.center,
                scale=pspec.scale,
                intercept=pspec.intercept,
                coefficients=pspec.coefficients,
                booster=pspec.booster,
            )
        )

    c_keys = df["keys_C"].tolist()
    repro_rr = np.zeros(len(df), dtype=np.float64)
    for i, (res, sig) in enumerate(zip(results, signals, strict=True)):
        ks = c_keys[i]

        c_res = res.model_copy(
            update={
                "ranked_keys": tuple(ks),
                "ranked_candidates": tuple(
                    next(c for c in res.union.candidates if c.structure_key == k)
                    if k in res.union.connectivity_keys
                    else PooledCandidate.model_construct(smiles=k, structure_key=k, mass_error_ppm=0.0)
                    for k in ks
                ),
                "ranked_is_arm_d": tuple(k in res.union.arm_d_keys for k in ks),
                "ranked_probabilities": tuple(
                    res.union_probabilities[res.union.connectivity_keys.index(k)]
                    if k in res.union.connectivity_keys
                    else 0.0
                    for k in ks
                ),
            }
        )
        voted = vote_by_fold[int(folds[i])].apply(c_res, sig)
        repro_rr[i] = rr(voted.ranked_keys, str(true_ck[i]))

    max_err = float(np.max(np.abs(repro_rr - df["rr_DVOTE"].to_numpy())))
    print(f"[Parity Check] Serving AstraVote vs saved ASTRA-D-VOTE: max_abs_err = {max_err:.2e}")
    if max_err >= 1e-7:
        raise ValueError(f"ASTRA-D-VOTE parity check failed: max_abs_err={max_err}")
    # Also verify d1_signals are populated for every row with Arm D
    assert all((d is not None) == bool(res.union.arm_d) for d, res in zip(d1_sigs, results, strict=True))


def fit_oof_calibrated_pi_d(
    bundle: dict[str, Any],
    *,
    l2: float = 0.025,
    use_unified_fg2_mean: bool = True,
) -> tuple[dict[int, CalibratedPiDSpec], np.ndarray]:
    """Fit `[B1-3]` clean OOF `CalibratedPiDSpec` (l2=0.025, fixed crossover RTE, refitted temps)."""
    df = bundle["df"]
    results = bundle["results"]
    signals = bundle["signals"]
    d1_sigs = bundle["d1_signals"]

    x_pi = np.vstack(
        [
            pi_d_cal_features(res, sig, d1s, use_unified_fg2_mean=use_unified_fg2_mean)
            if (res.union.arm_r and res.union.arm_d)
            else np.zeros(len(PI_D_CAL_COLUMNS), dtype=np.float64)
            for res, sig, d1s in zip(results, signals, d1_sigs, strict=True)
        ]
    )
    has_both = np.array([bool(res.union.arm_r and res.union.arm_d) for res in results])
    tr_base = (~df.is_eval_only.to_numpy()) & df.split.isin(TRAIN_SPLITS).to_numpy()
    tr_u = tr_base & df.true_in_u.to_numpy() & has_both
    y_d = df.true_in_d.to_numpy(dtype=np.float64)
    folds = df["panel_fold"].to_numpy()
    cks = df["true_ck"].to_numpy()
    assert not (tr_u & df.is_eval_only.to_numpy()).any(), "HYGIENE VIOLATION"

    specs: dict[int, CalibratedPiDSpec] = {}
    oof_pi = np.zeros(len(df), dtype=np.float64)

    for f in DEV:
        held = folds == f
        tr = tr_u & (~held)
        assert not (set(cks[tr]) & set(cks[held])), f"true_ck overlap on fold {f}"
        center, scale, intercept, coefs = fit_l2_logistic(x_pi[tr], y_d[tr], l2=l2)

        # Refit OOF within-arm temperatures strictly on non-eval-only training folds!
        tr_r_idx = np.where(tr_base & (~held) & df.true_in_r.to_numpy())[0]
        tr_d_idx = np.where(tr_base & (~held) & df.true_in_d.to_numpy())[0]
        d_samps = [(results[i].s_d, int(df.true_d_rk.iloc[i]) - 1) for i in tr_d_idx]

        def nll_d(lt: np.ndarray, samples: list[tuple[np.ndarray, int]] = d_samps) -> float:
            td = math.exp(float(lt[0]))
            return float(np.mean([-math.log(max(softmax_over_tau(s, td)[y], 1e-12)) for s, y in samples]))

        res_d = minimize(
            nll_d,
            [math.log(0.8)],
            method="L-BFGS-B",
            bounds=[(math.log(0.1), math.log(5.0))],
        )
        tau_d = math.exp(float(res_d.x[0]))

        r_samps = [
            (results[i].s_c1, results[i].s_r, results[i].g_v5, int(df.true_r_rk.iloc[i]) - 1) for i in tr_r_idx
        ]

        def nll_r(
            lt: np.ndarray,
            samples: list[tuple[np.ndarray, np.ndarray, float, int]] = r_samps,
        ) -> float:
            tc, tr_ = math.exp(float(lt[0])), math.exp(float(lt[1]))
            return float(
                np.mean(
                    [
                        -math.log(
                            max((g * softmax_over_tau(sc, tc) + (1.0 - g) * softmax_over_tau(sr, tr_))[y], 1e-12)
                        )
                        for sc, sr, g, y in samples
                    ]
                )
            )

        res_r = minimize(
            nll_r,
            [math.log(0.58), math.log(0.60)],
            method="L-BFGS-B",
            bounds=[(math.log(0.1), math.log(5.0))] * 2,
        )
        tau_c1, tau_r = math.exp(float(res_r.x[0])), math.exp(float(res_r.x[1]))

        spec = CalibratedPiDSpec(
            columns=PI_D_CAL_COLUMNS,
            center=tuple(float(v) for v in center),
            scale=tuple(float(v) for v in scale),
            intercept=intercept,
            coefficients=tuple(float(v) for v in coefs),
            prior_offset=0.0,
            booster=None,
            blend_mode="lr",
            tau_c1=tau_c1,
            tau_r=tau_r,
            tau_d=tau_d,
        )
        specs[f] = spec
        rt = CalibratedPiD(spec)
        for i in np.where(held)[0]:
            oof_pi[i] = rt.predict_pi_d(x_pi[i]) if has_both[i] else 0.0

    # Report calibration improvement on eval-only & non-eval union-reachable rows
    ev_u = df.is_eval_only.to_numpy() & df.true_in_u.to_numpy() & has_both
    ne_u = tr_u
    pi_old = df["pi_d"].to_numpy()
    print("\n[B1-3 Calibration Audit: wide-v6 crushed pi_d (l2=1.0) vs clean CalibratedPiD (l2=0.025, fixed RTE)]")
    for lbl, mask in [("Non-eval (train-roster OOF)", ne_u), ("Eval-only (o-new + st-held)", ev_u)]:
        old_s = (
            f"AUC={_roc_auc(y_d[mask], pi_old[mask]):.4f} "
            f"LL={_log_loss(y_d[mask], pi_old[mask]):.4f} "
            f"ECE={_ece10(y_d[mask], pi_old[mask]):.4f}"
        )
        cal_s = (
            f"AUC={_roc_auc(y_d[mask], oof_pi[mask]):.4f} "
            f"LL={_log_loss(y_d[mask], oof_pi[mask]):.4f} "
            f"ECE={_ece10(y_d[mask], oof_pi[mask]):.4f}"
        )
        print(f"  {lbl:28s} | old: {old_s} -> cal: {cal_s}")
    for f in DEV:
        sp = specs[f]
        print(f"  Fold {f} refitted temps: tau_c1={sp.tau_c1:.4f}, tau_r={sp.tau_r:.4f}, tau_d={sp.tau_d:.4f}")
    return specs, oof_pi


def _ck_dedup_weights(cks: np.ndarray) -> np.ndarray:
    counts: dict[str, int] = defaultdict(int)
    for c in cks:
        counts[str(c)] += 1
    return np.asarray([1.0 / counts[str(c)] for c in cks], dtype=np.float64)


def fit_platt_params(
    p_oof: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    l2: float = 0.01,
) -> tuple[float, float]:
    """Fit 2-param Platt calibration `sigmoid(a * logit(p) + b)` with L2 prior `0.5 * l2` toward `(1, 0)`."""
    pc = np.clip(np.asarray(p_oof, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    z = np.log(pc / (1.0 - pc))
    w = np.ones(len(y), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    wn = w / max(float(w.mean()), 1e-12)
    half_l2 = 0.5 * float(l2)

    def obj(ab: np.ndarray) -> float:
        a, b = float(ab[0]), float(ab[1])
        t = a * z + b
        nll = float(np.mean(wn * (np.logaddexp(0.0, t) - t * y)))
        return nll + half_l2 * ((a - 1.0) ** 2 + b**2)

    res = minimize(obj, [1.0, 0.0], method="L-BFGS-B", bounds=[(0.2, 4.0), (-3.0, 3.0)])
    return float(res.x[0]), float(res.x[1])


def _fit_regime_temps_on_mask(
    df: pd.DataFrame,
    results: list[WideV6ArbitratorResult],
    signals: list[dict[str, NeonRetrievalSignals]],
    r_mask: np.ndarray,
    d_mask: np.ndarray,
    *,
    dedup_ck: bool = True,
) -> dict[str, float]:
    """Fit `[B6-2]` 1/ck-weighted regime softmax temperatures (`db/pc/other` & `dual/nondual`) on `results`."""
    tc0, tr0, td0 = _fit_temps_on_mask(df, results, r_mask, d_mask, dedup_ck=dedup_ck)
    cks = df["true_ck"].to_numpy()
    tr_r_idx = np.where(r_mask)[0]
    tr_d_idx = np.where(d_mask)[0]
    if dedup_ck:
        w_r = _ck_dedup_weights(cks[tr_r_idx])
        w_r = w_r / max(float(w_r.mean()), 1e-12)
        w_d = _ck_dedup_weights(cks[tr_d_idx])
        w_d = w_d / max(float(w_d.mean()), 1e-12)
    else:
        w_r = np.ones(len(tr_r_idx), dtype=np.float64)
        w_d = np.ones(len(tr_d_idx), dtype=np.float64)

    def _fit_d_sub(idxs: np.ndarray, wts: np.ndarray) -> float:
        samps = [
            (results[i].s_d, int(df.true_d_rk.iloc[i]) - 1, float(wt)) for i, wt in zip(idxs, wts, strict=True)
        ]
        if len(samps) < 15:
            return td0

        def nll_sub(lt: np.ndarray, samples: list[tuple[np.ndarray, int, float]] = samps) -> float:
            td = math.exp(float(lt[0]))
            return float(np.mean([-wt * math.log(max(softmax_over_tau(s, td)[y], 1e-12)) for s, y, wt in samples]))

        res_opt = minimize(
            nll_sub,
            [math.log(td0)],
            method="L-BFGS-B",
            bounds=[(math.log(0.15), math.log(4.0))],
        )
        return math.exp(float(res_opt.x[0]))

    is_dual = np.array(
        [
            bool(results[i].union.arm_d and results[i].union.arm_d[0].in_wr1 and results[i].union.arm_d[0].in_fp4)
            for i in tr_d_idx
        ],
        dtype=bool,
    )
    td_dual = _fit_d_sub(tr_d_idx[is_dual], w_d[is_dual])
    td_nondual = _fit_d_sub(tr_d_idx[~is_dual], w_d[~is_dual])

    def _r_cat(idx: int) -> str:
        res = results[idx]
        if res.union.arm_r and res.union.arm_r[0].smiles in signals[idx]:
            s0 = signals[idx][res.union.arm_r[0].smiles]
            if s0.is_database >= 0.5:
                return "db"
            if s0.is_pubchem >= 0.5:
                return "pc"
        return "other"

    r_samps = [
        (results[i].s_c1, results[i].s_r, results[i].g_v5, int(df.true_r_rk.iloc[i]) - 1, float(w_r[k]), _r_cat(i))
        for k, i in enumerate(tr_r_idx)
    ]

    def nll_r_reg(
        params: np.ndarray,
        samples: list[tuple[np.ndarray, np.ndarray, float, int, float, str]] = r_samps,
    ) -> float:
        tc, t_db, t_pc, t_ot = (math.exp(float(v)) for v in params)
        tmap = {"db": t_db, "pc": t_pc, "other": t_ot}
        return float(
            np.mean(
                [
                    -wt
                    * math.log(
                        max(
                            (g * softmax_over_tau(sc, tc) + (1.0 - g) * softmax_over_tau(sr, tmap[cat]))[y],
                            1e-12,
                        )
                    )
                    for sc, sr, g, y, wt, cat in samples
                ]
            )
        )

    res_rr = minimize(
        nll_r_reg,
        [math.log(tc0), math.log(tr0), math.log(tr0), math.log(tr0)],
        method="L-BFGS-B",
        bounds=[(math.log(0.15), math.log(4.0))] * 4,
    )
    tc_reg, tr_db, tr_pc, tr_ot = (math.exp(float(v)) for v in res_rr.x)
    return {
        "tau_c1": tc_reg,
        "tau_r": tr0,
        "tau_d": td0,
        "tau_r_db": tr_db,
        "tau_r_pc": tr_pc,
        "tau_r_other": tr_ot,
        "tau_d_dual": td_dual,
        "tau_d_nondual": td_nondual,
    }


def _fit_temps_on_mask(
    df: pd.DataFrame,
    results: list[WideV6ArbitratorResult],
    r_mask: np.ndarray,
    d_mask: np.ndarray,
    *,
    dedup_ck: bool,
) -> tuple[float, float, float]:
    """Fit within-arm softmax temperatures `(tau_c1, tau_r, tau_d)` by NLL minimization."""
    cks = df["true_ck"].to_numpy()
    tr_r_idx = np.where(r_mask)[0]
    tr_d_idx = np.where(d_mask)[0]
    if dedup_ck:
        w_r = _ck_dedup_weights(cks[tr_r_idx])
        w_r = w_r / max(float(w_r.mean()), 1e-12)
        w_d = _ck_dedup_weights(cks[tr_d_idx])
        w_d = w_d / max(float(w_d.mean()), 1e-12)
    else:
        w_r = np.ones(len(tr_r_idx), dtype=np.float64)
        w_d = np.ones(len(tr_d_idx), dtype=np.float64)

    d_samps = [(results[i].s_d, int(df.true_d_rk.iloc[i]) - 1, float(w_d[k])) for k, i in enumerate(tr_d_idx)]

    def nll_d(lt: np.ndarray, samples: list[tuple[np.ndarray, int, float]] = d_samps) -> float:
        td = math.exp(float(lt[0]))
        return float(np.mean([-wt * math.log(max(softmax_over_tau(s, td)[y], 1e-12)) for s, y, wt in samples]))

    tau_d = math.exp(
        float(minimize(nll_d, [math.log(0.8)], method="L-BFGS-B", bounds=[(math.log(0.1), math.log(5.0))]).x[0])
    )
    r_samps = [
        (results[i].s_c1, results[i].s_r, results[i].g_v5, int(df.true_r_rk.iloc[i]) - 1, float(w_r[k]))
        for k, i in enumerate(tr_r_idx)
    ]

    def nll_r(
        lt: np.ndarray,
        samples: list[tuple[np.ndarray, np.ndarray, float, int, float]] = r_samps,
    ) -> float:
        tc, tr_ = math.exp(float(lt[0])), math.exp(float(lt[1]))
        return float(
            np.mean(
                [
                    -wt
                    * math.log(
                        max(
                            (g * softmax_over_tau(sc, tc) + (1.0 - g) * softmax_over_tau(sr, tr_))[y],
                            1e-12,
                        )
                    )
                    for sc, sr, g, y, wt in samples
                ]
            )
        )

    init_r = [math.log(0.65), math.log(0.58)] if dedup_ck else [math.log(0.58), math.log(0.60)]
    res_r = minimize(nll_r, init_r, method="L-BFGS-B", bounds=[(math.log(0.1), math.log(5.0))] * 2)
    return math.exp(float(res_r.x[0])), math.exp(float(res_r.x[1])), tau_d


def _apply_oof_false_lib_results(
    bundle: dict[str, Any],
    false_lib_specs: Mapping[int, FalseLibraryGateSpec],
) -> list[WideV6ArbitratorResult]:
    """Return OOF `g_eff`-updated `WideV6ArbitratorResult` list strictly using held-fold false-lib gates."""
    folds = bundle["df"]["panel_fold"].to_numpy()
    clfs = {f: build_classifier(sp.model) for f, sp in false_lib_specs.items()}
    return [
        apply_false_lib_gate(res, sig, false_lib_specs[int(folds[i])], clfs[int(folds[i])])
        for i, (res, sig) in enumerate(zip(bundle["results"], bundle["signals"], strict=True))
    ]


def fit_oof_calibrated_pi_d_b2(
    bundle: dict[str, Any],
    *,
    columns: tuple[str, ...] = NEON_B2_VOTE_COLUMNS,
    l2: float = 0.025,
    num_boost_round: int = 80,
    num_leaves: int = 7,
    max_depth: int = 3,
    min_data_in_leaf: int = 35,
    lambda_l2: float = 5.0,
    feature_fraction: float = 0.8,
    use_unified_fg2_mean: bool = False,
    results_override: list[WideV6ArbitratorResult] | None = None,
) -> tuple[dict[int, CalibratedPiDSpec], np.ndarray]:
    """Fit `[B3-1]`/`[B5]` OOF `CalibratedPiDSpec` (1/ck dedup, `min(LR, GB)` + 1/ck temps)."""
    df = bundle["df"]
    results = results_override if results_override is not None else bundle["results"]
    signals = bundle["signals"]
    d1_sigs = bundle["d1_signals"]

    has_both = np.array(
        [
            bool(res.union.arm_r and res.union.arm_d and all(c.smiles in sig for c in res.union.arm_r))
            for res, sig in zip(results, signals, strict=True)
        ]
    )
    x_mat = np.vstack(
        [
            neon_vote_features(res, sig, d1s, columns=columns, use_unified_fg2_mean=use_unified_fg2_mean)
            if ok
            else np.zeros(len(columns), dtype=np.float64)
            for res, sig, d1s, ok in zip(results, signals, d1_sigs, has_both, strict=True)
        ]
    )
    tr_base = (~df.is_eval_only.to_numpy()) & df.split.isin(TRAIN_SPLITS).to_numpy()
    tr_u = tr_base & df.true_in_u.to_numpy() & has_both
    y_d = df.true_in_d.to_numpy(dtype=np.float64)
    folds = df["panel_fold"].to_numpy()
    cks = df["true_ck"].to_numpy()
    assert not (tr_u & df.is_eval_only.to_numpy()).any(), "HYGIENE VIOLATION"

    specs: dict[int, CalibratedPiDSpec] = {}
    oof_pi = np.zeros(len(df), dtype=np.float64)
    for f in DEV:
        held = folds == f
        tr = tr_u & (~held)
        assert not (set(cks[tr]) & set(cks[held])), f"true_ck overlap on fold {f}"
        w_tr = _ck_dedup_weights(cks[tr])
        pair = fit_pair_spec(
            x_mat[tr],
            y_d[tr],
            columns,
            weights=w_tr,
            l2=l2,
            num_boost_round=num_boost_round,
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_data_in_leaf=min_data_in_leaf,
            lambda_l2=lambda_l2,
            feature_fraction=feature_fraction,
        )
        tau_c1, tau_r, tau_d = _fit_temps_on_mask(
            df,
            results,
            tr_base & (~held) & df.true_in_r.to_numpy(),
            tr_base & (~held) & df.true_in_d.to_numpy(),
            dedup_ck=True,
        )
        spec = CalibratedPiDSpec(
            columns=columns,
            center=pair.center,
            scale=pair.scale,
            intercept=pair.intercept,
            coefficients=pair.coefficients,
            prior_offset=0.0,
            booster=pair.booster,
            blend_mode="min",
            tau_c1=tau_c1,
            tau_r=tau_r,
            tau_d=tau_d,
        )
        specs[f] = spec
        rt = CalibratedPiD(spec)
        for i in np.where(held)[0]:
            oof_pi[i] = rt.predict_pi_d(x_mat[i]) if has_both[i] else 0.0

    ev_u = df.is_eval_only.to_numpy() & df.true_in_u.to_numpy() & has_both
    pi_old = df["pi_d"].to_numpy()
    schema_tag = f"{len(columns)}f"
    print(
        f"\n[CalibratedPiD on {schema_tag} (1/ck dedup, r{num_boost_round}/lv{num_leaves}/cs{feature_fraction}, "
        "min(LR, GB)) vs wide-v6 crushed pi_d]"
    )
    for lbl, mask in [("Non-eval (train-roster OOF)", tr_u), ("Eval-only (o-new + st-held)", ev_u)]:
        old_s = (
            f"AUC={_roc_auc(y_d[mask], pi_old[mask]):.4f} "
            f"LL={_log_loss(y_d[mask], pi_old[mask]):.4f} "
            f"ECE={_ece10(y_d[mask], pi_old[mask]):.4f}"
        )
        cal_s = (
            f"AUC={_roc_auc(y_d[mask], oof_pi[mask]):.4f} "
            f"LL={_log_loss(y_d[mask], oof_pi[mask]):.4f} "
            f"ECE={_ece10(y_d[mask], oof_pi[mask]):.4f}"
        )
        print(f"  {lbl:28s} | old: {old_s} -> {schema_tag} min: {cal_s}")
    for f in DEV:
        sp = specs[f]
        print(f"  Fold {f} 1/ck temps: tau_c1={sp.tau_c1:.4f}, tau_r={sp.tau_r:.4f}, tau_d={sp.tau_d:.4f}")
    return specs, oof_pi


def fit_oof_calibrated_pi_d_b6(
    bundle: dict[str, Any],
    *,
    columns: tuple[str, ...] = NEON_B5_PID_COLUMNS,
    blend_mode: Literal["platt_geom2", "platt_geom3", "platt_mean3"] = "platt_geom3",
    conservative_mode: Literal["min_lr_tree_mean", "min3"] = "min3",
    use_regime_temps: bool = True,
    use_regime_platt: bool = False,
    l2: float = 0.025,
    l2_grid: tuple[float, ...] = (0.008, 0.025, 0.08),
    num_boost_round: int = 80,
    num_leaves: int = 7,
    max_depth: int = 3,
    min_data_in_leaf: int = 35,
    lambda_l2: float = 5.0,
    feature_fraction: float = 0.8,
    use_unified_fg2_mean: bool = False,
    results_override: list[WideV6ArbitratorResult] | None = None,
) -> tuple[dict[int, CalibratedPiDSpec], np.ndarray, dict[str, np.ndarray]]:
    """Fit `[B6-1/2/5]` OOF nested-Platt calibrated `CalibratedPiDSpec` (1/ck dedup, strict inner-OOF Platt)."""
    df = bundle["df"]
    results = results_override if results_override is not None else bundle["results"]
    signals = bundle["signals"]
    d1_sigs = bundle["d1_signals"]

    has_both = np.array(
        [
            bool(res.union.arm_r and res.union.arm_d and all(c.smiles in sig for c in res.union.arm_r))
            for res, sig in zip(results, signals, strict=True)
        ]
    )
    x_mat = np.vstack(
        [
            neon_vote_features(res, sig, d1s, columns=columns, use_unified_fg2_mean=use_unified_fg2_mean)
            if ok
            else np.zeros(len(columns), dtype=np.float64)
            for res, sig, d1s, ok in zip(results, signals, d1_sigs, has_both, strict=True)
        ]
    )
    tr_base = (~df.is_eval_only.to_numpy()) & df.split.isin(TRAIN_SPLITS).to_numpy()
    tr_u = tr_base & df.true_in_u.to_numpy() & has_both
    y_d = df.true_in_d.to_numpy(dtype=np.float64)
    folds = df["panel_fold"].to_numpy()
    cks = df["true_ck"].to_numpy()
    assert not (tr_u & df.is_eval_only.to_numpy()).any(), "HYGIENE VIOLATION"

    is_3v = blend_mode in ("platt_geom3", "platt_mean3")
    specs: dict[int, CalibratedPiDSpec] = {}
    oof_pi = np.zeros(len(df), dtype=np.float64)
    oof_views: dict[str, np.ndarray] = {
        "lr": np.zeros(len(df), dtype=np.float64),
        "gb": np.zeros(len(df), dtype=np.float64),
        "et": np.zeros(len(df), dtype=np.float64),
        "cons": np.zeros(len(df), dtype=np.float64),
    }

    for f in DEV:
        held = folds == f
        tr = tr_u & (~held)
        assert not (set(cks[tr]) & set(cks[held])), f"true_ck overlap on outer fold {f}"
        tr_idx = np.where(tr)[0]
        w_tr = _ck_dedup_weights(cks[tr_idx])

        # Strict nested inner-OOF Platt fit over the 2 training folds ONLY (zero validation fold peeking!).
        inner_folds = [k for k in DEV if k != f]
        p_in_lr = np.zeros(len(tr_idx), dtype=np.float64)
        p_in_gb = np.zeros(len(tr_idx), dtype=np.float64)
        p_in_et = np.zeros(len(tr_idx), dtype=np.float64)
        f_tr = folds[tr_idx]
        ck_tr = cks[tr_idx]
        x_tr = x_mat[tr_idx]
        y_tr = y_d[tr_idx]

        for fi in inner_folds:
            m_va = f_tr == fi
            m_tr = ~m_va
            assert not (set(ck_tr[m_tr]) & set(ck_tr[m_va])), f"true_ck overlap on nested inner fold {f}/{fi}"
            w_in = _ck_dedup_weights(ck_tr[m_tr])
            if is_3v:
                in_spec = fit_three_view_spec(
                    x_tr[m_tr],
                    y_tr[m_tr],
                    columns,
                    weights=w_in,
                    l2_grid=l2_grid,
                    gb_rounds=num_boost_round,
                    et_rounds=num_boost_round + 20,
                    num_leaves=num_leaves,
                    max_depth=max_depth,
                    gb_min_data_in_leaf=min_data_in_leaf,
                    et_min_data_in_leaf=max(20, min_data_in_leaf - 5),
                    lambda_l2=lambda_l2,
                    gb_feature_fraction=min(feature_fraction, 0.75),
                    et_feature_fraction=0.70,
                    bagging_fraction=0.80,
                    combine_mode=conservative_mode,
                )
                in_clf = build_classifier(in_spec)
                for j in np.where(m_va)[0]:
                    pl, pg, pe = in_clf.predict_views(x_tr[j])
                    p_in_lr[j], p_in_gb[j], p_in_et[j] = pl, pg, pe
            else:
                in_pair = fit_pair_spec(
                    x_tr[m_tr],
                    y_tr[m_tr],
                    columns,
                    weights=w_in,
                    l2=l2,
                    num_boost_round=num_boost_round,
                    num_leaves=num_leaves,
                    max_depth=max_depth,
                    min_data_in_leaf=min_data_in_leaf,
                    lambda_l2=lambda_l2,
                    feature_fraction=feature_fraction,
                )
                in_clf_p = PairClassifier(in_pair)
                for j in np.where(m_va)[0]:
                    pl, pg = in_clf_p.predict_proba(x_tr[j])
                    p_in_lr[j], p_in_gb[j] = pl, pg

        platt_lr_hl: tuple[float, float] | None = None
        platt_gb_hl: tuple[float, float] | None = None
        platt_et_hl: tuple[float, float] | None = None
        if use_regime_platt:
            r1_hl_all = np.array(
                [
                    bool(
                        res.union.arm_r
                        and res.union.arm_r[0].smiles in sig
                        and math.isfinite(sig[res.union.arm_r[0].smiles].library_score)
                        and sig[res.union.arm_r[0].smiles].library_score > 0.05
                    )
                    for res, sig in zip(results, signals, strict=True)
                ],
                dtype=bool,
            )
            hl_tr = r1_hl_all[tr_idx]
            nl_tr = ~hl_tr
            platt_lr = fit_platt_params(p_in_lr[nl_tr], y_tr[nl_tr], w_tr[nl_tr])
            platt_gb = fit_platt_params(p_in_gb[nl_tr], y_tr[nl_tr], w_tr[nl_tr])
            platt_et = fit_platt_params(p_in_et[nl_tr], y_tr[nl_tr], w_tr[nl_tr]) if is_3v else None
            platt_lr_hl = fit_platt_params(p_in_lr[hl_tr], y_tr[hl_tr], w_tr[hl_tr])
            platt_gb_hl = fit_platt_params(p_in_gb[hl_tr], y_tr[hl_tr], w_tr[hl_tr])
            platt_et_hl = fit_platt_params(p_in_et[hl_tr], y_tr[hl_tr], w_tr[hl_tr]) if is_3v else None
        else:
            platt_lr = fit_platt_params(p_in_lr, y_tr, w_tr)
            platt_gb = fit_platt_params(p_in_gb, y_tr, w_tr)
            platt_et = fit_platt_params(p_in_et, y_tr, w_tr) if is_3v else None

        if use_regime_temps:
            tdict = _fit_regime_temps_on_mask(
                df,
                results,
                signals,
                tr_base & (~held) & df.true_in_r.to_numpy(),
                tr_base & (~held) & df.true_in_d.to_numpy(),
                dedup_ck=True,
            )
        else:
            tc, tr_, td = _fit_temps_on_mask(
                df,
                results,
                tr_base & (~held) & df.true_in_r.to_numpy(),
                tr_base & (~held) & df.true_in_d.to_numpy(),
                dedup_ck=True,
            )
            tdict = {
                "tau_c1": tc,
                "tau_r": tr_,
                "tau_d": td,
                "tau_r_db": None,
                "tau_r_pc": None,
                "tau_r_other": None,
                "tau_d_dual": None,
                "tau_d_nondual": None,
            }

        if is_3v:
            tv = fit_three_view_spec(
                x_tr,
                y_tr,
                columns,
                weights=w_tr,
                l2_grid=l2_grid,
                gb_rounds=num_boost_round,
                et_rounds=num_boost_round + 20,
                num_leaves=num_leaves,
                max_depth=max_depth,
                gb_min_data_in_leaf=min_data_in_leaf,
                et_min_data_in_leaf=max(20, min_data_in_leaf - 5),
                lambda_l2=lambda_l2,
                gb_feature_fraction=min(feature_fraction, 0.75),
                et_feature_fraction=0.70,
                bagging_fraction=0.80,
                combine_mode=conservative_mode,
            )
            mid_lr = tv.lr_models[len(tv.lr_models) // 2]
            spec = CalibratedPiDSpec(
                columns=columns,
                center=mid_lr.center,
                scale=mid_lr.scale,
                intercept=mid_lr.intercept,
                coefficients=mid_lr.coefficients,
                prior_offset=0.0,
                booster=None,
                blend_mode=blend_mode,
                three_view=tv,
                platt_lr=platt_lr,
                platt_gb=platt_gb,
                platt_et=platt_et,
                platt_lr_has_lib=platt_lr_hl,
                platt_gb_has_lib=platt_gb_hl,
                platt_et_has_lib=platt_et_hl,
                **tdict,
            )
        else:
            pair = fit_pair_spec(
                x_tr,
                y_tr,
                columns,
                weights=w_tr,
                l2=l2,
                num_boost_round=num_boost_round,
                num_leaves=num_leaves,
                max_depth=max_depth,
                min_data_in_leaf=min_data_in_leaf,
                lambda_l2=lambda_l2,
                feature_fraction=feature_fraction,
            )
            spec = CalibratedPiDSpec(
                columns=columns,
                center=pair.center,
                scale=pair.scale,
                intercept=pair.intercept,
                coefficients=pair.coefficients,
                prior_offset=0.0,
                booster=pair.booster,
                blend_mode=blend_mode,
                three_view=None,
                platt_lr=platt_lr,
                platt_gb=platt_gb,
                platt_et=None,
                platt_lr_has_lib=platt_lr_hl,
                platt_gb_has_lib=platt_gb_hl,
                platt_et_has_lib=None,
                **tdict,
            )

        specs[f] = spec
        rt = CalibratedPiD(spec)
        for i in np.where(held & has_both)[0]:
            r0_sig_i = signals[i].get(results[i].union.arm_r[0].smiles)
            r0_lib_i = float(r0_sig_i.library_score) if r0_sig_i is not None else math.nan
            oof_pi[i] = rt.predict_pi_d(x_mat[i], r1_lib=r0_lib_i)
            oof_views["cons"][i] = rt.predict_pi_d_conservative(x_mat[i])
            if rt.three_view is not None:
                pl, pg, pe = rt.three_view.predict_views(x_mat[i])
                oof_views["lr"][i], oof_views["gb"][i], oof_views["et"][i] = pl, pg, pe
            elif rt.model is not None:
                z = rt.intercept + float(((x_mat[i] - rt.center) / rt.scale) @ rt.beta)
                oof_views["lr"][i] = float(expit(z))
                oof_views["gb"][i] = float(rt.model.predict(x_mat[i][None, :], num_threads=1)[0])

    ev_u = df.is_eval_only.to_numpy() & df.true_in_u.to_numpy() & has_both
    pi_old = df["pi_d"].to_numpy()
    print(
        f"\n[B6 CalibratedPiD on {len(columns)}f ({blend_mode}, cons={conservative_mode}, regime={use_regime_temps})]"
    )
    for lbl, mask in [("Non-eval (train-roster OOF)", tr_u), ("Eval-only (o-new + st-held)", ev_u)]:
        old_s = (
            f"AUC={_roc_auc(y_d[mask], pi_old[mask]):.4f} "
            f"LL={_log_loss(y_d[mask], pi_old[mask]):.4f} "
            f"ECE={_ece10(y_d[mask], pi_old[mask]):.4f}"
        )
        cal_s = (
            f"AUC={_roc_auc(y_d[mask], oof_pi[mask]):.4f} "
            f"LL={_log_loss(y_d[mask], oof_pi[mask]):.4f} "
            f"ECE={_ece10(y_d[mask], oof_pi[mask]):.4f}"
        )
        print(f"  {lbl:28s} | old: {old_s} -> {blend_mode}: {cal_s}")
    for f in DEV:
        sp = specs[f]
        if use_regime_temps:
            print(
                f"  Fold {f} Platt(lr={sp.platt_lr[0]:.2f}/{sp.platt_lr[1]:+.2f}, "
                f"gb={sp.platt_gb[0]:.2f}/{sp.platt_gb[1]:+.2f}"
                + (f", et={sp.platt_et[0]:.2f}/{sp.platt_et[1]:+.2f}" if sp.platt_et else "")
                + f") | temps: c1={sp.tau_c1:.3f}, r_db={sp.tau_r_db:.3f}, r_pc={sp.tau_r_pc:.3f}, "
                f"r_ot={sp.tau_r_other:.3f}, d_dual={sp.tau_d_dual:.3f}, d_non={sp.tau_d_nondual:.3f}"
            )
    return specs, oof_pi, oof_views


def fit_oof_direct_leader_anchor_specs(
    bundle: dict[str, Any],
    *,
    columns: tuple[str, ...] = NEON_B5_PID_COLUMNS,
    emrr_alpha: float = 0.25,
    l2_grid: tuple[float, ...] = (0.008, 0.025, 0.08),
    num_boost_round: int = 80,
    num_leaves: int = 7,
    max_depth: int = 3,
    min_data_in_leaf: int = 35,
    lambda_l2: float = 5.0,
    feature_fraction: float = 0.8,
    use_unified_fg2_mean: bool = False,
    post_platt_l2: float = 0.05,
    results_override: list[WideV6ArbitratorResult] | None = None,
) -> tuple[dict[int, DirectLeaderAnchorSpec], dict[str, Any]]:
    """Fit `[B7-5]`/`[B10-4]` OOF nested-Platt 3-view `P_dir(D1)` & `P_dir(R1)` anchor specs (1/ck dedup)."""
    df = bundle["df"]
    results = results_override if results_override is not None else bundle["results"]
    signals = bundle["signals"]
    d1_sigs = bundle["d1_signals"]

    valid = np.array(
        [
            bool(res.union.arm_r and res.union.arm_d and all(c.smiles in sig for c in res.union.arm_r))
            for res, sig in zip(results, signals, strict=True)
        ]
    )
    x_mat = np.vstack(
        [
            neon_vote_features(res, sig, d1s, columns=columns, use_unified_fg2_mean=use_unified_fg2_mean)
            if ok
            else np.zeros(len(columns), dtype=np.float64)
            for res, sig, d1s, ok in zip(results, signals, d1_sigs, valid, strict=True)
        ]
    )
    tr_base = (~df.is_eval_only.to_numpy()) & df.split.isin(TRAIN_SPLITS).to_numpy()
    tr_all = tr_base & valid
    ev_all = df.is_eval_only.to_numpy() & valid
    folds = df["panel_fold"].to_numpy()
    cks = df["true_ck"].to_numpy()
    assert not (tr_all & df.is_eval_only.to_numpy()).any(), "HYGIENE VIOLATION"

    r1_ck = np.array([res.union.connectivity_keys[0] if res.union.arm_r else "" for res in results])
    d1_ck = np.array(
        [res.union.connectivity_keys[len(res.union.arm_r)] if res.union.arm_d else "" for res in results]
    )
    y_d1 = (d1_ck == cks).astype(np.float64)
    y_r1 = (r1_ck == cks).astype(np.float64)

    def _fit_target(
        y_vec: np.ndarray,
        label: str,
    ) -> tuple[
        dict[int, CalibratedThreeViewSpec], np.ndarray, dict[str, np.ndarray], dict[int, tuple[float, float]]
    ]:
        out_specs: dict[int, CalibratedThreeViewSpec] = {}
        post_platt_oof: dict[int, tuple[float, float]] = {}
        oof_p = np.zeros(len(df), dtype=np.float64)
        views = {k: np.zeros(len(df), dtype=np.float64) for k in ("lr", "gb", "et")}
        for f in DEV:
            held = folds == f
            tr = tr_all & (~held)
            assert not (set(cks[tr]) & set(cks[held])), f"true_ck overlap on direct {label} outer fold {f}"
            tr_idx = np.where(tr)[0]
            w_tr = _ck_dedup_weights(cks[tr_idx])
            f_tr, ck_tr, x_tr, y_tr = folds[tr_idx], cks[tr_idx], x_mat[tr_idx], y_vec[tr_idx]
            p_in_lr = np.zeros(len(tr_idx), dtype=np.float64)
            p_in_gb = np.zeros(len(tr_idx), dtype=np.float64)
            p_in_et = np.zeros(len(tr_idx), dtype=np.float64)
            for fi in [k for k in DEV if k != f]:
                m_va = f_tr == fi
                m_tr = ~m_va
                assert not (set(ck_tr[m_tr]) & set(ck_tr[m_va])), (
                    f"true_ck overlap on direct {label} inner {f}/{fi}"
                )
                in_sp = fit_three_view_spec(
                    x_tr[m_tr],
                    y_tr[m_tr],
                    columns,
                    weights=_ck_dedup_weights(ck_tr[m_tr]),
                    l2_grid=l2_grid,
                    gb_rounds=num_boost_round,
                    et_rounds=num_boost_round + 20,
                    num_leaves=num_leaves,
                    max_depth=max_depth,
                    gb_min_data_in_leaf=min_data_in_leaf,
                    et_min_data_in_leaf=max(20, min_data_in_leaf - 5),
                    lambda_l2=lambda_l2,
                    gb_feature_fraction=min(feature_fraction, 0.75),
                    et_feature_fraction=0.70,
                    bagging_fraction=0.80,
                    combine_mode="min3",
                )
                in_clf = build_classifier(in_sp)
                for j in np.where(m_va)[0]:
                    p_in_lr[j], p_in_gb[j], p_in_et[j] = in_clf.predict_views(x_tr[j])
            pl_lr = fit_platt_params(p_in_lr, y_tr, w_tr)
            pl_gb = fit_platt_params(p_in_gb, y_tr, w_tr)
            pl_et = fit_platt_params(p_in_et, y_tr, w_tr)
            # Batch 10 (`[B10-4]`): strict inner-nested-OOF post-ensemble Shrunk-1D-Platt (`L2=0.05`, ZERO held-fold).
            p_in_cal = np.array(
                [
                    math.cbrt(
                        max(
                            0.0,
                            min(
                                1.0,
                                _apply_platt(float(a), pl_lr)
                                * _apply_platt(float(b), pl_gb)
                                * _apply_platt(float(c), pl_et),
                            ),
                        )
                    )
                    for a, b, c in zip(p_in_lr, p_in_gb, p_in_et, strict=True)
                ],
                dtype=np.float64,
            )
            post_platt_oof[f] = fit_platt_params(p_in_cal, y_tr, w_tr, l2=post_platt_l2)
            tv_sp = fit_three_view_spec(
                x_tr,
                y_tr,
                columns,
                weights=w_tr,
                l2_grid=l2_grid,
                gb_rounds=num_boost_round,
                et_rounds=num_boost_round + 20,
                num_leaves=num_leaves,
                max_depth=max_depth,
                gb_min_data_in_leaf=min_data_in_leaf,
                et_min_data_in_leaf=max(20, min_data_in_leaf - 5),
                lambda_l2=lambda_l2,
                gb_feature_fraction=min(feature_fraction, 0.75),
                et_feature_fraction=0.70,
                bagging_fraction=0.80,
                combine_mode="min3",
            )
            cal_sp = CalibratedThreeViewSpec(
                model=tv_sp,
                platt_lr=pl_lr,
                platt_gb=pl_gb,
                platt_et=pl_et,
                combine_mode="platt_geom3",
            )
            out_specs[f] = cal_sp
            cal_rt = CalibratedThreeView(cal_sp)
            for i in np.where(held & valid)[0]:
                oof_p[i] = cal_rt.predict_proba(x_mat[i])
                views["lr"][i], views["gb"][i], views["et"][i] = cal_rt.three_view.predict_views(x_mat[i])
        print(
            f"[B7-5 Direct {label} ({len(columns)}f, platt_geom3, 1/ck)] "
            f"NE(n={int(tr_all.sum())}): AUC={_roc_auc(y_vec[tr_all], oof_p[tr_all]):.4f} "
            f"LL={_log_loss(y_vec[tr_all], oof_p[tr_all]):.4f} ECE={_ece10(y_vec[tr_all], oof_p[tr_all]):.4f} | "
            f"EV(n={int(ev_all.sum())}): AUC={_roc_auc(y_vec[ev_all], oof_p[ev_all]):.4f} "
            f"LL={_log_loss(y_vec[ev_all], oof_p[ev_all]):.4f} ECE={_ece10(y_vec[ev_all], oof_p[ev_all]):.4f}"
        )
        return out_specs, oof_p, views, post_platt_oof

    d1_specs, oof_d1, d1_views, d1_post_platt_oof = _fit_target(y_d1, "P_dir(D1)")
    r1_specs, oof_r1, r1_views, r1_post_platt_oof = _fit_target(y_r1, "P_dir(R1)")
    anchor_specs = {
        f: DirectLeaderAnchorSpec(d1_model=d1_specs[f], r1_model=r1_specs[f], emrr_alpha=emrr_alpha) for f in DEV
    }
    oof_meta: dict[str, Any] = {
        "p_d1": oof_d1,
        "p_r1": oof_r1,
        "d1_lr": d1_views["lr"],
        "d1_gb": d1_views["gb"],
        "d1_et": d1_views["et"],
        "r1_lr": r1_views["lr"],
        "r1_gb": r1_views["gb"],
        "r1_et": r1_views["et"],
        "y_d1": y_d1,
        "y_r1": y_r1,
        "d1_post_platt_oof": d1_post_platt_oof,
        "r1_post_platt_oof": r1_post_platt_oof,
    }
    return anchor_specs, oof_meta


def fit_oof_vote_specs(
    bundle: dict[str, Any],
    *,
    columns: tuple[str, ...] = VOTE_COLUMNS,
    direct_only: bool = True,
    use_unified_fg2_mean: bool = True,
    fix_crossover_rte: bool = True,
    dedup_ck: bool = False,
    three_view: bool = False,
    l2: float = 0.025,
    l2_grid: tuple[float, ...] = (0.008, 0.025, 0.08),
    num_boost_round: int = 60,
    num_leaves: int = 7,
    min_data_in_leaf: int = 35,
    lambda_l2: float = 3.0,
    feature_fraction: float = 1.0,
    combine_mode: Literal["min_lr_tree_mean", "min3", "geom3", "mean3"] = "min_lr_tree_mean",
    results_override: list[WideV6ArbitratorResult] | None = None,
) -> dict[int, BinaryClassifierSpec]:
    """Fit OOF 2-/3-classifier `NeonVote` specs strictly on folds {0,1,2} non-eval-only."""
    df = bundle["df"]
    results = results_override if results_override is not None else bundle["results"]
    signals = bundle["signals"]
    d1_sigs = bundle["d1_signals"]

    from src.candidates.astra_vote import vote_features as legacy_vote_features

    valid = np.array(
        [
            bool(res.union.arm_r and res.union.arm_d and all(c.smiles in sig for c in res.union.arm_r))
            for res, sig in zip(results, signals, strict=True)
        ]
    )
    if fix_crossover_rte:
        x_mat = np.vstack(
            [
                neon_vote_features(res, sig, d1s, columns=columns, use_unified_fg2_mean=use_unified_fg2_mean)
                if ok
                else np.zeros(len(columns), dtype=np.float64)
                for res, sig, d1s, ok in zip(results, signals, d1_sigs, valid, strict=True)
            ]
        )
    else:
        if columns != VOTE_COLUMNS:
            raise ValueError("Legacy unfixed crossover RTE only supports 29-col VOTE_COLUMNS")
        x_mat = np.vstack(
            [
                legacy_vote_features(res, sig) if ok else np.zeros(len(VOTE_COLUMNS), dtype=np.float64)
                for res, sig, ok in zip(results, signals, valid, strict=True)
            ]
        )

    r1_ck = np.array([res.union.connectivity_keys[0] if res.union.arm_r else None for res in results])
    d1_ck = np.array(
        [res.union.connectivity_keys[len(res.union.arm_r)] if res.union.arm_d else None for res in results]
    )
    true_ck = df["true_ck"].to_numpy()
    decisive_all = valid & (~df.gate_is_cbw_echo.to_numpy()) & ((r1_ck == true_ck) | (d1_ck == true_ck))
    decisive = (~df.is_eval_only.to_numpy()) & df.split.isin(TRAIN_SPLITS).to_numpy() & decisive_all
    if direct_only:
        decisive &= ~df["d0_cross"].to_numpy()
    y = (d1_ck == true_ck).astype(np.float64)
    folds = df["panel_fold"].to_numpy()
    assert not (decisive & df.is_eval_only.to_numpy()).any(), "HYGIENE VIOLATION"

    specs: dict[int, BinaryClassifierSpec] = {}
    oof_p = np.zeros(len(df), dtype=np.float64)
    for f in DEV:
        held = folds == f
        tr = decisive & (~held)
        assert not (set(true_ck[tr]) & set(true_ck[held])), f"true_ck overlap on fold {f}"
        w_tr = _ck_dedup_weights(true_ck[tr]) if dedup_ck else None
        if three_view:
            sp: BinaryClassifierSpec = fit_three_view_spec(
                x_mat[tr],
                y[tr],
                columns,
                weights=w_tr,
                l2_grid=l2_grid,
                gb_rounds=num_boost_round,
                et_rounds=num_boost_round + 20,
                num_leaves=num_leaves,
                max_depth=3,
                gb_min_data_in_leaf=min_data_in_leaf,
                et_min_data_in_leaf=max(20, min_data_in_leaf - 5),
                lambda_l2=lambda_l2,
                gb_feature_fraction=min(feature_fraction, 0.75),
                et_feature_fraction=0.70,
                bagging_fraction=0.80,
                combine_mode=combine_mode,
            )
        else:
            sp = fit_pair_spec(
                x_mat[tr],
                y[tr],
                columns,
                weights=w_tr,
                l2=l2,
                num_boost_round=num_boost_round,
                num_leaves=num_leaves,
                min_data_in_leaf=min_data_in_leaf,
                lambda_l2=lambda_l2,
                feature_fraction=feature_fraction,
            )
        specs[f] = sp
        if len(columns) > 40 or three_view:
            clf = build_classifier(sp)
            for i in np.where(held & decisive_all)[0]:
                oof_p[i] = clf.predict_score(x_mat[i])
    if len(columns) > 40 or three_view:
        ev_dec = df.is_eval_only.to_numpy() & decisive_all
        tag = f"3v/{combine_mode}" if three_view else "2v/min"
        print(
            f"[NeonVote {len(columns)}f ({tag})] "
            f"NE(n={int(decisive.sum())}): AUC={_roc_auc(y[decisive], oof_p[decisive]):.4f} "
            f"LL={_log_loss(y[decisive], oof_p[decisive]):.4f} | "
            f"EV(n={int(ev_dec.sum())}): AUC={_roc_auc(y[ev_dec], oof_p[ev_dec]):.4f} "
            f"LL={_log_loss(y[ev_dec], oof_p[ev_dec]):.4f}"
        )
    return specs


def _collect_within_arm_d_pairs(
    bundle: dict[str, Any],
    *,
    max_challenger_rank: int = 5,
    use_unified_fg2_mean: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect all non-eval decisive `D1 vs D2..D5` training pairs strictly inside `TRAIN_SPLITS`."""
    df = bundle["df"]
    results = bundle["results"]
    arm_d_sigs = bundle["arm_d_signals"]
    folds_all = df["panel_fold"].to_numpy()

    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    f_rows: list[int] = []
    ck_rows: list[str] = []

    for i, (row, res, d_sigs) in enumerate(zip(df.itertuples(index=False), results, arm_d_sigs, strict=True)):
        if row.is_eval_only or row.split not in TRAIN_SPLITS or len(res.union.arm_d) < 2:
            continue
        n_r = len(res.union.arm_r)
        d1_ck = res.union.connectivity_keys[n_r]
        limit = min(max_challenger_rank, len(res.union.arm_d))
        for k in range(1, limit):
            if res.union.arm_d[k].is_cbw_echo is not False:
                continue
            dk_ck = res.union.connectivity_keys[n_r + k]
            if row.true_ck not in (d1_ck, dk_ck):
                continue
            x_rows.append(within_arm_d_pair_features(res, k, d_sigs, use_unified_fg2_mean=use_unified_fg2_mean))
            y_rows.append(1.0 if row.true_ck == dk_ck else 0.0)
            f_rows.append(int(folds_all[i]))
            ck_rows.append(str(row.true_ck))
    return (
        np.vstack(x_rows),
        np.asarray(y_rows, dtype=np.float64),
        np.asarray(f_rows),
        np.asarray(ck_rows),
    )


def fit_oof_false_lib_gate_specs(
    bundle: dict[str, Any],
    *,
    combine_mode: Literal["min", "mean"] = "min",
    l2: float = 0.10,
    num_boost_round: int = 50,
    num_leaves: int = 5,
    max_depth: int = 3,
    min_data_in_leaf: int = 30,
    lambda_l2: float = 8.0,
    feature_fraction: float = 0.8,
) -> tuple[dict[int, FalseLibraryGateSpec], np.ndarray, np.ndarray]:
    """Fit `[B4-1]` OOF one-sided calibrated false-library gate strictly on non-eval `has_lib` rows (1/ck dedup)."""
    df = bundle["df"]
    results = bundle["results"]
    signals = bundle["signals"]
    folds = df["panel_fold"].to_numpy()
    cks = df["true_ck"].to_numpy()
    y_tlib = df["y_true_lib"].to_numpy(dtype=np.float64)
    tr_base = (~df["is_eval_only"].to_numpy()) & df["split"].isin(TRAIN_SPLITS).to_numpy()

    x_fl = np.zeros((len(df), len(FALSE_LIB_GATE_COLUMNS)), dtype=np.float64)
    has_lib = np.zeros(len(df), dtype=bool)
    for i, (res, sig) in enumerate(zip(results, signals, strict=True)):
        row_v, ok = false_lib_gate_features(res, sig, min_library_score=0.05)
        x_fl[i] = row_v
        has_lib[i] = ok

    assert not (tr_base & df["is_eval_only"].to_numpy()).any(), "HYGIENE VIOLATION"
    specs: dict[int, FalseLibraryGateSpec] = {}
    oof_g = np.zeros(len(df), dtype=np.float64)
    for f in DEV:
        held = folds == f
        tr = tr_base & (~held) & has_lib
        assert not (set(cks[tr]) & set(cks[held])), f"true_ck overlap on false-lib fold {f}"
        pair = fit_pair_spec(
            x_fl[tr],
            y_tlib[tr],
            FALSE_LIB_GATE_COLUMNS,
            weights=_ck_dedup_weights(cks[tr]),
            l2=l2,
            num_boost_round=num_boost_round,
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_data_in_leaf=min_data_in_leaf,
            lambda_l2=lambda_l2,
            feature_fraction=feature_fraction,
        )
        specs[f] = FalseLibraryGateSpec(model=pair, min_library_score=0.05, combine_mode=combine_mode)
        clf = PairClassifier(pair)
        for i in np.where(held)[0]:
            if has_lib[i]:
                if combine_mode == "min":
                    oof_g[i] = clf.predict_score(x_fl[i])
                else:
                    pl, pg = clf.predict_proba(x_fl[i])
                    oof_g[i] = 0.5 * (pl + pg)

    g_old = df["g_v5"].to_numpy(dtype=np.float64)
    g_eff = np.minimum(g_old, oof_g)
    ne_m = tr_base & has_lib
    ev_m = df["is_eval_only"].to_numpy() & has_lib
    print(
        f"\n[B4-1 FalseLibraryGate ({combine_mode}, 1/ck dedup) | has_lib NE={int(ne_m.sum())} "
        f"(pos={int(y_tlib[ne_m].sum())}), EV={int(ev_m.sum())} (pos={int(y_tlib[ev_m].sum())})]"
    )
    for lbl, m in (("Non-eval has_lib OOF", ne_m), ("Eval-only has_lib", ev_m)):
        if m.any() and len(np.unique(y_tlib[m])) > 1:
            old_s = (
                f"AUC={_roc_auc(y_tlib[m], g_old[m]):.4f} "
                f"LL={_log_loss(y_tlib[m], g_old[m]):.4f} "
                f"ECE={_ece10(y_tlib[m], g_old[m]):.4f}"
            )
            cal_s = (
                f"AUC={_roc_auc(y_tlib[m], oof_g[m]):.4f} "
                f"LL={_log_loss(y_tlib[m], oof_g[m]):.4f} "
                f"ECE={_ece10(y_tlib[m], oof_g[m]):.4f}"
            )
            eff_s = (
                f"AUC={_roc_auc(y_tlib[m], g_eff[m]):.4f} "
                f"LL={_log_loss(y_tlib[m], g_eff[m]):.4f} "
                f"ECE={_ece10(y_tlib[m], g_eff[m]):.4f}"
            )
            print(f"  {lbl:22s} | old: {old_s} | cal: {cal_s} | g_eff: {eff_s}")
        elif m.any():
            print(
                f"  {lbl:22s} | mean old_g={g_old[m].mean():.4f} -> mean g_eff={g_eff[m].mean():.4f} (no pos labels)"
            )
    return specs, x_fl, has_lib


def fit_oof_within_arm_d_specs(
    bundle: dict[str, Any],
    *,
    max_challenger_rank: int = 5,
    threshold: float = 0.55,
    use_unified_fg2_mean: bool = False,
    dedup_ck: bool = False,
    three_view: bool = False,
    require_both_writers_consistent: bool = False,
    sync_tier_on_swap: bool = False,
    combine_mode: Literal["min_lr_tree_mean", "min3", "geom3", "mean3"] = "min_lr_tree_mean",
) -> dict[int, WithinArmDRerankSpec]:
    """Fit `[B2-4]`/`[B4-2]` OOF within-Arm-D `D1 vs D2..D5` reranking specs strictly on non-eval folds."""
    df = bundle["df"]
    true_cks = df["true_ck"].to_numpy()
    folds_all = df["panel_fold"].to_numpy()
    x_arr, y_arr, f_arr, ck_arr = _collect_within_arm_d_pairs(
        bundle, max_challenger_rank=max_challenger_rank, use_unified_fg2_mean=use_unified_fg2_mean
    )
    tag = "3v" if three_view else "2v"
    wtag = "1/ck" if dedup_ck else "unw"
    btag = " both&both" if require_both_writers_consistent else ""
    print(
        f"[Within-Arm-D Fit ({tag}, {wtag}{btag}, thr>{threshold:.2f})] {len(y_arr)} non-eval decisive "
        f"D1-vs-D2..{max_challenger_rank} pairs ({int(y_arr.sum())} challenger wins)"
    )

    specs: dict[int, WithinArmDRerankSpec] = {}
    for f in DEV:
        tr = f_arr != f
        held_cks = set(true_cks[folds_all == f])
        assert not (set(ck_arr[tr]) & held_cks), f"true_ck overlap on within-Arm-D fold {f}"
        w_tr = _ck_dedup_weights(ck_arr[tr]) if dedup_ck else None
        if three_view:
            model: PairClassifierSpec | ThreeViewClassifierSpec = fit_three_view_spec(
                x_arr[tr],
                y_arr[tr],
                WITHIN_ARM_D_COLUMNS,
                weights=w_tr,
                l2_grid=(0.02, 0.05, 0.15),
                gb_rounds=80,
                et_rounds=100,
                num_leaves=5,
                max_depth=3,
                gb_min_data_in_leaf=25,
                et_min_data_in_leaf=20,
                lambda_l2=5.0,
                gb_feature_fraction=0.75,
                et_feature_fraction=0.70,
                bagging_fraction=0.80,
                combine_mode=combine_mode,
            )
        else:
            model = fit_pair_spec(
                x_arr[tr],
                y_arr[tr],
                WITHIN_ARM_D_COLUMNS,
                weights=w_tr,
                l2=0.05,
                num_boost_round=80,
                num_leaves=5,
                max_depth=3,
                min_data_in_leaf=25,
                lambda_l2=5.0,
                feature_fraction=0.8,
            )
        specs[f] = WithinArmDRerankSpec(
            model=model,
            max_challenger_rank=max_challenger_rank,
            threshold=threshold,
            use_unified_fg2_mean=use_unified_fg2_mean,
            require_both_writers_consistent=require_both_writers_consistent,
            sync_tier_on_swap=sync_tier_on_swap,
        )
    return specs


def _collect_arm_r_sel_pairs(
    bundle: dict[str, Any],
    *,
    columns: tuple[str, ...] = ARM_R_SEL1_COLUMNS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect strictly doc-free non-eval same-catalog `R1 != SelR1` decisive training pairs (`[B3-3]`, `[B5]`)."""
    df = bundle["df"]
    results = bundle["results"]
    selectors = bundle["selectors"]
    signals = bundle["signals"]
    folds_all = df["panel_fold"].to_numpy()

    x_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    f_rows: list[int] = []
    ck_rows: list[str] = []

    for i, (row, res, sel, sig) in enumerate(
        zip(df.itertuples(index=False), results, selectors, signals, strict=True)
    ):
        if row.is_eval_only or row.split not in TRAIN_SPLITS or not res.union.arm_r or not sel:
            continue
        r1_cand = res.union.arm_r[0]
        sel1_ck = sel[0]
        if r1_cand.structure_key == sel1_ck or r1_cand.smiles not in sig or sel1_ck not in sig:
            continue
        sel1_cand = next((c for c in res.union.arm_r if c.structure_key == sel1_ck), None)
        if sel1_cand is None:
            continue
        ra, rb = sig[r1_cand.smiles], sig[sel1_cand.smiles]
        same_db = ra.is_database >= 0.5 and rb.is_database >= 0.5
        same_pc = ra.is_pubchem >= 0.5 and rb.is_pubchem >= 0.5
        if not (same_db or same_pc):
            continue
        if row.true_ck not in (r1_cand.structure_key, sel1_cand.structure_key):
            continue
        x_rows.append(arm_r_sel_features(res, sig, r1_cand, sel1_cand, columns=columns))
        y_rows.append(1.0 if row.true_ck == sel1_cand.structure_key else 0.0)
        f_rows.append(int(folds_all[i]))
        ck_rows.append(str(row.true_ck))
    return (
        np.vstack(x_rows),
        np.asarray(y_rows, dtype=np.float64),
        np.asarray(f_rows),
        np.asarray(ck_rows),
    )


def fit_oof_arm_r_sel_specs(
    bundle: dict[str, Any],
    *,
    columns: tuple[str, ...] = ARM_R_SEL1_COLUMNS,
    threshold: float = 0.50,
    max_sel1_rank: int = 10,
    max_r1_fg: float = 0.75,
    max_r1_library: float | None = None,
    min_delta_dec_net: float = -1.0,
    min_delta_fg: float = -0.08,
    min_delta_rte: float = -0.08,
    three_view: bool = False,
    combine_mode: Literal["min_lr_tree_mean", "min3", "geom3", "mean3"] = "min3",
) -> dict[int, ArmRSelJudgeSpec]:
    """Fit `[B3-3]`/`[B4-3]`/`[B5]` OOF strictly doc-free same-catalog `R1 vs SelR1` leg judge."""
    df = bundle["df"]
    true_cks = df["true_ck"].to_numpy()
    folds_all = df["panel_fold"].to_numpy()
    x_arr, y_arr, f_arr, ck_arr = _collect_arm_r_sel_pairs(bundle, columns=columns)
    tag = f"3v/{combine_mode}" if three_view else "2v"
    ltag = f" r1_lib<{max_r1_library:.2f}" if max_r1_library is not None else ""
    print(
        f"[Arm-R SelR1 Fit ({len(columns)}f, {tag}{ltag})] {len(y_arr)} non-eval doc-free same-cat R1-vs-SelR1 pairs "
        f"({int(y_arr.sum())} SelR1 wins)"
    )

    specs: dict[int, ArmRSelJudgeSpec] = {}
    for f in DEV:
        tr = f_arr != f
        held_cks = set(true_cks[folds_all == f])
        assert not (set(ck_arr[tr]) & held_cks), f"true_ck overlap on Arm-R SelR1 fold {f}"
        if three_view:
            model: PairClassifierSpec | ThreeViewClassifierSpec = fit_three_view_spec(
                x_arr[tr],
                y_arr[tr],
                columns,
                l2_grid=(0.03, 0.1, 0.3),
                gb_rounds=40,
                et_rounds=60,
                num_leaves=5,
                max_depth=3,
                gb_min_data_in_leaf=25,
                et_min_data_in_leaf=20,
                lambda_l2=5.0,
                gb_feature_fraction=0.75,
                et_feature_fraction=0.70,
                bagging_fraction=0.80,
                combine_mode=combine_mode,
            )
        else:
            model = fit_pair_spec(
                x_arr[tr],
                y_arr[tr],
                columns,
                l2=0.1,
                num_boost_round=40,
                num_leaves=5,
                max_depth=3,
                min_data_in_leaf=25,
                lambda_l2=5.0,
                feature_fraction=1.0,
            )
        specs[f] = ArmRSelJudgeSpec(
            model=model,
            threshold=threshold,
            max_sel1_rank=max_sel1_rank,
            max_r1_fg=max_r1_fg,
            max_r1_library=max_r1_library,
            min_delta_dec_net=min_delta_dec_net,
            min_delta_fg=min_delta_fg,
            min_delta_rte=min_delta_rte,
        )
    return specs


def fit_oof_legacy_duel_folds(bundle: dict[str, Any]) -> dict[int, tuple[float, ...]]:
    """Fit exact OOF `astra_duel` folds strictly on non-eval dev rows, asserting `SERVING_DUEL` parity."""
    df = bundle["df"]
    results = bundle["results"]
    true_cks = df["true_ck"].to_numpy()
    folds_list: list[int] = []
    targets_list: list[float] = []
    feats_list: list[tuple[float, ...]] = []
    cks_list: list[str] = []

    for row, res in zip(df.itertuples(index=False), results, strict=True):
        if (
            row.is_eval_only
            or res.tier == 0
            or not res.union.arm_r
            or not res.union.arm_d
            or res.ranked_is_arm_d[0]
            or row.arm_d0_key not in res.ranked_keys
            or not (row.d0_in_wr1 or row.d0_in_fp4)
            or row.gate_is_cbw_echo
            or row.d0_is_cbw_echo
            or not math.isfinite(row.gate_delta_fg)
            or row.max_lib_full_pool >= 0.70
            or row.g_v5 >= 0.50
        ):
            continue
        if row.true_ck in (res.union.connectivity_keys[0], row.arm_d0_key):
            folds_list.append(int(row.panel_fold))
            targets_list.append(float(row.true_ck == row.arm_d0_key))
            feats_list.append(duel_features(res))
            cks_list.append(str(row.true_ck))

    folds = np.asarray(folds_list)
    targets = np.asarray(targets_list, dtype=np.float64)
    features = np.asarray(feats_list, dtype=np.float64)
    cks = np.asarray(cks_list)
    serving_weights = fit_legacy_duel(features, targets)
    np.testing.assert_allclose(serving_weights, SERVING_DUEL, rtol=1e-5, atol=1e-7)

    out: dict[int, tuple[float, ...]] = {}
    for f in DEV:
        tr = folds != f
        held_cks = set(true_cks[df["panel_fold"].to_numpy() == f])
        assert not (set(cks[tr]) & held_cks), f"true_ck overlap in legacy duel fold {f}"
        out[f] = fit_legacy_duel(features[tr], targets[tr])
    print(f"[Parity Check] OOF astra_duel ({len(targets)} duels, {int(targets.sum())} wins) matches SERVING_DUEL")
    return out


SEEDS_B8: tuple[int, ...] = (11, 29, 47, 71, 97)


def _fit_plackett_luce_linear(
    x_list: list[np.ndarray],
    pos_list: list[int],
    w_q: np.ndarray,
    *,
    l2: float = 0.15,
    clip_z: float = 8.0,
) -> LinearModelSpec:
    """Fit convex standardized L2 Plackett-Luce conditional logit linear ranker on DEV non-eval queries."""
    x_all = np.vstack(x_list)
    mu = np.nanmean(x_all, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    x_imp = np.where(np.isfinite(x_all), x_all, mu)
    sd = np.std(x_imp, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)

    q_mats = [np.clip((np.where(np.isfinite(xq), xq, mu) - mu) / sd, -clip_z, clip_z) for xq in x_list]
    wq_norm = np.asarray(w_q, dtype=np.float64)
    wq_norm = wq_norm / max(float(wq_norm.sum()), 1e-12)
    d = x_all.shape[1]

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        loss = 0.5 * l2 * float(np.dot(w, w))
        grad = l2 * w
        for xq, pos, wqi in zip(q_mats, pos_list, wq_norm, strict=True):
            sc = xq @ w
            sc = sc - float(np.max(sc))
            e = np.exp(sc)
            se = float(np.sum(e))
            p = e / se
            loss -= wqi * (float(sc[pos]) - math.log(se))
            grad += wqi * (p @ xq - xq[pos])
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(d, dtype=np.float64), jac=True, method="L-BFGS-B")
    if not res.success:
        raise ValueError(f"Plackett-Luce L-BFGS-B failed: {res.message}")
    return LinearModelSpec(
        center=tuple(float(v) for v in mu),
        scale=tuple(float(v) for v in sd),
        intercept=0.0,
        coefficients=tuple(float(v) for v in res.x),
    )


def _fit_lambdarank_bag(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    grp_sizes: list[int],
    w_rows: np.ndarray,
    *,
    extra_trees: bool,
    seeds: tuple[int, ...] = SEEDS_B8,
) -> tuple[str, ...]:
    """Fit deterministic 5-seed LambdaRank LGBM or ET (`num_threads=1`, `force_col_wise=True`, `deterministic=True`)."""
    boosters: list[str] = []
    x32 = x_tr.astype(np.float32)
    for seed in seeds:
        params: dict[str, Any] = {
            "objective": "lambdarank",
            "lambdarank_truncation_level": 10,
            "learning_rate": 0.05,
            "num_leaves": 6,
            "max_depth": 3,
            "min_data_in_leaf": 20 if extra_trees else 25,
            "lambda_l2": 8.0 if extra_trees else 10.0,
            "feature_fraction": 0.65 if extra_trees else 0.70,
            "bagging_fraction": 0.80,
            "bagging_freq": 1,
            "seed": seed,
            "feature_fraction_seed": seed + 3,
            "bagging_seed": seed + 7,
            "num_threads": 1,
            "force_col_wise": True,
            "deterministic": True,
            "verbosity": -1,
        }
        if extra_trees:
            params["extra_trees"] = True
            params["extra_seed"] = seed + 2000
        ds = lgb.Dataset(x32, label=y_tr, group=grp_sizes, weight=w_rows, free_raw_data=False)
        bst = lgb.train(params, ds, num_boost_round=100 if extra_trees else 80)
        boosters.append(bst.model_to_string())
    return tuple(boosters)


def extract_bundle_arm_d_emrr_cache(bundle: dict[str, Any]) -> list[dict[str, np.ndarray]]:
    """Pre-extract live-parity `extract_arm_d_emrr_features` across all dev queries (reused across B8 fits)."""
    return [
        extract_arm_d_emrr_features(res, d_sigs)
        for res, d_sigs in zip(bundle["results"], bundle["arm_d_signals"], strict=True)
    ]


def fit_oof_arm_d_emrr_scorer_specs(
    bundle: dict[str, Any],
    *,
    lr_columns: tuple[str, ...] = ARM_D_LR_43_COLUMNS,
    tree_columns: tuple[str, ...] = ARM_D_TREE_92_COLUMNS,
    fit_trees: bool = True,
    lr_l2: float = 0.15,
    lr_clip_z: float = 8.0,
    lr_weight: float = 0.60,
    gb_weight: float = 0.25,
    et_weight: float = 0.15,
    blend_weight: float = 0.50,
    pi_eff_sat: float | None = None,
    mode2_margin: float | None = None,
    mode2_pi_min: float = 0.0,
    feat_cache: list[dict[str, np.ndarray]] | None = None,
    fit_serving: bool = False,
) -> tuple[dict[int, ArmDEmrrScorerSpec], ArmDEmrrScorerSpec | None]:
    """Fit `[B8-1..B8-5]` strictly connectivity-grouped 3-fold OOF (+ optional serving) `ArmDEmrrScorerSpec`."""
    df = bundle["df"]
    results = bundle["results"]
    folds = df["panel_fold"].to_numpy()
    is_ev = df["is_eval_only"].to_numpy()
    splits = df["split"].to_numpy()
    true_cks = df["true_ck"].to_numpy()
    eval_cks = set(true_cks[is_ev])

    fdicts = feat_cache if feat_cache is not None else extract_bundle_arm_d_emrr_cache(bundle)

    # Collect reachable non-eval DEV Arm-D queries (`sum(is_true) == 1`, `n_d >= 2`)
    reach_qs: list[tuple[int, int, int, str]] = []
    for qi, res in enumerate(results):
        if bool(is_ev[qi]) or str(splits[qi]) not in TRAIN_SPLITS:
            continue
        n_r = len(res.union.arm_r)
        d_keys = res.union.connectivity_keys[n_r:]
        if len(d_keys) < 2:
            continue
        tck = str(true_cks[qi])
        if tck in d_keys:
            reach_qs.append((qi, d_keys.index(tck), int(folds[qi]), tck))

    eff_lr_w = float(lr_weight) if fit_trees else 1.0
    eff_gb_w = float(gb_weight) if fit_trees else 0.0
    eff_et_w = float(et_weight) if fit_trees else 0.0
    eff_tree_cols = tree_columns if fit_trees else ()

    def _fit_on_queries(qs: list[tuple[int, int, int, str]]) -> ArmDEmrrScorerSpec:
        q_cks = np.array([q[3] for q in qs])
        if set(q_cks) & eval_cks:
            raise ValueError("HYGIENE VIOLATION: eval-only connectivity key in ArmDEmrrScorer training")
        w_q = _ck_dedup_weights(q_cks)
        x_lr_list = [np.column_stack([fdicts[q[0]][c] for c in lr_columns]) for q in qs]
        pos_list = [q[1] for q in qs]
        lr_spec = _fit_plackett_luce_linear(x_lr_list, pos_list, w_q, l2=lr_l2, clip_z=lr_clip_z)

        gb_boosters: tuple[str, ...] = ()
        et_boosters: tuple[str, ...] = ()
        if fit_trees:
            x_tr_list = [np.column_stack([fdicts[q[0]][c] for c in eff_tree_cols]) for q in qs]
            grp_sizes = [len(xm) for xm in x_tr_list]
            x_tr_mat = np.vstack(x_tr_list)
            y_list = []
            w_list = []
            for k, q in enumerate(qs):
                n_k = grp_sizes[k]
                yk = np.zeros(n_k, dtype=np.float64)
                yk[q[1]] = 1.0
                y_list.append(yk)
                w_list.append(np.full(n_k, float(w_q[k]), dtype=np.float64))
            y_tr = np.concatenate(y_list)
            w_rows = np.concatenate(w_list)
            gb_boosters = _fit_lambdarank_bag(x_tr_mat, y_tr, grp_sizes, w_rows, extra_trees=False)
            et_boosters = _fit_lambdarank_bag(x_tr_mat, y_tr, grp_sizes, w_rows, extra_trees=True)

        return ArmDEmrrScorerSpec(
            lr_columns=lr_columns,
            lr_model=lr_spec,
            lr_clip_z=lr_clip_z,
            tree_columns=eff_tree_cols,
            gb_boosters=gb_boosters,
            et_boosters=et_boosters,
            lr_weight=eff_lr_w,
            gb_weight=eff_gb_w,
            et_weight=eff_et_w,
            blend_weight=blend_weight,
            pi_eff_sat=pi_eff_sat,
            mode2_margin=mode2_margin,
            mode2_pi_min=mode2_pi_min,
        )

    oof_specs: dict[int, ArmDEmrrScorerSpec] = {}
    for fold in DEV:
        tr_qs = [q for q in reach_qs if q[2] != fold]
        held_cks = set(true_cks[folds == fold])
        if {q[3] for q in tr_qs} & held_cks:
            raise ValueError(f"HYGIENE VIOLATION: true_ck overlap in ArmDEmrrScorer fold {fold}")
        oof_specs[fold] = _fit_on_queries(tr_qs)

    serving_spec = _fit_on_queries(reach_qs) if fit_serving else None
    return oof_specs, serving_spec


def fit_oof_ord_lr55_mr_specs(
    bundle: dict[str, Any],
    *,
    base_specs: Mapping[int, ArmDEmrrScorerSpec],
    serving_base_spec: ArmDEmrrScorerSpec | None = None,
    ord_columns: tuple[str, ...] = ARM_D_LR_55_MR_COLUMNS,
    lr_l2: float = 0.30,
    lr_clip_z: float = 8.0,
    ord_mode2_dz_threshold: float | None = 0.80,
    ord_mode2_dcomb_threshold: float | None = 0.75,
    feat_cache: list[dict[str, np.ndarray]] | None = None,
    fit_serving: bool = False,
) -> tuple[dict[int, ArmDEmrrScorerSpec], ArmDEmrrScorerSpec | None]:
    """Fit Batch-11 `[B11-3..5]` decoupled `ORD-ONLY` `LR55_MR` ordering head on top of frozen B8 `lr_model`."""
    df = bundle["df"]
    results = bundle["results"]
    folds = df["panel_fold"].to_numpy()
    is_ev = df["is_eval_only"].to_numpy()
    splits = df["split"].to_numpy()
    true_cks = df["true_ck"].to_numpy()
    eval_cks = set(true_cks[is_ev])

    fdicts = feat_cache if feat_cache is not None else extract_bundle_arm_d_emrr_cache(bundle)

    reach_qs: list[tuple[int, int, int, str]] = []
    for qi, res in enumerate(results):
        if bool(is_ev[qi]) or str(splits[qi]) not in TRAIN_SPLITS:
            continue
        n_r = len(res.union.arm_r)
        d_keys = res.union.connectivity_keys[n_r:]
        if len(d_keys) < 2:
            continue
        tck = str(true_cks[qi])
        if tck in d_keys:
            reach_qs.append((qi, d_keys.index(tck), int(folds[qi]), tck))

    def _fit_ord_model(qs: list[tuple[int, int, int, str]]) -> LinearModelSpec:
        q_cks = np.array([q[3] for q in qs])
        if set(q_cks) & eval_cks:
            raise ValueError("HYGIENE VIOLATION: eval-only connectivity key in ORD LR55_MR training")
        w_q = _ck_dedup_weights(q_cks)
        x_ord_list = [np.column_stack([fdicts[q[0]][c] for c in ord_columns]) for q in qs]
        pos_list = [q[1] for q in qs]
        return _fit_plackett_luce_linear(x_ord_list, pos_list, w_q, l2=lr_l2, clip_z=lr_clip_z)

    oof_specs: dict[int, ArmDEmrrScorerSpec] = {}
    for fold in DEV:
        tr_qs = [q for q in reach_qs if q[2] != fold]
        held_cks = set(true_cks[folds == fold])
        if {q[3] for q in tr_qs} & held_cks:
            raise ValueError(f"HYGIENE VIOLATION: true_ck overlap in ORD LR55_MR fold {fold}")
        ord_lr = _fit_ord_model(tr_qs)
        oof_specs[fold] = base_specs[fold].model_copy(
            update={
                "ord_lr_columns": ord_columns,
                "ord_linear_model": ord_lr,
                "ord_mode2_dz_threshold": ord_mode2_dz_threshold,
                "ord_mode2_dcomb_threshold": ord_mode2_dcomb_threshold,
            }
        )

    serving_spec: ArmDEmrrScorerSpec | None = None
    if fit_serving:
        if serving_base_spec is None:
            raise ValueError("fit_serving=True requires serving_base_spec")
        ord_lr_srv = _fit_ord_model(reach_qs)
        serving_spec = serving_base_spec.model_copy(
            update={
                "ord_lr_columns": ord_columns,
                "ord_linear_model": ord_lr_srv,
                "ord_mode2_dz_threshold": ord_mode2_dz_threshold,
                "ord_mode2_dcomb_threshold": ord_mode2_dcomb_threshold,
            }
        )
    return oof_specs, serving_spec


def _collect_oof_pre_emrr_states(
    bundle: dict[str, Any],
    base_specs_by_fold: Mapping[int, NeonFusionSpec],
) -> list[tuple[WideV6ArbitratorResult, float | None]]:
    """Run exact serving `NeonFusionRuntime.apply_pre_emrr` OOF across all dev rows (zero duplication)."""
    df = bundle["df"]
    folds = df["panel_fold"].to_numpy()
    runtimes = {f: NeonFusionRuntime(base_specs_by_fold[f]) for f in DEV}
    out: list[tuple[WideV6ArbitratorResult, float | None]] = []
    for i, (res, sel, sig, d_sigs) in enumerate(
        zip(bundle["results"], bundle["selectors"], bundle["signals"], bundle["arm_d_signals"], strict=True)
    ):
        out.append(runtimes[int(folds[i])].apply_pre_emrr(res, sig, sel, arm_d_signals=d_sigs))
    return out


def fit_oof_arm_r_consensus_specs(
    bundle: dict[str, Any],
    *,
    pre_emrr_states: Sequence[tuple[WideV6ArbitratorResult, float | None]] | None = None,
    arm_d_emrr_scorer_specs: Mapping[int, ArmDEmrrScorerSpec] | None = None,
    lam: float = 1.25,
    l2: float = 0.05,
    tau_base: float = 0.55,
    max_r1_library: float = 0.30,
    max_g_eff: float = 0.20,
    top_d_k: int = 15,
    tau_r_w: float = 0.55,
    tau_d_w: float = 0.80,
    clip_logit: float = 5.0,
    fit_serving: bool = False,
) -> tuple[dict[int, ArmRConsensusSpec], ArmRConsensusSpec | None]:
    """Fit 3-fold OOF (and optional full-dev serving) catalog-blind non-lib Arm-R `C1-5f` consensus (`[B9-1..2]`).

    Uses strictly non-eval DEV `{0, 1, 2}` reachable Arm-R queries (`r1_lib < max_r1_library`), `1/ck` query
    dedup weights, OOF Batch-8 `s_d_neon` weights when supplied, and asserts zero `true_ck` overlap per fold.
    """
    df = bundle["df"]
    results = [st[0] for st in pre_emrr_states] if pre_emrr_states is not None else bundle["results"]
    signals = bundle["signals"]
    arm_d_sigs = bundle["arm_d_signals"]
    folds = df["panel_fold"].to_numpy()
    is_eval = df["is_eval_only"].to_numpy()
    splits = df["split"].to_numpy()
    true_cks = df["true_ck"].to_numpy()
    eval_cks = set(df.loc[df["is_eval_only"], "true_ck"])

    d_scorers = (
        {f: ArmDEmrrScorer(arm_d_emrr_scorer_specs[f]) for f in DEV}
        if arm_d_emrr_scorer_specs is not None
        else None
    )

    reach_qs: list[tuple[int, str, np.ndarray, np.ndarray, int]] = []
    for i, (res, sig, d_sigs) in enumerate(zip(results, signals, arm_d_sigs, strict=True)):
        if bool(is_eval[i]) or str(splits[i]) not in TRAIN_SPLITS:
            continue
        union = res.union
        if len(union.arm_r) < 2 or not union.arm_d:
            continue
        r0_sig = sig.get(union.arm_r[0].smiles)
        r0_lib = float(r0_sig.library_score) if r0_sig is not None else float(union.arm_r[0].library_score)
        r0_lib_eff = r0_lib if math.isfinite(r0_lib) else 0.0
        if r0_lib_eff >= max_r1_library:
            continue
        n_r = len(union.arm_r)
        r_keys = union.connectivity_keys[:n_r]
        tck = str(true_cks[i])
        if tck not in r_keys:
            continue
        tpos = r_keys.index(tck)
        _, s_r, s_d = _extract_arm_scores(res, sig, d_sigs)
        if s_r is None or s_d is None:
            continue

        cur_arm_d = union.arm_d
        cur_s_d = s_d
        if d_scorers is not None and len(union.arm_d) >= 2:
            sc_fold = d_scorers[int(folds[i])]
            new_z = sc_fold.score(res, d_sigs, s_d_override=s_d)
            comb_sc, perm = sc_fold.blend_and_order(s_d, new_z, pi_eff=0.5)
            cur_arm_d = tuple(union.arm_d[j] for j in perm)
            cur_s_d = comb_sc[perm]

        r_smis = [
            _resolve_candidate_smiles(c, is_arm_r=True, signals=sig, arm_d_signals=d_sigs) for c in union.arm_r
        ]
        d_smis = [
            _resolve_candidate_smiles(c, is_arm_r=False, signals=sig, arm_d_signals=d_sigs) for c in cur_arm_d
        ]
        d_echo = np.asarray([bool(c.is_cbw_echo) for c in cur_arm_d], dtype=bool)
        x_raw = extract_arm_r_consensus_features(
            r_smis,
            s_r,
            d_smis,
            cur_s_d,
            d_echo,
            top_d_k=top_d_k,
            tau_r_w=tau_r_w,
            tau_d_w=tau_d_w,
        )
        x_ctr = x_raw - x_raw.mean(axis=0, keepdims=True)
        reach_qs.append((int(folds[i]), tck, x_ctr, s_r, tpos))

    def _fit_on_qs(qs: list[tuple[int, str, np.ndarray, np.ndarray, int]]) -> ArmRConsensusSpec:
        x_all = np.vstack([q[2] for q in qs])
        scale = np.maximum(x_all.std(axis=0), 0.01)
        w_q = _ck_dedup_weights(np.asarray([q[1] for q in qs]))
        w_q = w_q / max(float(w_q.mean()), 1e-12)
        blocks = [(q[2] / scale, q[3] / tau_base, q[4], float(w)) for q, w in zip(qs, w_q, strict=True)]
        w_tot = sum(b[3] for b in blocks)
        d_dim = len(ARM_R_CONSENSUS_5_COLUMNS)

        def _obj(beta: np.ndarray) -> tuple[float, np.ndarray]:
            loss = 0.0
            grad = np.zeros(d_dim, dtype=np.float64)
            for xb, base, tpos_q, w in blocks:
                logits = base + xb @ beta
                m = float(logits.max())
                ex = np.exp(logits - m)
                s_ex = float(ex.sum())
                p = ex / s_ex
                loss += w * (m + math.log(s_ex) - float(logits[tpos_q]))
                p[tpos_q] -= 1.0
                grad += w * (xb.T @ p)
            return loss / w_tot + 0.5 * l2 * float(beta @ beta), grad / w_tot + l2 * beta

        opt = minimize(_obj, np.zeros(d_dim, dtype=np.float64), method="L-BFGS-B", jac=True)
        beta = opt.x.astype(np.float64)
        return ArmRConsensusSpec(
            columns=ARM_R_CONSENSUS_5_COLUMNS,
            model=LinearModelSpec(
                center=tuple(0.0 for _ in range(d_dim)),
                scale=tuple(float(v) for v in scale),
                intercept=0.0,
                coefficients=tuple(float(v) for v in beta),
            ),
            lam=lam,
            tau_base=tau_base,
            max_r1_library=max_r1_library,
            max_g_eff=max_g_eff,
            top_d_k=top_d_k,
            tau_r_w=tau_r_w,
            tau_d_w=tau_d_w,
            clip_logit=clip_logit,
        )

    oof_specs: dict[int, ArmRConsensusSpec] = {}
    for fold in DEV:
        tr_qs = [q for q in reach_qs if q[0] != fold]
        held_cks = set(true_cks[folds == fold])
        if {q[1] for q in tr_qs} & held_cks:
            raise ValueError(f"HYGIENE VIOLATION: true_ck overlap in ArmRConsensus fold {fold}")
        oof_specs[fold] = _fit_on_qs(tr_qs)

    serving_spec: ArmRConsensusSpec | None = None
    if fit_serving:
        if {q[1] for q in reach_qs} & eval_cks:
            raise ValueError("HYGIENE VIOLATION: eval-only ck in serving ArmRConsensus")
        serving_spec = _fit_on_qs(reach_qs)
    return oof_specs, serving_spec


def _collect_tail_calib_rows(
    bundle: dict[str, Any],
    pre_emrr_states: Sequence[tuple[WideV6ArbitratorResult, float | None]],
    base_specs_by_fold: Mapping[int, NeonFusionSpec],
) -> list[tuple[int, str, str, bool, np.ndarray, np.ndarray, np.ndarray, int]]:
    """Extract exact pre-Step-H `(pr_mono, pd_ne)` rows for non-eval reachable queries via `_prepare_emrr_state`."""
    df = bundle["df"]
    signals = bundle["signals"]
    arm_d_sigs = bundle["arm_d_signals"]
    folds = df["panel_fold"].to_numpy()
    is_eval = df["is_eval_only"].to_numpy()
    splits = df["split"].to_numpy()
    true_cks = df["true_ck"].to_numpy()
    runtimes = {f: NeonFusionRuntime(base_specs_by_fold[f]) for f in DEV}

    rows: list[tuple[int, str, str, bool, np.ndarray, np.ndarray, np.ndarray, int]] = []
    for i, ((after, g_cal), sig, d_sigs) in enumerate(zip(pre_emrr_states, signals, arm_d_sigs, strict=True)):
        if bool(is_eval[i]) or str(splits[i]) not in TRAIN_SPLITS:
            continue
        union = after.union
        if not union.arm_r or not union.arm_d or not after.ranked_keys:
            continue
        f = int(folds[i])
        rt = runtimes[f]
        spec = rt.spec
        if spec.emrr is None or not spec.emrr.enabled or rt.pi_d_cal is None:
            continue
        anc = spec.direct_leader_anchor
        st = _prepare_emrr_state(
            after,
            sig,
            d_sigs,
            rt.pi_d_cal,
            spec.emrr,
            use_unified_fg2_mean=spec.vote_config.use_unified_fg2_mean,
            g_cal=g_cal,
            direct_d1_cal=rt.direct_d1_cal,
            direct_r1_cal=rt.direct_r1_cal,
            direct_emrr_alpha=anc.emrr_alpha if anc is not None else 0.0,
            direct_anchor_max_g_eff=anc.anchor_max_g_eff if anc is not None else None,
            direct_anchor_exclude_lib_mass=anc.anchor_exclude_lib_mass if anc is not None else False,
            direct_anchor_scale_d_on_drop=anc.anchor_scale_d_on_drop if anc is not None else False,
            arm_d_emrr_scorer=rt.arm_d_emrr_scorer,
            arm_r_consensus=spec.arm_r_consensus,
        )
        res_post_jb: WideV6ArbitratorResult = st["result"]
        r1_key = res_post_jb.ranked_keys[0]
        tck = str(true_cks[i])
        if tck == r1_key or ((tck not in st["r_set"]) and (tck not in st["d_set"])):
            continue
        pr_mono: np.ndarray | None = st["pr_mono"]
        pd_ne: np.ndarray | None = st["pd_ne"]
        if pr_mono is None or pd_ne is None:
            continue

        cand_lp: list[float] = []
        cand_arm: list[float] = []
        cand_lrk: list[float] = []
        tpos = -1
        for rk_i, k in enumerate(st["ordered_r_bk"]):
            if k == r1_key:
                continue
            if k == tck:
                tpos = len(cand_lp)
            cand_lp.append(math.log(max(float(pr_mono[rk_i]), 1e-9)))
            cand_arm.append(0.0)
            cand_lrk.append(math.log(rk_i + 1))
        for rk_i, k in enumerate(st["non_echo_d"]):
            if k == r1_key:
                continue
            if k == tck:
                tpos = len(cand_lp)
            cand_lp.append(math.log(max(float(pd_ne[rk_i]), 1e-9)))
            cand_arm.append(1.0)
            cand_lrk.append(math.log(rk_i + 1))
        if tpos >= 0:
            rows.append(
                (
                    f,
                    tck,
                    _arm_r_regime(res_post_jb, sig),
                    bool(r1_key in st["d_set"]),
                    np.asarray(cand_lp, dtype=np.float64),
                    np.asarray(cand_arm, dtype=np.float64),
                    np.asarray(cand_lrk, dtype=np.float64),
                    tpos,
                )
            )
    return rows


def fit_oof_tail_calib_specs(
    bundle: dict[str, Any],
    *,
    tail_rows: Sequence[tuple[int, str, str, bool, np.ndarray, np.ndarray, np.ndarray, int]],
    mode: str = "regime_a_r1d",
    damp: float = 0.75,
    max_g_eff: float = 0.10,
    min_pi_d: float = 0.15,
    l2: float = 5.0,
    fit_serving: bool = False,
) -> tuple[dict[int, TailCalibSpec], TailCalibSpec | None]:
    """Fit 3-fold OOF (and optional full-dev serving) smooth rank-reliability & R1=D tail calibration (`[B9-3]`)."""
    df = bundle["df"]
    folds = df["panel_fold"].to_numpy()
    true_cks = df["true_ck"].to_numpy()
    eval_cks = set(df.loc[df["is_eval_only"], "true_ck"])

    if mode == "regime_a_r1d":
        pnames = ("a_d_db", "a_d_pc", "a_d_other", "a_d_r1d", "b_r", "b_d")
    elif mode == "r1d_a_and_slope":
        pnames = ("a_d_r1d", "b_r", "b_d")
    elif mode == "slope_only":
        pnames = ("b_r", "b_d")
    else:
        raise ValueError(f"Unsupported TailCalib mode: {mode}")

    d_p = len(pnames)
    p_idx = {k: j for j, k in enumerate(pnames)}

    def _fit_on_rows(
        rows_sub: Sequence[tuple[int, str, str, bool, np.ndarray, np.ndarray, np.ndarray, int]],
    ) -> TailCalibSpec:
        w_q = _ck_dedup_weights(np.asarray([r[1] for r in rows_sub]))
        w_q = w_q / max(float(w_q.mean()), 1e-12)
        blocks = []
        for (_, _, reg, r1d, lp, arm, lrk, tpos), w in zip(rows_sub, w_q, strict=True):
            x_mat = np.zeros((len(lp), d_p), dtype=np.float64)
            is_d = arm > 0.5
            is_r = ~is_d
            if f"a_d_{reg}" in p_idx:
                x_mat[is_d, p_idx[f"a_d_{reg}"]] = 1.0
            if "a_d_r1d" in p_idx and r1d:
                x_mat[is_d, p_idx["a_d_r1d"]] = 1.0
            if "b_r" in p_idx:
                x_mat[is_r, p_idx["b_r"]] = lrk[is_r]
            if "b_d" in p_idx:
                x_mat[is_d, p_idx["b_d"]] = lrk[is_d]
            blocks.append((lp, x_mat, tpos, float(w)))
        w_tot = sum(b[3] for b in blocks)
        reg_pen = l2 / max(w_tot, 1.0)

        def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            loss = 0.0
            grad = np.zeros(d_p, dtype=np.float64)
            for lp, xm, tpos_q, w in blocks:
                logits = lp + xm @ theta
                m = float(logits.max())
                ex = np.exp(logits - m)
                s_ex = float(ex.sum())
                p = ex / s_ex
                loss += w * (m + math.log(s_ex) - float(logits[tpos_q]))
                p[tpos_q] -= 1.0
                grad += w * (xm.T @ p)
            return loss / w_tot + 0.5 * reg_pen * float(theta @ theta), grad / w_tot + reg_pen * theta

        opt = minimize(_obj, np.zeros(d_p, dtype=np.float64), method="L-BFGS-B", jac=True)
        pm = {k: float(opt.x[j]) for j, k in enumerate(pnames)}
        return TailCalibSpec(
            mode=mode,  # type: ignore[arg-type]
            a_d_db=pm.get("a_d_db", 0.0),
            a_d_pc=pm.get("a_d_pc", 0.0),
            a_d_other=pm.get("a_d_other", 0.0),
            a_d_r1d=pm.get("a_d_r1d", 0.0),
            b_r=pm.get("b_r", 0.0),
            b_d=pm.get("b_d", 0.0),
            damp=damp,
            max_g_eff=max_g_eff,
            min_pi_d=min_pi_d,
        )

    oof_specs: dict[int, TailCalibSpec] = {}
    for fold in DEV:
        tr_rows = [r for r in tail_rows if r[0] != fold]
        held_cks = set(true_cks[folds == fold])
        if {r[1] for r in tr_rows} & held_cks:
            raise ValueError(f"HYGIENE VIOLATION: true_ck overlap in TailCalib fold {fold}")
        oof_specs[fold] = _fit_on_rows(tr_rows)

    serving_spec: TailCalibSpec | None = None
    if fit_serving:
        if {r[1] for r in tail_rows} & eval_cks:
            raise ValueError("HYGIENE VIOLATION: eval-only ck in serving TailCalib")
        serving_spec = _fit_on_rows(tail_rows)
    return oof_specs, serving_spec


def fit_oof_arm_r_fg_idf_residual_specs(
    bundle: dict[str, Any],
    *,
    base_specs: Mapping[int, ArmRConsensusSpec],
    serving_base_spec: ArmRConsensusSpec | None = None,
    pre_emrr_states: Sequence[tuple[WideV6ArbitratorResult, float | None]],
    base_neon_specs_by_fold: Mapping[int, NeonFusionSpec],
    fg_idf_min_pi_d: float = 0.03,
    l2: float = 0.30,
    fit_serving: bool = False,
) -> tuple[dict[int, ArmRConsensusSpec], ArmRConsensusSpec | None]:
    """Fit frozen-`C1-5f` 1-parameter `R2..R40` (`tpos >= 1`) `r_fg_idf_cosine` residual (`[B12-2]`).

    Holds `C1-5f` weights strictly frozen so `f_mass_d`/`same_f_d1` are never diluted, excludes locked `R1`
    from the Plackett-Luce softmax denominator, uses `1/ck`-dedup weights, and asserts zero `true_ck` fold overlap.
    """
    df = bundle["df"]
    signals = bundle["signals"]
    arm_d_sigs = bundle["arm_d_signals"]
    folds = df["panel_fold"].to_numpy()
    is_eval = df["is_eval_only"].to_numpy()
    splits = df["split"].to_numpy()
    true_cks = df["true_ck"].to_numpy()
    eval_cks = set(df.loc[df["is_eval_only"], "true_ck"])
    runtimes = {f: NeonFusionRuntime(base_neon_specs_by_fold[f]) for f in DEV}

    reach_qs: list[tuple[int, str, np.ndarray, np.ndarray, int]] = []
    for i, ((after, g_cal), sig, d_sigs) in enumerate(zip(pre_emrr_states, signals, arm_d_sigs, strict=True)):
        if bool(is_eval[i]) or str(splits[i]) not in TRAIN_SPLITS:
            continue
        union = after.union
        if len(union.arm_r) < 2 or not union.arm_d or not after.ranked_keys:
            continue
        f = int(folds[i])
        base_c1 = base_specs[f]
        rt = runtimes[f]
        spec = rt.spec
        if spec.emrr is None or not spec.emrr.enabled or rt.pi_d_cal is None:
            continue
        r0_sig = sig.get(union.arm_r[0].smiles)
        r0_lib = float(r0_sig.library_score) if r0_sig is not None else float(union.arm_r[0].library_score)
        r0_lib_eff = r0_lib if math.isfinite(r0_lib) else 0.0
        if r0_lib_eff >= base_c1.max_r1_library:
            continue
        anc = spec.direct_leader_anchor
        st = _prepare_emrr_state(
            after,
            sig,
            d_sigs,
            rt.pi_d_cal,
            spec.emrr,
            use_unified_fg2_mean=spec.vote_config.use_unified_fg2_mean,
            g_cal=g_cal,
            direct_d1_cal=rt.direct_d1_cal,
            direct_r1_cal=rt.direct_r1_cal,
            direct_emrr_alpha=anc.emrr_alpha if anc is not None else 0.0,
            direct_anchor_max_g_eff=anc.anchor_max_g_eff if anc is not None else None,
            direct_anchor_exclude_lib_mass=anc.anchor_exclude_lib_mass if anc is not None else False,
            direct_anchor_scale_d_on_drop=anc.anchor_scale_d_on_drop if anc is not None else False,
            arm_d_emrr_scorer=rt.arm_d_emrr_scorer,
            arm_r_consensus=None,
        )
        ordered_r_bk: list[str] = st["ordered_r_bk"]
        s_r: np.ndarray | None = st["s_r"]
        cur_s_d: np.ndarray | None = st["cur_s_d"]
        if len(ordered_r_bk) < 2 or s_r is None or cur_s_d is None:
            continue
        tck = str(true_cks[i])
        if tck not in ordered_r_bk:
            continue
        tpos = ordered_r_bk.index(tck)
        if tpos < 1:
            continue

        r_pos_u = {k: idx for idx, k in enumerate(st["r_keys"])}
        cand_by_key: dict[str, PooledCandidate] = st["cand_by_key"]
        r_smis_ord = [
            _resolve_candidate_smiles(cand_by_key.get(k), is_arm_r=True, signals=sig, arm_d_signals=d_sigs)
            for k in ordered_r_bk
        ]
        s_r_ord = np.asarray([float(s_r[r_pos_u[k]]) for k in ordered_r_bk], dtype=np.float64)
        cur_d_keys: tuple[str, ...] = st["cur_d_keys"]
        cur_d_cands = [cand_by_key[k] for k in cur_d_keys]
        d_smis_cur = [
            _resolve_candidate_smiles(c, is_arm_r=False, signals=sig, arm_d_signals=d_sigs) for c in cur_d_cands
        ]
        d_echo_cur = np.asarray([bool(c.is_cbw_echo) for c in cur_d_cands], dtype=bool)
        c1_mat = extract_arm_r_consensus_features(
            r_smis_ord,
            s_r_ord,
            d_smis_cur,
            cur_s_d,
            d_echo_cur,
            top_d_k=base_c1.top_d_k,
            tau_r_w=base_c1.tau_r_w,
            tau_d_w=base_c1.tau_d_w,
        )
        c1_deltas = score_arm_r_consensus(c1_mat, base_c1)
        _, tau_r_eff, _ = rt.pi_d_cal.resolve_temps(st["result"], sig)
        base_lg = s_r_ord / float(base_c1.tau_base) + float(base_c1.lam) * c1_deltas / max(float(tau_r_eff), 0.1)

        fg_idf_r = np.asarray(
            [_resolve_r_fg_idf_cosine(cand_by_key.get(k), sig) for k in ordered_r_bk],
            dtype=np.float64,
        )
        fg_idf_clean = np.nan_to_num(fg_idf_r, nan=0.0, posinf=0.0, neginf=0.0)
        x_ctr = fg_idf_clean - float(fg_idf_clean.mean())
        # Strictly exclude locked index 0 from softmax denominator (`R2..R40` target).
        reach_qs.append((f, tck, x_ctr[1:], base_lg[1:], tpos - 1))

    def _fit_1d(qs: Sequence[tuple[int, str, np.ndarray, np.ndarray, int]]) -> tuple[float, float]:
        x_all = np.concatenate([q[2] for q in qs])
        scale = max(float(x_all.std()), 0.01)
        w_q = _ck_dedup_weights(np.asarray([q[1] for q in qs]))
        w_q = w_q / max(float(w_q.mean()), 1e-12)
        blocks = [(q[2] / scale, q[3], q[4], float(w)) for q, w in zip(qs, w_q, strict=True)]
        w_tot = sum(b[3] for b in blocks)

        def _obj(beta_arr: np.ndarray) -> tuple[float, np.ndarray]:
            b_val = float(beta_arr[0])
            loss = 0.0
            grad = 0.0
            for xb, base, tpos_q, w in blocks:
                logits = base + b_val * xb
                m = float(logits.max())
                ex = np.exp(logits - m)
                s_ex = float(ex.sum())
                p = ex / s_ex
                loss += w * (m + math.log(s_ex) - float(logits[tpos_q]))
                p[tpos_q] -= 1.0
                grad += w * float(xb @ p)
            return loss / w_tot + 0.5 * l2 * b_val * b_val, np.asarray(
                [grad / w_tot + l2 * b_val], dtype=np.float64
            )

        opt = minimize(_obj, np.zeros(1, dtype=np.float64), method="L-BFGS-B", jac=True)
        return float(opt.x[0]), float(scale)

    oof_specs: dict[int, ArmRConsensusSpec] = {}
    for fold in DEV:
        tr_qs = [q for q in reach_qs if q[0] != fold]
        held_cks = set(true_cks[folds == fold])
        if {q[1] for q in tr_qs} & held_cks:
            raise ValueError(f"HYGIENE VIOLATION: true_ck overlap in ArmR fg_idf fold {fold}")
        b_f, s_f = _fit_1d(tr_qs)
        oof_specs[fold] = base_specs[fold].model_copy(
            update={"fg_idf_beta": b_f, "fg_idf_scale": s_f, "fg_idf_min_pi_d": float(fg_idf_min_pi_d)}
        )

    serving_spec: ArmRConsensusSpec | None = None
    if fit_serving:
        if serving_base_spec is None:
            raise ValueError("serving_base_spec is required when fit_serving=True")
        if {q[1] for q in reach_qs} & eval_cks:
            raise ValueError("HYGIENE VIOLATION: eval-only ck in serving ArmR fg_idf")
        b_s, s_s = _fit_1d(reach_qs)
        serving_spec = serving_base_spec.model_copy(
            update={"fg_idf_beta": b_s, "fg_idf_scale": s_s, "fg_idf_min_pi_d": float(fg_idf_min_pi_d)}
        )
    return oof_specs, serving_spec


def _collect_slot_calib_rows(
    bundle: dict[str, Any],
    pre_emrr_states: Sequence[tuple[WideV6ArbitratorResult, float | None]],
    base_specs_by_fold: Mapping[int, NeonFusionSpec],
    *,
    columns: tuple[str, ...] = SLOT_CALIB_16_COLUMNS,
) -> list[tuple[int, str, np.ndarray, np.ndarray, int]]:
    """Collect exact post-Step-H `(log_p_norm, X_slot, tpos)` rows via live `extract_slot_calib_features`."""
    df = bundle["df"]
    signals = bundle["signals"]
    arm_d_sigs = bundle["arm_d_signals"]
    folds = df["panel_fold"].to_numpy()
    is_eval = df["is_eval_only"].to_numpy()
    splits = df["split"].to_numpy()
    true_cks = df["true_ck"].to_numpy()
    runtimes = {f: NeonFusionRuntime(base_specs_by_fold[f]) for f in DEV}

    rows: list[tuple[int, str, np.ndarray, np.ndarray, int]] = []
    for i, ((after, g_cal), sig, d_sigs) in enumerate(zip(pre_emrr_states, signals, arm_d_sigs, strict=True)):
        if bool(is_eval[i]) or str(splits[i]) not in TRAIN_SPLITS:
            continue
        union = after.union
        if not union.arm_r or not union.arm_d or not after.ranked_keys:
            continue
        f = int(folds[i])
        rt = runtimes[f]
        spec = rt.spec
        if spec.emrr is None or not spec.emrr.enabled or rt.pi_d_cal is None:
            continue
        anc = spec.direct_leader_anchor
        st = _prepare_emrr_state(
            after,
            sig,
            d_sigs,
            rt.pi_d_cal,
            spec.emrr,
            use_unified_fg2_mean=spec.vote_config.use_unified_fg2_mean,
            g_cal=g_cal,
            direct_d1_cal=rt.direct_d1_cal,
            direct_r1_cal=rt.direct_r1_cal,
            direct_emrr_alpha=anc.emrr_alpha if anc is not None else 0.0,
            direct_anchor_max_g_eff=anc.anchor_max_g_eff if anc is not None else None,
            direct_anchor_exclude_lib_mass=anc.anchor_exclude_lib_mass if anc is not None else False,
            direct_anchor_scale_d_on_drop=anc.anchor_scale_d_on_drop if anc is not None else False,
            arm_d_emrr_scorer=rt.arm_d_emrr_scorer,
            arm_r_consensus=spec.arm_r_consensus,
        )
        res_post_jb: WideV6ArbitratorResult = st["result"]
        bk = res_post_jb.ranked_keys
        lock_n: int = st["lock_n"]
        locked = list(bk[:lock_n])
        lset = set(locked)
        tck = str(true_cks[i])
        ordered_r_bk: list[str] = st["ordered_r_bk"]
        non_echo_d: list[str] = st["non_echo_d"]
        if tck in lset or ((tck not in ordered_r_bk) and (tck not in non_echo_d)):
            continue

        # Exact Step-H TailCalib probability map (matching `apply_emrr_2_25` bit-for-bit!)
        g_eff: float = st["g_eff"]
        pi_q: float = st["pi_q"]
        d_set: set[str] = st["d_set"]
        pr_mono: np.ndarray | None = st["pr_mono"]
        pd_ne: np.ndarray | None = st["pd_ne"]
        if pr_mono is None or pd_ne is None:
            continue
        pr_m = pr_mono.copy()
        pd_m = pd_ne.copy()
        tc = spec.tail_calib
        if tc is not None and g_eff < tc.max_g_eff and pi_q >= tc.min_pi_d:
            lrk_r = np.log(np.arange(1, len(pr_m) + 1, dtype=np.float64))
            lrk_d = np.log(np.arange(1, len(pd_m) + 1, dtype=np.float64))
            r1_is_d = bool(bk and bk[0] in d_set)
            if tc.mode == "regime_a_r1d":
                reg = _arm_r_regime(res_post_jb, sig)
                ad_reg = tc.a_d_db if reg == "db" else (tc.a_d_pc if reg == "pc" else tc.a_d_other)
                ad = ad_reg + (tc.a_d_r1d if r1_is_d else 0.0)
            elif tc.mode == "r1d_a_and_slope":
                ad = tc.a_d_r1d if r1_is_d else 0.0
            else:
                ad = 0.0
            pr_m = pr_m * np.exp(tc.damp * tc.b_r * lrk_r)
            pd_m = pd_m * np.exp(tc.damp * (ad + tc.b_d * lrk_d))

        prob_map: dict[str, float] = {}
        for pos_r, k in enumerate(ordered_r_bk):
            prob_map[k] = float(pr_m[pos_r])
        for pos_d, k in enumerate(non_echo_d):
            prob_map[k] = float(pd_m[pos_d])

        slot_meta, x_slot = extract_slot_calib_features(
            res_post_jb,
            sig,
            d_sigs,
            ordered_r_bk,
            non_echo_d,
            locked,
            r_keys=st["r_keys"],
            d_keys=st["d_keys"],
            cur_d_keys=st["cur_d_keys"],
            s_r=st["s_r"],
            cur_s_d=st["cur_s_d"],
            cand_by_key=st["cand_by_key"],
            columns=columns,
            fps_cache=st["fps_smi_cache"],
        )
        if len(slot_meta) < 2:
            continue
        rem_keys = [m[0] for m in slot_meta]
        if tck not in rem_keys:
            continue
        tpos = rem_keys.index(tck)
        p_cur = np.asarray([prob_map[k] for k in rem_keys], dtype=np.float64)
        p_sum = max(float(p_cur.sum()), 1e-12)
        log_p_norm = np.log(np.maximum(p_cur / p_sum, 1e-9))
        rows.append((f, tck, log_p_norm, x_slot, tpos))
    return rows


def fit_oof_slot_calib_specs(
    bundle: dict[str, Any],
    *,
    slot_rows: Sequence[tuple[int, str, np.ndarray, np.ndarray, int]],
    columns: tuple[str, ...] = SLOT_CALIB_16_COLUMNS,
    blend_weight: float = 0.40,
    max_g_eff: float = 0.50,
    min_pi_d: float = 0.03,
    l2: float = 0.25,
    preserve_arm_r_order: bool = False,
    fit_serving: bool = False,
) -> tuple[dict[int, SlotCalibSpec], SlotCalibSpec | None]:
    """Fit 3-fold OOF (and optional full-dev serving) convex Plackett-Luce `SlotCalibSpec` (`[B12-4]`)."""
    df = bundle["df"]
    folds = df["panel_fold"].to_numpy()
    true_cks = df["true_ck"].to_numpy()
    eval_cks = set(df.loc[df["is_eval_only"], "true_ck"])
    d_dim = len(columns)

    def _fit_on_rows(rows_sub: Sequence[tuple[int, str, np.ndarray, np.ndarray, int]]) -> SlotCalibSpec:
        x_cat = np.vstack([r[3] for r in rows_sub])
        mu = np.nanmean(x_cat, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        x_fill = np.where(np.isfinite(x_cat), x_cat, mu)
        sd = np.maximum(x_fill.std(axis=0), 1e-6)
        w_q = _ck_dedup_weights(np.asarray([r[1] for r in rows_sub]))
        w_q = w_q / max(float(w_q.mean()), 1e-12)
        blocks = [
            (r[2], (np.where(np.isfinite(r[3]), r[3], mu) - mu) / sd, r[4], float(w))
            for r, w in zip(rows_sub, w_q, strict=True)
        ]
        w_tot = sum(b[3] for b in blocks)

        def _obj(beta: np.ndarray) -> tuple[float, np.ndarray]:
            loss = 0.0
            grad = np.zeros(d_dim, dtype=np.float64)
            for lp, xm, tpos_q, w in blocks:
                logits = lp + xm @ beta
                m = float(logits.max())
                ex = np.exp(logits - m)
                s_ex = float(ex.sum())
                p = ex / s_ex
                loss += w * (m + math.log(s_ex) - float(logits[tpos_q]))
                p[tpos_q] -= 1.0
                grad += w * (xm.T @ p)
            return loss / w_tot + 0.5 * l2 * float(beta @ beta), grad / w_tot + l2 * beta

        opt = minimize(_obj, np.zeros(d_dim, dtype=np.float64), method="L-BFGS-B", jac=True)
        beta = opt.x.astype(np.float64)
        return SlotCalibSpec(
            columns=columns,
            model=LinearModelSpec(
                center=tuple(float(v) for v in mu),
                scale=tuple(float(v) for v in sd),
                intercept=0.0,
                coefficients=tuple(float(v) for v in beta),
            ),
            blend_weight=float(blend_weight),
            max_g_eff=float(max_g_eff),
            min_pi_d=float(min_pi_d),
            preserve_arm_r_order=preserve_arm_r_order,
        )

    oof_specs: dict[int, SlotCalibSpec] = {}
    for fold in DEV:
        tr_rows = [r for r in slot_rows if r[0] != fold]
        held_cks = set(true_cks[folds == fold])
        if {r[1] for r in tr_rows} & held_cks:
            raise ValueError(f"HYGIENE VIOLATION: true_ck overlap in SlotCalib fold {fold}")
        oof_specs[fold] = _fit_on_rows(tr_rows)

    serving_spec: SlotCalibSpec | None = None
    if fit_serving:
        if {r[1] for r in slot_rows} & eval_cks:
            raise ValueError("HYGIENE VIOLATION: eval-only ck in serving SlotCalib")
        serving_spec = _fit_on_rows(slot_rows)
    return oof_specs, serving_spec


def load_extra_judge_scores(
    df: pd.DataFrame,
    judges_parquet: Path,
    *,
    aliases: tuple[str, ...] = ("disc", "rtr10"),
) -> list[dict[str, dict[str, tuple[float, float]]]]:
    """Load full-union dev extra judge scores into the exact live `extra_judge_scores` dict contract."""
    jdf = pd.read_parquet(judges_parquet)
    for alias in aliases:
        for suffix in ("spec", "net"):
            col = f"{alias}_{suffix}"
            if col not in jdf.columns:
                raise ValueError(f"Missing column {col!r} in {judges_parquet}")
    by_q: dict[tuple[str, str], dict[str, dict[str, tuple[float, float]]]] = {}
    for (sp, mid), grp in jdf.groupby(["split", "molecule_id"], sort=False):
        smis = grp["smiles"].tolist()
        entry: dict[str, dict[str, tuple[float, float]]] = {}
        for alias in aliases:
            specs = grp[f"{alias}_spec"].tolist()
            nets = grp[f"{alias}_net"].tolist()
            entry[alias] = {str(s): (float(ds), float(dn)) for s, ds, dn in zip(smis, specs, nets, strict=True)}
        by_q[(str(sp), str(mid))] = entry
    empty = {alias: {} for alias in aliases}
    return [by_q.get((str(r.split), str(r.molecule_id)), empty) for r in df.itertuples(index=False)]


def _default_extra_judge_s116(
    aliases: tuple[str, ...] = ("disc", "rtr10"),
    *,
    alpha_arm_r: float | None = None,
    alpha_arm_d: float = 0.25,
    arm_r_agg: Literal["min_extra", "mean_extra", "min_all3", "mean_all3"] | None = None,
    arm_d_agg: Literal["mean_extra", "min_extra", "min_all3", "mean_all3"] = "mean_extra",
) -> ExtraJudgeReorderSpec:
    is_multi = len(aliases) >= 2
    return ExtraJudgeReorderSpec(
        aliases=aliases,
        alpha_arm_r=(0.45 if is_multi else 0.35) if alpha_arm_r is None else alpha_arm_r,
        alpha_arm_d=alpha_arm_d,
        arm_r_agg=("min_extra" if is_multi else "mean_extra") if arm_r_agg is None else arm_r_agg,
        arm_d_agg=arm_d_agg,
        max_lib_arm_r=0.30,
        max_g_v5_arm_r=0.15,
        max_r0_lib_arm_r=0.05,
    )


def _default_head_b1() -> NeonHeadConfig:
    return NeonHeadConfig(
        prune_tier1_prob_rule=False,
        prune_tier1_duel_rule=False,
        prune_tier1_cross_rule=False,
        tier2_require_both_writers=True,
        use_unified_fg2_mean_in_head=False,
    )


def _default_vote_b1(
    *,
    crossover_threshold: float = 0.55,
    single_writer_threshold: float = 0.65,
    tier2_single_writer_threshold: float = 0.40,
) -> NeonVoteConfig:
    return NeonVoteConfig(
        use_unified_fg2_mean=False,
        tier0_threshold=0.50,
        tier1_threshold=0.50,
        tier2_threshold=0.50,
        tier1_rank2_direct_threshold=None,
        tier2_single_writer_threshold=tier2_single_writer_threshold,
        max_r1_library_tier0=0.95,
        max_r1_library_other=0.95,
        max_r1_library_non_dual=0.90,
        tier0_require_orth_guard=False,
        apply_tier1_pubchem_guard=True,
        require_both_writers=True,
        allow_single_writer=True,
        allow_crossover=True,
        crossover_threshold=crossover_threshold,
        single_writer_threshold=single_writer_threshold,
    )


def _default_vote_b2(
    *,
    crossover_threshold: float = 0.55,
    single_writer_threshold: float = 0.65,
    tier2_single_writer_threshold: float = 0.40,
) -> NeonVoteConfig:
    return _default_vote_b1(
        crossover_threshold=crossover_threshold,
        single_writer_threshold=single_writer_threshold,
        tier2_single_writer_threshold=tier2_single_writer_threshold,
    ).model_copy(update={"tier0_threshold": 0.52, "tier1_threshold": 0.52})


def _default_head_b4() -> NeonHeadConfig:
    return _default_head_b1().model_copy(update={"prune_dead_emrr_head_rules": True})


def _default_emrr_b3(*, prior_shift_nats: float = 0.0) -> EMRRConfig:
    return EMRRConfig(
        enabled=True,
        prior_shift_nats=prior_shift_nats,
        lock_tier1_dfg_threshold=0.03,
        lock_d2_under_d1=True,
        zero_cbw_echoes=True,
        preserve_within_arm_order=True,
    )


def _default_emrr_b6(
    *,
    prior_shift_nats: float = 0.0,
    diversity_tanimoto_threshold: float = 0.85,
    diversity_alpha: float = 0.30,
    joint_bayes_r1_threshold: float | None = 0.55,
    joint_bayes_r1_max_r1_lib: float = 0.90,
    joint_bayes_r1_use_regime_temps: bool = True,
) -> EMRRConfig:
    return _default_emrr_b3(prior_shift_nats=prior_shift_nats).model_copy(
        update={
            "diversity_tanimoto_threshold": diversity_tanimoto_threshold,
            "diversity_alpha": diversity_alpha,
            "joint_bayes_r1_threshold": joint_bayes_r1_threshold,
            "joint_bayes_r1_max_r1_lib": joint_bayes_r1_max_r1_lib,
            "joint_bayes_r1_use_regime_temps": joint_bayes_r1_use_regime_temps,
        }
    )


def _default_vote_b7(
    *,
    crossover_threshold: float = 0.55,
    single_writer_threshold: float = 0.65,
    tier2_single_writer_threshold: float = 0.40,
    false_lib_gate_unlock_threshold: float | None = 0.50,
    wr1_only_threshold: float | None = 0.52,
    fp4_only_threshold: float | None = 0.75,
    false_lib_threshold: float | None = 0.45,
    false_lib_min_r1_library: float = 0.85,
) -> NeonVoteConfig:
    return _default_vote_b2(
        crossover_threshold=crossover_threshold,
        single_writer_threshold=single_writer_threshold,
        tier2_single_writer_threshold=tier2_single_writer_threshold,
    ).model_copy(
        update={
            "apply_tier1_pubchem_guard": False,
            "false_lib_gate_unlock_threshold": false_lib_gate_unlock_threshold,
            "wr1_only_threshold": wr1_only_threshold,
            "fp4_only_threshold": fp4_only_threshold,
            "false_lib_threshold": false_lib_threshold,
            "false_lib_min_r1_library": false_lib_min_r1_library,
        }
    )


def _default_emrr_b7(
    *,
    prior_shift_nats: float = 0.0,
    joint_bayes_r1_threshold: float | None = 0.50,
    joint_bayes_r1_false_lib_unlock_threshold: float | None = 0.50,
    joint_bayes_r1_sort_s_d: bool = True,
) -> EMRRConfig:
    return _default_emrr_b6(
        prior_shift_nats=prior_shift_nats,
        joint_bayes_r1_threshold=joint_bayes_r1_threshold,
    ).model_copy(
        update={
            "joint_bayes_r1_false_lib_unlock_threshold": joint_bayes_r1_false_lib_unlock_threshold,
            "joint_bayes_r1_sort_s_d": joint_bayes_r1_sort_s_d,
        }
    )


def _default_emrr_b9(
    *,
    prior_shift_nats: float = 0.0,
    joint_bayes_r1_threshold: float | None = 0.50,
    joint_bayes_r1_false_lib_unlock_threshold: float | None = 0.50,
    joint_bayes_r1_sort_s_d: bool = True,
    d_zipf_eps: float = 0.0,
    d_zipf_gamma: float = 1.5,
    d_zipf_min_pi: float = 0.05,
    d_zipf_max_g: float = 0.20,
    min_d_tail: int = 3,
    min_d_tail_min_pi: float = 0.03,
    min_d_tail_max_g: float = 0.20,
    min_d_tail_replace_after: int = 18,
) -> EMRRConfig:
    return _default_emrr_b7(
        prior_shift_nats=prior_shift_nats,
        joint_bayes_r1_threshold=joint_bayes_r1_threshold,
        joint_bayes_r1_false_lib_unlock_threshold=joint_bayes_r1_false_lib_unlock_threshold,
        joint_bayes_r1_sort_s_d=joint_bayes_r1_sort_s_d,
    ).model_copy(
        update={
            "d_zipf_eps": d_zipf_eps,
            "d_zipf_gamma": d_zipf_gamma,
            "d_zipf_min_pi": d_zipf_min_pi,
            "d_zipf_max_g": d_zipf_max_g,
            "min_d_tail": min_d_tail,
            "min_d_tail_min_pi": min_d_tail_min_pi,
            "min_d_tail_max_g": min_d_tail_max_g,
            "min_d_tail_replace_after": min_d_tail_replace_after,
        }
    )


def _default_emrr_b10(
    *,
    prior_shift_nats: float = 0.0,
    tier0_damp_min_g_eff: float | None = 0.50,
    tier0_damp_max_pi_d: float | None = 0.10,
    tier0_damp_factor: float = 0.25,
) -> EMRRConfig:
    return _default_emrr_b9(prior_shift_nats=prior_shift_nats).model_copy(
        update={
            "tier0_damp_min_g_eff": tier0_damp_min_g_eff,
            "tier0_damp_max_pi_d": tier0_damp_max_pi_d,
            "tier0_damp_factor": tier0_damp_factor,
        }
    )


def _default_emrr_b11(
    *,
    prior_shift_nats: float = 0.0,
    tau_d_nondual_scale: float = 1.12,
) -> EMRRConfig:
    return _default_emrr_b10(prior_shift_nats=prior_shift_nats).model_copy(
        update={"tau_d_nondual_scale": tau_d_nondual_scale}
    )


def _upgrade_direct_anchor_b10(
    spec: DirectLeaderAnchorSpec,
    *,
    d1_post_platt: tuple[float, float] | None = None,
    r1_post_platt: tuple[float, float] | None = None,
    emrr_alpha: float = 0.50,
    anchor_scale_d_on_drop: bool = True,
    anchor_exclude_lib_mass: bool = True,
    anchor_max_g_eff: float | None = 0.20,
    direct_head_veto_vote_max: float | None = 0.50,
    direct_head_veto_prat_max: float | None = 0.40,
    rescue_min_margin: float | None = 0.10,
    rescue_min_pd1: float = 0.40,
    rescue_min_prat: float | None = 0.56,
    rescue_max_g_cal: float = 0.50,
    rescue_exclude_fp4_only: bool = True,
) -> DirectLeaderAnchorSpec:
    return spec.model_copy(
        update={
            "emrr_alpha": emrr_alpha,
            "anchor_scale_d_on_drop": anchor_scale_d_on_drop,
            "anchor_exclude_lib_mass": anchor_exclude_lib_mass,
            "anchor_max_g_eff": anchor_max_g_eff,
            "direct_head_veto_vote_max": direct_head_veto_vote_max,
            "direct_head_veto_prat_max": direct_head_veto_prat_max,
            "d1_post_platt": d1_post_platt,
            "r1_post_platt": r1_post_platt,
            "rescue_min_margin": rescue_min_margin,
            "rescue_min_pd1": rescue_min_pd1,
            "rescue_min_prat": rescue_min_prat,
            "rescue_max_g_cal": rescue_max_g_cal,
            "rescue_exclude_fp4_only": rescue_exclude_fp4_only,
        }
    )


def build_export_artifacts(
    bundle: dict[str, Any],
    *,
    batch: int = 6,
    extra_judge_reorder: ExtraJudgeReorderSpec | None = None,
    extra_judge_scores: Sequence[Mapping[str, Mapping[str, tuple[float, float]]]] | None = None,
) -> dict[str, Any]:
    """Build exact OOF fold specs and full non-eval `{0,1,2}` serving `NeonFusionSpec` with zero duplication.

    Preserves 3-fold OOF `stage2_cross_score_z` inside `bundle["arm_d_signals"]` for test-time `CrossArmDRanker`
    sharpness parity (NEVER in-sample `CrossArmDRanker`), strictly excludes `is_eval_only`, duplicate `t1`, and
    `is_fresh250`, and returns feature matrices for `1e-10` replay parity verification in `cli.neon_fusion_fit`.
    """
    if batch not in tuple(range(1, 19)):
        raise ValueError(f"Unsupported Neon-Astra batch: {batch} (expected 1..18)")
    if batch >= 13 and extra_judge_scores is None:
        raise ValueError(f"Neon-Astra batch {batch} requires extra_judge_scores (--judges-parquet)")

    df = bundle["df"]
    results = bundle["results"]
    signals = bundle["signals"]
    d1_sigs = bundle["d1_signals"]

    tr_base = (~df["is_eval_only"].to_numpy()) & df["split"].isin(TRAIN_SPLITS).to_numpy()
    eval_cks = set(df.loc[df["is_eval_only"], "true_ck"])
    true_ck = df["true_ck"].to_numpy()
    if bool((tr_base & df["is_eval_only"].to_numpy()).any()) or bool(
        (tr_base & df["split"].eq("t1").to_numpy()).any()
    ):
        raise ValueError("HYGIENE VIOLATION: eval-only or duplicate t1 in serving training mask")
    if set(true_ck[tr_base]) & eval_cks:
        raise ValueError("HYGIENE VIOLATION: serving training connectivity key overlaps is_eval_only")

    head_cfg = _default_head_b1()
    duel_folds = fit_oof_legacy_duel_folds(bundle)

    valid = np.array(
        [
            bool(res.union.arm_r and res.union.arm_d and all(c.smiles in sig for c in res.union.arm_r))
            for res, sig in zip(results, signals, strict=True)
        ]
    )
    has_both = np.array([bool(res.union.arm_r and res.union.arm_d) for res in results])
    r1_ck = np.array([res.union.connectivity_keys[0] if res.union.arm_r else None for res in results])
    d1_ck = np.array(
        [res.union.connectivity_keys[len(res.union.arm_r)] if res.union.arm_d else None for res in results]
    )
    decisive = tr_base & valid & (~df["gate_is_cbw_echo"].to_numpy()) & ((r1_ck == true_ck) | (d1_ck == true_ck))
    y_vote = (d1_ck == true_ck).astype(np.float64)
    y_d = df["true_in_d"].to_numpy(dtype=np.float64)

    if batch == 1:
        vote_cfg = _default_vote_b1()
        vote_oof = fit_oof_vote_specs(
            bundle, columns=VOTE_COLUMNS, direct_only=False, use_unified_fg2_mean=False, fix_crossover_rte=True
        )
        pi_d_oof, _ = fit_oof_calibrated_pi_d(bundle, l2=0.025, use_unified_fg2_mean=False)
        x_vote = np.vstack(
            [
                neon_vote_features(res, sig, d1s, columns=VOTE_COLUMNS, use_unified_fg2_mean=False)
                if ok
                else np.zeros(len(VOTE_COLUMNS), dtype=np.float64)
                for res, sig, d1s, ok in zip(results, signals, d1_sigs, valid, strict=True)
            ]
        )
        x_pi = np.vstack(
            [
                pi_d_cal_features(res, sig, d1s, use_unified_fg2_mean=False)
                if ok
                else np.zeros(len(PI_D_CAL_COLUMNS), dtype=np.float64)
                for res, sig, d1s, ok in zip(results, signals, d1_sigs, has_both, strict=True)
            ]
        )
        serving_vote = fit_pair_spec(x_vote[decisive], y_vote[decisive], VOTE_COLUMNS)
        tr_pi = tr_base & df["true_in_u"].to_numpy() & has_both
        center, scale, intercept, coefs = fit_l2_logistic(x_pi[tr_pi], y_d[tr_pi], l2=0.025)
        tau_c1, tau_r, tau_d = _fit_temps_on_mask(
            df,
            results,
            tr_base & df["true_in_r"].to_numpy(),
            tr_base & df["true_in_d"].to_numpy(),
            dedup_ck=False,
        )
        serving_pi_d = CalibratedPiDSpec(
            columns=PI_D_CAL_COLUMNS,
            center=tuple(float(v) for v in center),
            scale=tuple(float(v) for v in scale),
            intercept=intercept,
            coefficients=tuple(float(v) for v in coefs),
            prior_offset=0.0,
            booster=None,
            blend_mode="lr",
            tau_c1=tau_c1,
            tau_r=tau_r,
            tau_d=tau_d,
        )
        oof_specs = {
            f: NeonFusionSpec(
                head=head_cfg,
                vote_config=vote_cfg,
                vote_model=vote_oof[f],
                duel_weights=duel_folds[f],
                pi_d_cal=pi_d_oof[f],
            )
            for f in DEV
        }
        serving_spec = NeonFusionSpec(
            head=head_cfg,
            vote_config=vote_cfg,
            vote_model=serving_vote,
            duel_weights=SERVING_DUEL,
            pi_d_cal=serving_pi_d,
        )
    else:
        head_cfg = _default_head_b4() if batch >= 4 else _default_head_b1()
        vote_cfg = _default_vote_b7() if batch >= 7 else _default_vote_b2()
        veto_thr: float | None = None if batch >= 7 else 0.20
        head_veto_thr = 0.15 if batch >= 4 else None
        direct_head_veto_thr = 0.32 if batch >= 7 else None
        vote_cols = NEON_B5_VOTE_COLUMNS if batch >= 5 else NEON_B2_VOTE_COLUMNS
        pi_cols = NEON_B5_PID_COLUMNS if batch >= 5 else NEON_B2_VOTE_COLUMNS
        arm_r_cols = ARM_R_SEL1_B5_COLUMNS if batch >= 5 else ARM_R_SEL1_COLUMNS

        if batch >= 4:
            false_lib_oof, x_fl, has_lib = fit_oof_false_lib_gate_specs(bundle, combine_mode="min")
            arm_d_oof = fit_oof_within_arm_d_specs(
                bundle,
                max_challenger_rank=5,
                threshold=0.55,
                use_unified_fg2_mean=False,
                dedup_ck=True,
                three_view=True,
                require_both_writers_consistent=True,
                sync_tier_on_swap=True,
                combine_mode="min_lr_tree_mean",
            )
        else:
            false_lib_oof, x_fl, has_lib = None, None, None
            arm_d_oof = fit_oof_within_arm_d_specs(
                bundle, max_challenger_rank=5, threshold=0.55, use_unified_fg2_mean=False
            )

        res_train_b5 = (
            _apply_oof_false_lib_results(bundle, false_lib_oof) if (batch >= 5 and false_lib_oof) else None
        )

        vote_oof = fit_oof_vote_specs(
            bundle,
            columns=vote_cols,
            direct_only=False,
            use_unified_fg2_mean=False,
            fix_crossover_rte=True,
            three_view=(batch >= 5),
            l2=0.025,
            l2_grid=(0.008, 0.025, 0.08),
            num_boost_round=80,
            num_leaves=7,
            min_data_in_leaf=35,
            lambda_l2=5.0,
            feature_fraction=0.8,
            combine_mode="min_lr_tree_mean",
            results_override=res_train_b5,
        )
        pi_rounds, pi_md, pi_lam, pi_ff = (60, 30, 3.0, 1.0) if batch == 2 else (80, 35, 5.0, 0.8)
        pi_oof_views: dict[str, np.ndarray] | None = None
        if batch >= 6:
            pi_d_oof, _, pi_oof_views = fit_oof_calibrated_pi_d_b6(
                bundle,
                columns=pi_cols,
                blend_mode="platt_geom3",
                conservative_mode="min3",
                use_regime_temps=True,
                l2=0.025,
                l2_grid=(0.008, 0.025, 0.08),
                num_boost_round=pi_rounds,
                num_leaves=7,
                max_depth=3,
                min_data_in_leaf=pi_md,
                lambda_l2=pi_lam,
                feature_fraction=pi_ff,
                use_unified_fg2_mean=False,
                results_override=res_train_b5,
            )
            emrr_cfg: EMRRConfig | None = (
                _default_emrr_b9(prior_shift_nats=0.0)
                if batch >= 9
                else _default_emrr_b7(prior_shift_nats=0.0)
                if batch >= 7
                else _default_emrr_b6(prior_shift_nats=0.0)
            )
        else:
            pi_d_oof, _ = fit_oof_calibrated_pi_d_b2(
                bundle,
                columns=pi_cols,
                l2=0.025,
                num_boost_round=pi_rounds,
                num_leaves=7,
                max_depth=3,
                min_data_in_leaf=pi_md,
                lambda_l2=pi_lam,
                feature_fraction=pi_ff,
                use_unified_fg2_mean=False,
                results_override=res_train_b5,
            )
            emrr_cfg = _default_emrr_b3(prior_shift_nats=0.0) if batch >= 3 else None

        direct_anchor_oof: dict[int, DirectLeaderAnchorSpec] | None = None
        direct_oof_meta: dict[str, np.ndarray] | None = None
        if batch >= 7:
            direct_anchor_oof, direct_oof_meta = fit_oof_direct_leader_anchor_specs(
                bundle,
                columns=pi_cols,
                emrr_alpha=0.25,
                l2_grid=(0.008, 0.025, 0.08),
                num_boost_round=pi_rounds,
                num_leaves=7,
                max_depth=3,
                min_data_in_leaf=pi_md,
                lambda_l2=pi_lam,
                feature_fraction=pi_ff,
                use_unified_fg2_mean=False,
                results_override=res_train_b5,
            )
        if batch == 3:
            arm_r_oof = fit_oof_arm_r_sel_specs(bundle, columns=arm_r_cols)
        elif batch >= 4:
            arm_r_oof = fit_oof_arm_r_sel_specs(
                bundle, columns=arm_r_cols, max_r1_library=0.50, three_view=True, combine_mode="min3"
            )
        else:
            arm_r_oof = None

        # Pre-apply feature matrices for `verify_oof_replay` parity check on unmodified `res`.
        x_vote_parity = np.vstack(
            [
                neon_vote_features(res, sig, d1s, columns=vote_cols, use_unified_fg2_mean=False)
                if ok
                else np.zeros(len(vote_cols), dtype=np.float64)
                for res, sig, d1s, ok in zip(results, signals, d1_sigs, valid, strict=True)
            ]
        )
        x_pi_parity = (
            x_vote_parity
            if pi_cols == vote_cols
            else np.vstack(
                [
                    neon_vote_features(res, sig, d1s, columns=pi_cols, use_unified_fg2_mean=False)
                    if ok
                    else np.zeros(len(pi_cols), dtype=np.float64)
                    for res, sig, d1s, ok in zip(results, signals, d1_sigs, valid, strict=True)
                ]
            )
        )

        # Serving fit uses strictly OOF `g_eff` results in Batch 5 (matching live Step-0 `apply_false_lib_gate`!).
        res_fit = res_train_b5 if res_train_b5 is not None else results
        x_vote_fit = (
            x_vote_parity
            if res_train_b5 is None
            else np.vstack(
                [
                    neon_vote_features(res, sig, d1s, columns=vote_cols, use_unified_fg2_mean=False)
                    if ok
                    else np.zeros(len(vote_cols), dtype=np.float64)
                    for res, sig, d1s, ok in zip(res_fit, signals, d1_sigs, valid, strict=True)
                ]
            )
        )
        x_pi_fit = (
            x_pi_parity
            if res_train_b5 is None
            else np.vstack(
                [
                    neon_vote_features(res, sig, d1s, columns=pi_cols, use_unified_fg2_mean=False)
                    if ok
                    else np.zeros(len(pi_cols), dtype=np.float64)
                    for res, sig, d1s, ok in zip(res_fit, signals, d1_sigs, valid, strict=True)
                ]
            )
        )

        if batch >= 5:
            serving_vote: BinaryClassifierSpec = fit_three_view_spec(
                x_vote_fit[decisive],
                y_vote[decisive],
                vote_cols,
                l2_grid=(0.008, 0.025, 0.08),
                gb_rounds=80,
                et_rounds=100,
                num_leaves=7,
                max_depth=3,
                gb_min_data_in_leaf=35,
                et_min_data_in_leaf=30,
                lambda_l2=5.0,
                gb_feature_fraction=0.75,
                et_feature_fraction=0.70,
                bagging_fraction=0.80,
                combine_mode="min_lr_tree_mean",
            )
        else:
            serving_vote = fit_pair_spec(
                x_vote_fit[decisive],
                y_vote[decisive],
                vote_cols,
                l2=0.025,
                num_boost_round=80,
                num_leaves=7,
                min_data_in_leaf=35,
                lambda_l2=5.0,
                feature_fraction=0.8,
            )
        tr_pi = tr_base & df["true_in_u"].to_numpy() & valid
        w_pi = _ck_dedup_weights(true_ck[tr_pi])
        if batch >= 6:
            assert pi_oof_views is not None
            # Fit serving Platt params STRICTLY on 3-fold OOF predictions (DEV {0,1,2} non-eval, NEVER in-sample!).
            srv_platt_lr = fit_platt_params(pi_oof_views["lr"][tr_pi], y_d[tr_pi], w_pi)
            srv_platt_gb = fit_platt_params(pi_oof_views["gb"][tr_pi], y_d[tr_pi], w_pi)
            srv_platt_et = fit_platt_params(pi_oof_views["et"][tr_pi], y_d[tr_pi], w_pi)
            srv_tv = fit_three_view_spec(
                x_pi_fit[tr_pi],
                y_d[tr_pi],
                pi_cols,
                weights=w_pi,
                l2_grid=(0.008, 0.025, 0.08),
                gb_rounds=pi_rounds,
                et_rounds=pi_rounds + 20,
                num_leaves=7,
                max_depth=3,
                gb_min_data_in_leaf=pi_md,
                et_min_data_in_leaf=max(20, pi_md - 5),
                lambda_l2=pi_lam,
                gb_feature_fraction=min(pi_ff, 0.75),
                et_feature_fraction=0.70,
                bagging_fraction=0.80,
                combine_mode="min3",
            )
            srv_tdict = _fit_regime_temps_on_mask(
                df,
                res_fit,
                signals,
                tr_base & df["true_in_r"].to_numpy(),
                tr_base & df["true_in_d"].to_numpy(),
                dedup_ck=True,
            )
            mid_lr = srv_tv.lr_models[len(srv_tv.lr_models) // 2]
            serving_pi_d = CalibratedPiDSpec(
                columns=pi_cols,
                center=mid_lr.center,
                scale=mid_lr.scale,
                intercept=mid_lr.intercept,
                coefficients=mid_lr.coefficients,
                prior_offset=0.0,
                booster=None,
                blend_mode="platt_geom3",
                three_view=srv_tv,
                platt_lr=srv_platt_lr,
                platt_gb=srv_platt_gb,
                platt_et=srv_platt_et,
                **srv_tdict,
            )
        else:
            pi_pair = fit_pair_spec(
                x_pi_fit[tr_pi],
                y_d[tr_pi],
                pi_cols,
                weights=w_pi,
                l2=0.025,
                num_boost_round=pi_rounds,
                num_leaves=7,
                max_depth=3,
                min_data_in_leaf=pi_md,
                lambda_l2=pi_lam,
                feature_fraction=pi_ff,
            )
            tau_c1, tau_r, tau_d = _fit_temps_on_mask(
                df,
                res_fit,
                tr_base & df["true_in_r"].to_numpy(),
                tr_base & df["true_in_d"].to_numpy(),
                dedup_ck=True,
            )
            serving_pi_d = CalibratedPiDSpec(
                columns=pi_cols,
                center=pi_pair.center,
                scale=pi_pair.scale,
                intercept=pi_pair.intercept,
                coefficients=pi_pair.coefficients,
                prior_offset=0.0,
                booster=pi_pair.booster,
                blend_mode="min",
                tau_c1=tau_c1,
                tau_r=tau_r,
                tau_d=tau_d,
            )
        x_vote, x_pi = x_vote_parity, x_pi_parity

        serving_direct_anchor: DirectLeaderAnchorSpec | None = None
        if batch >= 7:
            assert direct_oof_meta is not None
            tr_dir = tr_base & valid
            assert not (set(true_ck[tr_dir]) & eval_cks), "HYGIENE VIOLATION: eval-only ck in serving Direct77"
            w_dir = _ck_dedup_weights(true_ck[tr_dir])

            def _fit_srv_direct(y_key: str, prefix: str) -> CalibratedThreeViewSpec:
                y_target = direct_oof_meta[y_key]
                # Fit serving Platt params STRICTLY on 3-fold OOF predictions (NEVER in-sample!).
                pl_lr = fit_platt_params(direct_oof_meta[f"{prefix}_lr"][tr_dir], y_target[tr_dir], w_dir)
                pl_gb = fit_platt_params(direct_oof_meta[f"{prefix}_gb"][tr_dir], y_target[tr_dir], w_dir)
                pl_et = fit_platt_params(direct_oof_meta[f"{prefix}_et"][tr_dir], y_target[tr_dir], w_dir)
                tv_srv = fit_three_view_spec(
                    x_pi_fit[tr_dir],
                    y_target[tr_dir],
                    pi_cols,
                    weights=w_dir,
                    l2_grid=(0.008, 0.025, 0.08),
                    gb_rounds=pi_rounds,
                    et_rounds=pi_rounds + 20,
                    num_leaves=7,
                    max_depth=3,
                    gb_min_data_in_leaf=pi_md,
                    et_min_data_in_leaf=max(20, pi_md - 5),
                    lambda_l2=pi_lam,
                    gb_feature_fraction=min(pi_ff, 0.75),
                    et_feature_fraction=0.70,
                    bagging_fraction=0.80,
                    combine_mode="min3",
                )
                return CalibratedThreeViewSpec(
                    model=tv_srv,
                    platt_lr=pl_lr,
                    platt_gb=pl_gb,
                    platt_et=pl_et,
                    combine_mode="platt_geom3",
                )

            serving_direct_anchor = DirectLeaderAnchorSpec(
                d1_model=_fit_srv_direct("y_d1", "d1"),
                r1_model=_fit_srv_direct("y_r1", "r1"),
                emrr_alpha=0.25,
            )

        serving_false_lib: FalseLibraryGateSpec | None = None
        if batch >= 4 and x_fl is not None and has_lib is not None:
            tr_fl = tr_base & has_lib
            assert not (set(true_ck[tr_fl]) & eval_cks), "HYGIENE VIOLATION: eval-only ck in serving false_lib_gate"
            y_tlib = df["y_true_lib"].to_numpy(dtype=np.float64)
            serving_false_lib = FalseLibraryGateSpec(
                model=fit_pair_spec(
                    x_fl[tr_fl],
                    y_tlib[tr_fl],
                    FALSE_LIB_GATE_COLUMNS,
                    weights=_ck_dedup_weights(true_ck[tr_fl]),
                    l2=0.10,
                    num_boost_round=50,
                    num_leaves=5,
                    max_depth=3,
                    min_data_in_leaf=30,
                    lambda_l2=8.0,
                    feature_fraction=0.8,
                ),
                min_library_score=0.05,
                combine_mode="min",
            )

        x_ad, y_ad, _, ck_ad = _collect_within_arm_d_pairs(
            bundle, max_challenger_rank=5, use_unified_fg2_mean=False
        )
        assert not (set(ck_ad) & eval_cks), "HYGIENE VIOLATION: eval-only ck in serving Arm-D rerank"
        if batch >= 4:
            serving_arm_d = WithinArmDRerankSpec(
                model=fit_three_view_spec(
                    x_ad,
                    y_ad,
                    WITHIN_ARM_D_COLUMNS,
                    weights=_ck_dedup_weights(ck_ad),
                    l2_grid=(0.02, 0.05, 0.15),
                    gb_rounds=80,
                    et_rounds=100,
                    num_leaves=5,
                    max_depth=3,
                    gb_min_data_in_leaf=25,
                    et_min_data_in_leaf=20,
                    lambda_l2=5.0,
                    gb_feature_fraction=0.75,
                    et_feature_fraction=0.70,
                    bagging_fraction=0.80,
                    combine_mode="min_lr_tree_mean",
                ),
                max_challenger_rank=5,
                threshold=0.55,
                use_unified_fg2_mean=False,
                require_both_writers_consistent=True,
                sync_tier_on_swap=True,
            )
        else:
            serving_arm_d = WithinArmDRerankSpec(
                model=fit_pair_spec(
                    x_ad,
                    y_ad,
                    WITHIN_ARM_D_COLUMNS,
                    l2=0.05,
                    num_boost_round=80,
                    num_leaves=5,
                    max_depth=3,
                    min_data_in_leaf=25,
                    lambda_l2=5.0,
                    feature_fraction=0.8,
                ),
                max_challenger_rank=5,
                threshold=0.55,
                use_unified_fg2_mean=False,
            )

        serving_arm_r: ArmRSelJudgeSpec | None = None
        x_arm_r_mat: np.ndarray | None = None
        if batch >= 3:
            x_ar, y_ar, _, ck_ar = _collect_arm_r_sel_pairs(bundle, columns=arm_r_cols)
            assert not (set(ck_ar) & eval_cks), "HYGIENE VIOLATION: eval-only ck in serving Arm-R SelR1"
            if batch >= 4:
                ar_model: PairClassifierSpec | ThreeViewClassifierSpec = fit_three_view_spec(
                    x_ar,
                    y_ar,
                    arm_r_cols,
                    l2_grid=(0.03, 0.1, 0.3),
                    gb_rounds=40,
                    et_rounds=60,
                    num_leaves=5,
                    max_depth=3,
                    gb_min_data_in_leaf=25,
                    et_min_data_in_leaf=20,
                    lambda_l2=5.0,
                    gb_feature_fraction=0.75,
                    et_feature_fraction=0.70,
                    bagging_fraction=0.80,
                    combine_mode="min3",
                )
            else:
                ar_model = fit_pair_spec(
                    x_ar,
                    y_ar,
                    arm_r_cols,
                    l2=0.1,
                    num_boost_round=40,
                    num_leaves=5,
                    max_depth=3,
                    min_data_in_leaf=25,
                    lambda_l2=5.0,
                    feature_fraction=1.0,
                )
            serving_arm_r = ArmRSelJudgeSpec(
                model=ar_model,
                threshold=0.50,
                max_sel1_rank=10,
                max_r1_fg=0.75,
                max_r1_library=0.50 if batch >= 4 else None,
                min_delta_dec_net=-1.0,
                min_delta_fg=-0.08,
                min_delta_rte=-0.08,
            )
            selectors = bundle["selectors"]
            x_arm_r_rows: list[np.ndarray] = []
            for res, sel, sig in zip(results, selectors, signals, strict=True):
                if (
                    res.union.arm_r
                    and sel
                    and res.union.arm_r[0].smiles != sel[0]
                    and res.union.arm_r[0].smiles in sig
                    and sel[0] in sig
                ):
                    sel_cand = next((c for c in res.union.arm_r[1:] if c.smiles == sel[0]), None)
                    if sel_cand is not None:
                        x_arm_r_rows.append(
                            arm_r_sel_features(res, sig, res.union.arm_r[0], sel_cand, columns=arm_r_cols)
                        )
                        continue
                x_arm_r_rows.append(np.zeros(len(arm_r_cols), dtype=np.float64))
            x_arm_r_mat = np.vstack(x_arm_r_rows)

        arm_d_feat_cache: list[dict[str, np.ndarray]] | None = None
        arm_d_emrr_oof: dict[int, ArmDEmrrScorerSpec] | None = None
        serving_arm_d_emrr: ArmDEmrrScorerSpec | None = None
        if batch >= 8:
            arm_d_feat_cache = extract_bundle_arm_d_emrr_cache(bundle)
            arm_d_emrr_oof, serving_arm_d_emrr = fit_oof_arm_d_emrr_scorer_specs(
                bundle,
                lr_columns=ARM_D_LR_43_COLUMNS,
                fit_trees=False,
                lr_l2=0.15,
                blend_weight=0.50,
                mode2_margin=None,
                feat_cache=arm_d_feat_cache,
                fit_serving=True,
            )

        arm_r_cons_oof: dict[int, ArmRConsensusSpec] | None = None
        serving_arm_r_cons: ArmRConsensusSpec | None = None
        tail_calib_oof: dict[int, TailCalibSpec] | None = None
        serving_tail_calib: TailCalibSpec | None = None
        x_arm_r_cons_mat: np.ndarray | None = None
        if batch >= 9:
            b8_base_oof = {
                f: NeonFusionSpec(
                    head=head_cfg,
                    vote_config=vote_cfg,
                    vote_model=vote_oof[f],
                    duel_weights=duel_folds[f],
                    tier1_duel_veto_threshold=veto_thr,
                    tier1_head_veto_threshold=head_veto_thr,
                    tier1_direct_head_veto_threshold=direct_head_veto_thr,
                    false_lib_gate=false_lib_oof[f] if false_lib_oof is not None else None,
                    arm_d_rerank=arm_d_oof[f],
                    pi_d_cal=pi_d_oof[f],
                    direct_leader_anchor=direct_anchor_oof[f] if direct_anchor_oof is not None else None,
                    arm_d_emrr_scorer=arm_d_emrr_oof[f] if arm_d_emrr_oof is not None else None,
                    emrr=emrr_cfg,
                    arm_r_leg=arm_r_oof[f] if arm_r_oof is not None else None,
                )
                for f in DEV
            }
            pre_emrr_oof = _collect_oof_pre_emrr_states(bundle, b8_base_oof)
            arm_r_cons_oof, serving_arm_r_cons = fit_oof_arm_r_consensus_specs(
                bundle,
                pre_emrr_states=pre_emrr_oof,
                arm_d_emrr_scorer_specs=arm_d_emrr_oof,
                lam=1.25,
                l2=0.05,
                fit_serving=True,
            )
            b9_pre_tail_oof = {
                f: b8_base_oof[f].model_copy(update={"arm_r_consensus": arm_r_cons_oof[f]}) for f in DEV
            }
            tail_rows = _collect_tail_calib_rows(bundle, pre_emrr_oof, b9_pre_tail_oof)
            tail_calib_oof, serving_tail_calib = fit_oof_tail_calib_specs(
                bundle,
                tail_rows=tail_rows,
                mode="regime_a_r1d",
                damp=1.0,
                max_g_eff=0.10,
                min_pi_d=0.15,
                l2=5.0,
                fit_serving=True,
            )

        direct_anchor_final_oof = direct_anchor_oof
        serving_direct_anchor_final = serving_direct_anchor
        emrr_final = emrr_cfg
        arm_d_final_oof = arm_d_oof
        serving_arm_d_final = serving_arm_d
        arm_d_emrr_final_oof = arm_d_emrr_oof
        serving_arm_d_emrr_final = serving_arm_d_emrr
        if batch >= 10:
            assert (
                direct_anchor_oof is not None and direct_oof_meta is not None and serving_direct_anchor is not None
            )
            tr_dir_b10 = tr_base & valid
            w_dir_b10 = _ck_dedup_weights(true_ck[tr_dir_b10])
            # Fit serving post-ensemble Shrunk-1D-Platt STRICTLY on 3-fold OOF predictions (NEVER in-sample!).
            srv_d1_post_platt = fit_platt_params(
                direct_oof_meta["p_d1"][tr_dir_b10], direct_oof_meta["y_d1"][tr_dir_b10], w_dir_b10, l2=0.05
            )
            srv_r1_post_platt = fit_platt_params(
                direct_oof_meta["p_r1"][tr_dir_b10], direct_oof_meta["y_r1"][tr_dir_b10], w_dir_b10, l2=0.05
            )
            direct_anchor_final_oof = {
                f: _upgrade_direct_anchor_b10(
                    direct_anchor_oof[f],
                    d1_post_platt=direct_oof_meta["d1_post_platt_oof"][f],
                    r1_post_platt=direct_oof_meta["r1_post_platt_oof"][f],
                )
                for f in DEV
            }
            serving_direct_anchor_final = _upgrade_direct_anchor_b10(
                serving_direct_anchor,
                d1_post_platt=srv_d1_post_platt,
                r1_post_platt=srv_r1_post_platt,
            )
            emrr_final = _default_emrr_b10(prior_shift_nats=0.0)

        if batch >= 11:
            assert (
                arm_d_emrr_oof is not None
                and serving_arm_d_emrr is not None
                and arm_r_cons_oof is not None
                and direct_anchor_final_oof is not None
            )
            emrr_final = _default_emrr_b11(prior_shift_nats=0.0)
            arm_d_final_oof = {
                f: sp.model_copy(update={"prewad_lr_veto_threshold": -0.70}) for f, sp in arm_d_oof.items()
            }
            serving_arm_d_final = serving_arm_d.model_copy(update={"prewad_lr_veto_threshold": -0.70})
            b11_pre_tail_oof = {
                f: NeonFusionSpec(
                    head=head_cfg,
                    vote_config=vote_cfg,
                    vote_model=vote_oof[f],
                    duel_weights=duel_folds[f],
                    tier1_duel_veto_threshold=veto_thr,
                    tier1_head_veto_threshold=head_veto_thr,
                    tier1_direct_head_veto_threshold=direct_head_veto_thr,
                    false_lib_gate=false_lib_oof[f] if false_lib_oof is not None else None,
                    arm_d_rerank=arm_d_final_oof[f],
                    pi_d_cal=pi_d_oof[f],
                    direct_leader_anchor=direct_anchor_final_oof[f],
                    arm_d_emrr_scorer=arm_d_emrr_oof[f],
                    arm_r_consensus=arm_r_cons_oof[f],
                    emrr=emrr_final,
                    arm_r_leg=arm_r_oof[f] if arm_r_oof is not None else None,
                )
                for f in DEV
            }
            pre_emrr_b11 = _collect_oof_pre_emrr_states(bundle, b11_pre_tail_oof)
            tail_rows_b11 = _collect_tail_calib_rows(bundle, pre_emrr_b11, b11_pre_tail_oof)
            tail_calib_oof, serving_tail_calib = fit_oof_tail_calib_specs(
                bundle,
                tail_rows=tail_rows_b11,
                mode="regime_a_r1d",
                damp=1.0,
                max_g_eff=0.10,
                min_pi_d=0.15,
                l2=5.0,
                fit_serving=True,
            )
            arm_d_emrr_final_oof, serving_arm_d_emrr_final = fit_oof_ord_lr55_mr_specs(
                bundle,
                base_specs=arm_d_emrr_oof,
                serving_base_spec=serving_arm_d_emrr,
                ord_columns=ARM_D_LR_55_MR_COLUMNS,
                lr_l2=0.30,
                ord_mode2_dz_threshold=0.80,
                ord_mode2_dcomb_threshold=0.75,
                feat_cache=arm_d_feat_cache,
                fit_serving=True,
            )

        slot_calib_oof: dict[int, SlotCalibSpec] | None = None
        serving_slot_calib: SlotCalibSpec | None = None
        if batch >= 12:
            assert (
                arm_r_cons_oof is not None
                and serving_arm_r_cons is not None
                and arm_d_emrr_final_oof is not None
                and direct_anchor_final_oof is not None
            )
            b12_base_for_c1 = {
                f: b11_pre_tail_oof[f].model_copy(update={"arm_d_emrr_scorer": arm_d_emrr_final_oof[f]})
                for f in DEV
            }
            arm_r_cons_oof, serving_arm_r_cons = fit_oof_arm_r_fg_idf_residual_specs(
                bundle,
                base_specs=arm_r_cons_oof,
                serving_base_spec=serving_arm_r_cons,
                pre_emrr_states=pre_emrr_b11,
                base_neon_specs_by_fold=b12_base_for_c1,
                fg_idf_min_pi_d=0.03,
                l2=0.30,
                fit_serving=True,
            )
            b12_pre_tail_oof = {
                f: b12_base_for_c1[f].model_copy(update={"arm_r_consensus": arm_r_cons_oof[f]}) for f in DEV
            }
            tail_rows_b12 = _collect_tail_calib_rows(bundle, pre_emrr_b11, b12_pre_tail_oof)
            tail_calib_oof, serving_tail_calib = fit_oof_tail_calib_specs(
                bundle,
                tail_rows=tail_rows_b12,
                mode="regime_a_r1d",
                damp=1.0,
                max_g_eff=0.10,
                min_pi_d=0.18,
                l2=5.0,
                fit_serving=True,
            )
            b12_pre_slot_oof = {
                f: b12_pre_tail_oof[f].model_copy(update={"tail_calib": tail_calib_oof[f]}) for f in DEV
            }
            slot_rows_b12 = _collect_slot_calib_rows(
                bundle, pre_emrr_b11, b12_pre_slot_oof, columns=SLOT_CALIB_16_COLUMNS
            )
            slot_calib_oof, serving_slot_calib = fit_oof_slot_calib_specs(
                bundle,
                slot_rows=slot_rows_b12,
                columns=SLOT_CALIB_16_COLUMNS,
                blend_weight=0.40,
                max_g_eff=0.50,
                min_pi_d=0.03,
                l2=0.25,
                fit_serving=True,
            )

        ej_spec = extra_judge_reorder
        oof_specs = {
            f: NeonFusionSpec(
                head=head_cfg,
                vote_config=vote_cfg,
                vote_model=vote_oof[f],
                duel_weights=duel_folds[f],
                tier1_duel_veto_threshold=veto_thr,
                tier1_head_veto_threshold=head_veto_thr,
                tier1_direct_head_veto_threshold=direct_head_veto_thr,
                false_lib_gate=false_lib_oof[f] if false_lib_oof is not None else None,
                arm_d_rerank=arm_d_final_oof[f],
                pi_d_cal=pi_d_oof[f],
                direct_leader_anchor=direct_anchor_final_oof[f] if direct_anchor_final_oof is not None else None,
                arm_d_emrr_scorer=arm_d_emrr_final_oof[f] if arm_d_emrr_final_oof is not None else None,
                arm_r_consensus=arm_r_cons_oof[f] if arm_r_cons_oof is not None else None,
                tail_calib=tail_calib_oof[f] if tail_calib_oof is not None else None,
                slot_calib=slot_calib_oof[f] if slot_calib_oof is not None else None,
                emrr=emrr_final,
                arm_r_leg=arm_r_oof[f] if arm_r_oof is not None else None,
                extra_judge_reorder=ej_spec,
            )
            for f in DEV
        }
        serving_spec = NeonFusionSpec(
            head=head_cfg,
            vote_config=vote_cfg,
            vote_model=serving_vote,
            duel_weights=SERVING_DUEL,
            tier1_duel_veto_threshold=veto_thr,
            tier1_head_veto_threshold=head_veto_thr,
            tier1_direct_head_veto_threshold=direct_head_veto_thr,
            false_lib_gate=serving_false_lib,
            arm_d_rerank=serving_arm_d_final,
            pi_d_cal=serving_pi_d,
            direct_leader_anchor=serving_direct_anchor_final,
            arm_d_emrr_scorer=serving_arm_d_emrr_final,
            arm_r_consensus=serving_arm_r_cons,
            tail_calib=serving_tail_calib,
            slot_calib=serving_slot_calib,
            emrr=emrr_final,
            arm_r_leg=serving_arm_r,
            extra_judge_reorder=ej_spec,
        )
        if batch >= 13:
            from cli.neon_s117_fitters import upgrade_b12_to_batch

            assert extra_judge_scores is not None
            oof_specs, serving_spec = upgrade_b12_to_batch(
                bundle,
                oof_specs,
                serving_spec,
                batch=batch,
                extra_judge_reorder=ej_spec if ej_spec is not None else _default_extra_judge_s116(),
                extra_judge_scores=extra_judge_scores,
                train_splits=frozenset(TRAIN_SPLITS),
            )
        if batch >= 9:
            x_arm_r_cons_mat = np.vstack(
                [
                    arm_r_cons_features(res, sig, arm_d_signals=d_sigs, spec=serving_spec)
                    for res, sig, d_sigs in zip(results, signals, bundle["arm_d_signals"], strict=True)
                ]
            )

    return {
        "oof_specs": oof_specs,
        "serving_spec": NeonFusionSpec.model_validate_json(serving_spec.model_dump_json()),
        "vote_feature_matrix": x_vote,
        "pi_d_feature_matrix": x_pi,
        "arm_r_feature_matrix": x_arm_r_mat if batch >= 3 else None,
        "false_lib_gate_feature_matrix": x_fl if batch >= 4 else None,
        "arm_r_cons_feature_matrix": x_arm_r_cons_mat if batch >= 9 else None,
    }
