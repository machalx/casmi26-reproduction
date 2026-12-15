"""CASMI screen wide v5 dev60."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd


from iter2_features import _formula_z_and_lead
from iter2_run import g4_gate
from iter4b_wr1_judge import _group_tag, attach_judge_features
from p0b_features import compute_gamma_world_weights, make_mrr_weighted_listwise_fobj
from rel_set_transformer import compute_6_struct_features, pairwise_chem_tensor

from cli.selector_rank_correction import world_weights
from src.candidates.selector_rank_correction import _formula_group_arrays

OUT_DIR = Path("data/scratch/wide_v5")
V4_DIR = Path("data/scratch/wide_v4")

SPEC_ORDER_COLS = (
    "spec_log_place",
    "spec_within_group_log_place",
    "spec_within_formula_log_place",
)

STRUCT_6_COLS = (
    "nbr_spec_weighted_tan",
    "tan_to_spec_leader",
    "max_tan_other_group",
    "same_murcko_spec_lead",
    "cluster_local_fg_margin",
    "cluster_local_judge_margin",
)

EXTRA_GATE_COLS = ("leader_spec_margin_z",)

# Columns strictly banned from TRUE doc-free & raw_sel-free experts (`M2`, `M4`, `M5`)!

# Uncalibrated raw neural scores dropped in `wide-v5` (pure scale-invariant neural blocks!)


def attach_wide_v5_features(
    df: pd.DataFrame,
    fp4_cache: pd.DataFrame,
    pair_cache: dict[tuple[str, str], np.ndarray] | None = None,
) -> pd.DataFrame:
    """Attach `fp4_cd30` judge features + true doc-free `spec_log_place*` + `doc_rank_boost` +
    6 density-invariant structural features + `leader_spec_margin_z` (and populate `pair_cache`)."""
    out = attach_judge_features(df, fp4_cache, "fp4_cd30", secondary_prefix=None)
    n = len(out)

    spec_lp = np.full(n, np.nan, dtype=np.float64)
    spec_wg_lp = np.full(n, np.nan, dtype=np.float64)
    spec_wf_lp = np.full(n, np.nan, dtype=np.float64)
    leader_spec_margin = np.full(n, np.nan, dtype=np.float64)
    struct_alloc = {c: np.full(n, np.nan, dtype=np.float64) for c in STRUCT_6_COLS}

    pl = out["place"].to_numpy()
    sm = out["smiles"].astype(str).to_numpy()
    spec_sel = out["spectral_selector_score"].to_numpy(dtype=np.float64)
    lib_sc = out["library_score"].to_numpy(dtype=np.float64)
    fg2_z = out["fragment_explanation_z"].to_numpy(dtype=np.float64)
    j_net_z = out["j_net_z"].to_numpy(dtype=np.float64)
    penta_z = out["j_penta_agree_z"].to_numpy(dtype=np.float64)
    gtags = _group_tag(out)
    gcols = [c for c in ("panel", "split", "molecule_id") if c in out.columns]

    for key, idx in out.groupby(gcols, sort=False).indices.items():
        r = idx[pl[idx] > 0]
        k = len(r)
        if not k:
            continue
        sp, mid = str(key[-2]), str(key[-1])
        sm_r = sm[r].tolist()
        tags_r = [gtags[i] for i in r]
        fg = _formula_group_arrays(sm_r)

        # 1) Strictly doc-free, permutation-invariant, positive-affine-invariant `spec_log_place*`
        sv = spec_sel[r]
        order = sorted(
            range(k),
            key=lambda i: (
                0 if math.isfinite(float(sv[i])) else 1,
                -float(sv[i]) if math.isfinite(float(sv[i])) else 0.0,
                sm_r[i],
            ),
        )
        rank_pos = np.empty(k, dtype=np.int64)
        for pos, i in enumerate(order):
            rank_pos[i] = pos
        spec_lp[r] = np.log(rank_pos.astype(np.float64) + 1.0)

        by_g: dict[int, list[int]] = {}
        pub_r = out["pubchem"].to_numpy()[r] > 0.5
        wr_r = out["written"].to_numpy()[r] > 0.5
        ed_r = out["edits"].to_numpy()[r] > 0.5
        for i in range(k):
            # Exact 4-bucket `_group_primary` matching `wide_v5_features.py:_spec_order_places`!
            pg = 0 if pub_r[i] else (1 if wr_r[i] else (2 if ed_r[i] else 3))
            by_g.setdefault(pg, []).append(i)
        for members in by_g.values():
            members.sort(key=lambda i: int(rank_pos[i]))
            for pos, i in enumerate(members):
                spec_wg_lp[r[i]] = math.log(pos + 1.0)

        for grp_pos in fg:
            members = sorted(grp_pos.tolist(), key=lambda i: int(rank_pos[i]))
            for pos, i in enumerate(members):
                spec_wf_lp[r[i]] = math.log(pos + 1.0)

        lv = np.nan_to_num(lib_sc[r], nan=-1.0)
        pv = penta_z[r]
        if float(lv.max()) > 0.0 and np.isfinite(pv).sum() >= 2:
            # Canonical tie-break on library leader
            l_order = sorted(range(k), key=lambda i: (-float(lv[i]), sm_r[i]))
            li = l_order[0]
            if np.isfinite(pv[li]):
                others = [pv[j] for j in range(k) if j != li and np.isfinite(pv[j])]
                if others:
                    leader_spec_margin[r] = float(pv[li] - max(others))
                else:
                    leader_spec_margin[r] = 0.0
            else:
                leader_spec_margin[r] = 0.0
        else:
            leader_spec_margin[r] = 0.0

        # 3) 4-channel pairwise chem tensor + 6 density-invariant structural features
        pair, tan, murckos = pairwise_chem_tensor(sm_r, tags_r)
        if pair_cache is not None:
            pair_cache[(sp, mid)] = pair
        sf = compute_6_struct_features(tan, murckos, tags_r, pv, fg2_z[r], j_net_z[r])
        for c, arr in sf.items():
            struct_alloc[c][r] = arr

    out["spec_log_place"] = spec_lp
    out["spec_within_group_log_place"] = spec_wg_lp
    out["spec_within_formula_log_place"] = spec_wf_lp
    out["doc_rank_boost"] = spec_lp - out["log_place"].to_numpy(dtype=np.float64)
    out["leader_spec_margin_z"] = leader_spec_margin
    for c, arr in struct_alloc.items():
        out[c] = arr
    return out


def _apply_calibrated_doc_dropout(
    df: pd.DataFrame,
    grp_sizes: np.ndarray,
    seed: int,
    *,
    p_mol: float = 0.30,
    p_true: float = 0.18,
    p_decoy: float = 0.10,
) -> pd.DataFrame:
    """Calibrated True-Only + Mol Doc Dropout with exact recomputation of `doc_z` & `d_spread`-normalized `doc_fl`."""
    if p_mol <= 0.0 and p_true <= 0.0 and p_decoy <= 0.0:
        return df
    out = df.copy()
    rng = np.random.default_rng(700 + seed)
    doc = out["documentation"].to_numpy(dtype=np.float64).copy()
    dz = out["documentation_z"].to_numpy(dtype=np.float64).copy()
    dfl = out["documentation_formula_lead"].to_numpy(dtype=np.float64).copy()
    lbl = out["label"].to_numpy()
    sm = out["smiles"].astype(str).to_numpy()

    starts = np.cumsum(np.concatenate(([0], grp_sizes[:-1]))) if len(grp_sizes) else np.empty(0, dtype=np.int64)
    for lo, sz in zip(starts, grp_sizes, strict=True):
        hi = int(lo + sz)
        if rng.random() < p_mol:
            doc[lo:hi] = 0.0
            dz[lo:hi] = 0.0
            dfl[lo:hi] = 0.0
            continue
        changed = False
        for i in range(int(lo), hi):
            if doc[i] == 0.0:
                continue
            p = p_true if lbl[i] > 0 else p_decoy
            if rng.random() < p:
                doc[i] = 0.0
                changed = True
        if changed:
            v = doc[lo:hi]
            sd = float(v.std())
            dz[lo:hi] = (v - float(v.mean())) / sd if sd > 1e-12 else 0.0
            fg = _formula_group_arrays(sm[lo:hi].tolist())
            _, fl = _formula_z_and_lead(v, fg)
            dfl[lo:hi] = fl / sd if sd > 1e-12 else 0.0

    out["documentation"] = doc
    out["documentation_z"] = dz
    out["documentation_formula_lead"] = dfl
    return out


def train_lgb_py_qbag(
    train: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    objective: str,  # "listwise", "lambdarank", "binary"
    anchor: str,  # "neg_log_place", "neg_spec_log_place", "none"
    gamma: float = 0.35,
    ref_weight: float = 1.0,
    cal_weight: float = 1.0,
    doc_dropout_cfg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    top_weight: float = 0.0,
    lambda_l2: float = 20.0,
    num_leaves: int = 15,
    min_data_in_leaf: int = 75,
    rounds: int = 360,
    bag: int = 5,
) -> tuple[lgb.Booster, ...]:
    """Train bagged LightGBM using **Python whole-query bagging** (ZERO LightGBM 4.7.0 `bagging_by_query=True` bug!)."""
    real = train[train.place > 0].reset_index(drop=True)
    key_cols = ["panel", "split", "molecule_id"]

    if objective == "binary":
        df_use = real
        w_row = np.asarray(world_weights(train, df_use, cal_weight=cal_weight), dtype=np.float64)
        if ref_weight != 1.0:
            sc = np.where(df_use["world"].to_numpy() == "references", w_row * ref_weight, w_row)
            w_row = sc * (w_row.sum() / max(sc.sum(), 1e-12))
        grp_sizes_all = df_use.groupby(key_cols, sort=False).size().to_numpy(dtype=np.int64)
        offsets_all = np.cumsum(np.concatenate(([0], grp_sizes_all[:-1])))
        grp_w_all = w_row[offsets_all]
    else:
        # Filter ghost/all-zero AND all-positive queries AFTER aligning world weights!
        lbl_sum = real.groupby(key_cols, sort=False)["label"].transform("sum").to_numpy()
        grp_cnt = real.groupby(key_cols, sort=False)["label"].transform("size").to_numpy()
        active_mask = (lbl_sum > 0.0) & (lbl_sum < grp_cnt)
        df_use = real.loc[active_mask].reset_index(drop=True)
        grp_sizes_all = df_use.groupby(key_cols, sort=False).size().to_numpy(dtype=np.int64)
        offsets_all = np.cumsum(np.concatenate(([0], grp_sizes_all[:-1])))
        grp_w_all = np.asarray(
            compute_gamma_world_weights(train, df_use, cal_weight=cal_weight, gamma=gamma), dtype=np.float64
        )
        if ref_weight != 1.0:
            gw = df_use.groupby(key_cols, sort=False)["world"].first().to_numpy()
            sc = np.where(gw == "references", grp_w_all * ref_weight, grp_w_all)
            grp_w_all = sc * (grp_w_all.sum() / max(sc.sum(), 1e-12))

    n_q = len(grp_sizes_all)
    n_keep = max(1, round(0.8 * n_q))
    has_doc = "documentation" in columns and any(x > 0.0 for x in doc_dropout_cfg)

    boosters: list[lgb.Booster] = []
    for seed in range(bag):
        # Deterministic Python whole-query 80% bag (NO LightGBM C++ bagging_by_query!)
        rng = np.random.default_rng(1300 + seed)
        kept_q = np.sort(rng.choice(n_q, size=n_keep, replace=False))
        row_idx = np.concatenate(
            [np.arange(offsets_all[q], offsets_all[q] + grp_sizes_all[q], dtype=np.int64) for q in kept_q]
        )
        sub = df_use.iloc[row_idx].reset_index(drop=True)
        sub_sizes = grp_sizes_all[kept_q]
        sub_gw = grp_w_all[kept_q]
        if has_doc:
            sub = _apply_calibrated_doc_dropout(
                sub,
                sub_sizes,
                seed,
                p_mol=doc_dropout_cfg[0],
                p_true=doc_dropout_cfg[1],
                p_decoy=doc_dropout_cfg[2],
            )

        if anchor == "neg_log_place":
            init_s = -sub["log_place"].to_numpy(dtype=np.float64)
        elif anchor == "neg_spec_log_place":
            init_s = -sub["spec_log_place"].to_numpy(dtype=np.float64)
        else:
            init_s = None

        x_sub = sub[list(columns)]
        params: dict[str, Any] = {
            "learning_rate": 0.03,
            "num_leaves": num_leaves,
            "min_data_in_leaf": min_data_in_leaf,
            "lambda_l2": lambda_l2,
            "feature_fraction": 0.75,
            "feature_fraction_seed": seed + 17,
            "bagging_fraction": 1.0,  # Whole-query bagging already performed in Python!
            "bagging_freq": 0,
            "num_threads": 4,
            "force_col_wise": True,
            "deterministic": True,
            "verbosity": -1,
            "seed": seed,
        }
        if objective == "listwise":
            fobj = make_mrr_weighted_listwise_fobj(sub_sizes, sub_gw, top_weight=top_weight)
            ds = lgb.Dataset(x_sub, label=sub["label"].to_numpy(dtype=np.float32), init_score=init_s)
            params["objective"] = fobj
        elif objective == "lambdarank":
            rw = np.repeat(sub_gw, sub_sizes)
            ds = lgb.Dataset(
                x_sub,
                label=(sub["label"].to_numpy() > 0).astype(np.int32),
                group=sub_sizes,
                weight=rw,
                init_score=init_s,
            )
            params.update(
                {
                    "objective": "lambdarank",
                    "metric": "ndcg",
                    "eval_at": [1, 5, 25],
                    "lambdarank_truncation_level": 25,
                    "lambdarank_norm": True,
                    "label_gain": [0.0, 1.0],
                }
            )
        elif objective == "binary":
            rw = np.repeat(sub_gw, sub_sizes)
            ds = lgb.Dataset(x_sub, label=sub["label"].to_numpy(dtype=np.float32), weight=rw, init_score=init_s)
            params["objective"] = "binary"
        else:
            raise ValueError(objective)
        boosters.append(lgb.train(params, ds, num_boost_round=rounds))
    return tuple(boosters)


def spectral_corroborated_gate(
    df: pd.DataFrame,
    *,
    lib_lo: float = 0.65,
    lib_hi: float = 0.85,
    spec_floor: float = 0.25,
) -> np.ndarray:
    """Spectral-corroborated 2-regime gate `g = g_rr * g_lib * g_spec` curing S106's 17-22% isomer-decoy misfire."""
    g_rr = g4_gate(df)
    max_lib = np.nan_to_num(df["slate_max_lib"].to_numpy(dtype=np.float64), nan=0.0)
    g_lib = np.clip((max_lib - lib_lo) / max(lib_hi - lib_lo, 1e-9), 0.0, 1.0)
    lsm = np.nan_to_num(df["leader_spec_margin_z"].to_numpy(dtype=np.float64), nan=0.0)
    g_spec = np.clip((lsm + 0.5) / 1.5, spec_floor, 1.0)
    return g_rr * g_lib * g_spec
