from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize

from src.candidates.neon_fusion import (
    ARM_D_LR_54_MR_COLUMNS,
    ARM_D_LR_56_MR_COLUMNS,
    ARM_D_SM_J3_59_COLUMNS,
    ARM_R_R1_MH_J3_2_COLUMNS,
    TAIL_CALIB_J3_4_COLUMNS,
    ArmDJ3ResidualSpec,
    ExtraJudgeReorderSpec,
    LinearModelSpec,
    NeonFusionRuntime,
    NeonFusionSpec,
    SlotCalibJ3ResidualSpec,
    SlotCalibJ3SubModelSpec,
    TailCalibJ3Spec,
    _aggregate_judge_z,
    _extract_emrr_j3_arrays,
    _extract_r1_mh_j3_features,
    _finite,
    _lookup_extra_judge_net,
    _mol_z_scores,
    _prepare_emrr_state,
    _resolve_candidate_smiles,
    _zscore_finite,
    extract_arm_d_emrr_features,
    extract_arm_d_j3_features,
    extract_arm_r_consensus_features,
    extract_arm_r_j3_fmass,
    extract_slot_arm_r_v3_features,
    extract_slot_calib_features,
    extract_tail_calib_j3_features,
    extract_union_orth_disc,
    score_arm_r_consensus,
    score_slot_calib,
)

DEV: tuple[int, ...] = (0, 1, 2)
B14_J3_RESID_COLUMNS: tuple[str, ...] = ("wf_f_ex_s", "wf_spec7_j3", "d_cl80_m_j3v2")


def _ck_dedup_weights(cks: np.ndarray) -> np.ndarray:
    """Inverse-frequency weights per connectivity key (matching `cli.neon_astra_replay._ck_dedup_weights`)."""
    vals, inv, cnts = np.unique(cks, return_inverse=True, return_counts=True)
    del vals
    return 1.0 / cnts[inv].astype(np.float64)


def _assert_ck_hygiene(
    tr_cks: set[str],
    eval_cks: set[str],
    held_cks: set[str] | None,
    *,
    label: str,
) -> None:
    if tr_cks & eval_cks:
        raise ValueError(f"HYGIENE VIOLATION ({label}): training connectivity key overlaps is_eval_only")
    if held_cks is not None and (tr_cks & held_cks):
        raise ValueError(f"HYGIENE VIOLATION ({label}): training connectivity key overlaps held fold")


def _fit_pl_linear_spec(
    x_list: list[np.ndarray],
    pos_list: list[int],
    cks: list[str],
    *,
    l2: float = 0.20,
    clip_z: float = 8.0,
) -> tuple[LinearModelSpec, np.ndarray, np.ndarray, np.ndarray]:
    """Fit standardized CK-dedup L2 Plackett-Luce linear model."""
    w_all = _ck_dedup_weights(np.asarray(cks))
    w_n = w_all / max(float(w_all.sum()), 1e-12)
    x_st = np.vstack(x_list)
    mu = np.where(np.isfinite(m := np.nanmean(x_st, axis=0)), m, 0.0)
    sd = np.where((s := np.std(np.where(np.isfinite(x_st), x_st, mu), axis=0)) > 1e-8, s, 1.0)
    q_mats = [np.clip((np.where(np.isfinite(xq), xq, mu) - mu) / sd, -clip_z, clip_z) for xq in x_list]
    n_c = x_st.shape[1]

    def _obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        loss = 0.5 * l2 * float(np.dot(w, w))
        g = l2 * w
        for xq, pos, wqi in zip(q_mats, pos_list, w_n, strict=True):
            sc = xq @ w
            sc = sc - float(np.max(sc))
            ex = np.exp(sc)
            se = float(np.sum(ex))
            p = ex / se
            loss -= wqi * (float(sc[pos]) - math.log(se))
            g += wqi * (p @ xq - xq[pos])
        return loss, g

    w_opt = minimize(_obj, np.zeros(n_c, dtype=np.float64), jac=True, method="L-BFGS-B").x
    spec = LinearModelSpec(
        center=tuple(float(v) for v in mu),
        scale=tuple(float(v) for v in sd),
        coefficients=tuple(float(v) for v in w_opt),
        intercept=0.0,
    )
    return spec, mu, sd, w_opt


def _fit_arm_d_j3_residual_spec(
    tr_d2: list[dict[str, Any]],
    base_z_by_qi: Mapping[int, np.ndarray],
    *,
    resid_cols: tuple[str, ...] = B14_J3_RESID_COLUMNS,
    l2: float = 0.15,
    clip_z: float = 8.0,
) -> ArmDJ3ResidualSpec:
    """Fit non-negative 3-judge `D2+` Residual-PL on inner-OOF base scores."""
    w_d2 = _ck_dedup_weights(np.asarray([q["ck"] for q in tr_d2]))
    w_n = w_d2 / max(float(w_d2.sum()), 1e-12)
    xr_list: list[np.ndarray] = []
    br_list: list[np.ndarray] = []
    pr_list: list[int] = []
    for q in tr_d2:
        comb = 0.5 * q["d_feat"]["sd_z"] + 0.5 * base_z_by_qi[q["qi"]]
        xr_list.append(np.column_stack([q["j3_feat"][c][1:] for c in resid_cols]))
        br_list.append(comb[1:])
        pr_list.append(int(q["pos"]) - 1)
    x_st = np.vstack(xr_list)
    mu_r = np.where(np.isfinite(mr := np.nanmean(x_st, axis=0)), mr, 0.0)
    sd_r = np.where((sr := np.std(np.where(np.isfinite(x_st), x_st, mu_r), axis=0)) > 1e-8, sr, 1.0)
    qm = [np.clip((np.where(np.isfinite(xq), xq, mu_r) - mu_r) / sd_r, -clip_z, clip_z) for xq in xr_list]
    dr = len(resid_cols)

    def _lgr(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, w = float(params[0]), params[1:]
        loss = 0.5 * l2 * float(np.dot(w, w))
        gw, ga = l2 * w, 0.0
        for xq, bq, pos, wqi in zip(qm, br_list, pr_list, w_n, strict=True):
            sc = a * bq + xq @ w
            sc = sc - float(np.max(sc))
            ex = np.exp(sc)
            se = float(np.sum(ex))
            p = ex / se
            loss -= wqi * (float(sc[pos]) - math.log(se))
            gw += wqi * (p @ xq - xq[pos])
            ga += wqi * (float(p @ bq) - float(bq[pos]))
        return loss, np.concatenate(([ga], gw))

    init = np.zeros(dr + 1, dtype=np.float64)
    init[0] = 2.0
    res_r = minimize(_lgr, init, jac=True, method="L-BFGS-B", bounds=[(0.1, 10.0)] + [(0.0, 5.0)] * dr)
    return ArmDJ3ResidualSpec(
        columns=resid_cols,
        base_scale=float(res_r.x[0]),
        model=LinearModelSpec(
            center=tuple(float(v) for v in mu_r),
            scale=tuple(float(v) for v in sd_r),
            coefficients=tuple(float(v) for v in res_r.x[1:]),
            intercept=0.0,
        ),
        cl_tan_threshold=0.80,
        clip_z=clip_z,
        mode2_min_dcomb=0.25,
        mode2_min_dsc_j3=0.15,
        mode2_min_dwf_min_ex=0.05,
    )


def _apply_b13_upgrades(sp: NeonFusionSpec, *, ej_base: ExtraJudgeReorderSpec) -> NeonFusionSpec:
    """Apply Batch 13 structural upgrades (`[B13-1..5]`) to a B12+J3 `NeonFusionSpec`."""
    ej = ej_base.model_copy(
        update={
            "r1_guard_min_ds_r": -0.80,
            "r1_guard_min_dfg": -0.12,
            "r1_c1_lam": 0.40,
            "nonmh_w_min": 0.15,
            "nonmh_w_rtr": 0.30,
        }
    )
    assert sp.arm_d_rerank is not None and sp.direct_leader_anchor is not None
    wad = sp.arm_d_rerank.model_copy(
        update={
            "j3_dual_over_single_min_wad": 0.65,
            "j3_dual_over_single_min_b11": 0.30,
            "j3_dual_over_single_min_ez": 0.20,
        }
    )
    anc = sp.direct_leader_anchor.model_copy(
        update={
            "vote_j3_min_vmean": 0.46,
            "vote_j3_min_dd_net": 2.0,
            "vote_j3_min_dr_net": 1.0,
            "vote_j3_require_dd_gt_df": True,
            "vote_j3_require_mh": True,
            "vote_j3_max_r0_lib": 0.30,
            "vote_j3_max_g": 0.50,
            "direct_j3_enable": True,
            "direct_j3_require_dd_gt_df": False,
        }
    )
    return sp.model_copy(update={"extra_judge_reorder": ej, "arm_d_rerank": wad, "direct_leader_anchor": anc})


def _fit_b16_1_r1_mh_j3_models(
    bundle: Mapping[str, Any],
    specs_oof: Mapping[int, NeonFusionSpec],
    ej_scores: Sequence[Mapping[str, Mapping[str, tuple[float, float]]]],
    train_splits: frozenset[str],
) -> tuple[dict[int, LinearModelSpec], LinearModelSpec]:
    """Fit `[B16-1]` MH-only 2f non-negative PL R1 residual (`r_cl80_m_j3`, `wf_f_ex_s`) OOF + serving."""
    df = bundle["df"]
    folds = df["panel_fold"].to_numpy()
    is_ev = df["is_eval_only"].to_numpy()
    splits = df["split"].to_numpy()
    has_mh = df["has_mh"].to_numpy().astype(bool)
    true_cks = df["true_ck"].to_numpy()
    eval_cks = set(true_cks[is_ev])

    fit_items: list[tuple[int, int, str, int, np.ndarray, np.ndarray]] = []
    fps_cache: dict[str, Any] = {}
    for i, (res, sig, ad_sig, ej) in enumerate(
        zip(bundle["results"], bundle["signals"], bundle["arm_d_signals"], ej_scores, strict=True)
    ):
        if bool(is_ev[i]) or str(splits[i]) not in train_splits or not bool(has_mh[i]):
            continue
        f = int(folds[i])
        sp = specs_oof[f]
        ejs = sp.extra_judge_reorder
        assert ejs is not None
        u = res.union
        n_r = len(u.arm_r)
        if n_r < 2 or len(res.s_r) != n_r or not bool(np.all(np.isfinite(res.s_r))):
            continue
        if not (float(res.max_lib) < ejs.max_lib_arm_r and float(res.g_v5) < ejs.max_g_v5_arm_r):
            continue
        r0 = u.arm_r[0]
        r0_sig = sig.get(r0.smiles)
        r0_lib = _finite(r0_sig.library_score) if r0_sig is not None else _finite(r0.library_score)
        if not ((r0_lib if math.isfinite(r0_lib) else 0.0) < ejs.max_r0_lib_arm_r):
            continue
        tck = str(true_cks[i])
        r_keys = u.connectivity_keys[:n_r]
        if tck not in r_keys:
            continue
        ans_j = r_keys.index(tck)
        if ans_j >= 10:
            continue
        r_sigs = [sig.get(c.smiles) for c in u.arm_r]
        s_r_arr = np.asarray(res.s_r, dtype=np.float64)
        dz = _zscore_finite(
            [_lookup_extra_judge_net(ej["disc"], c, s) for c, s in zip(u.arm_r, r_sigs, strict=True)]
        )
        rz = _zscore_finite(
            [_lookup_extra_judge_net(ej["rtr10"], c, s) for c, s in zip(u.arm_r, r_sigs, strict=True)]
        )
        fp4_z = _zscore_finite([_finite(s.dec_net) if s is not None else math.nan for s in r_sigs])
        delta_r = _aggregate_judge_z([dz, rz], fp4_z, ejs.arm_r_agg)
        r_smis = [_resolve_candidate_smiles(c, is_arm_r=True, signals=sig, arm_d_signals=ad_sig) for c in u.arm_r]
        arm_d = u.arm_d
        if (
            sp.arm_r_consensus is not None
            and len(arm_d) >= 1
            and len(res.s_d) == len(arm_d)
            and bool(np.all(np.isfinite(res.s_d)))
        ):
            d_smis = [
                _resolve_candidate_smiles(c, is_arm_r=False, signals=sig, arm_d_signals=ad_sig) for c in arm_d
            ]
            c1_sc = score_arm_r_consensus(
                extract_arm_r_consensus_features(
                    r_smis,
                    s_r_arr,
                    d_smis,
                    np.asarray(res.s_d, dtype=np.float64),
                    np.asarray([bool(c.is_cbw_echo) for c in arm_d], dtype=bool),
                    fps_cache=fps_cache,
                    top_d_k=sp.arm_r_consensus.top_d_k,
                    tau_r_w=sp.arm_r_consensus.tau_r_w,
                    tau_d_w=sp.arm_r_consensus.tau_d_w,
                ),
                sp.arm_r_consensus,
            )
        else:
            c1_sc = np.zeros(n_r, dtype=np.float64)
        b15_sn = s_r_arr + ejs.alpha_arm_r * delta_r + float(ejs.r1_c1_lam or 0.0) * c1_sc
        x_r1 = _extract_r1_mh_j3_features(u.arm_r, r_sigs, r_smis, ej, dz, rz, fp4_z, fps_cache=fps_cache)
        k = min(10, n_r)
        fit_items.append((i, f, tck, ans_j, b15_sn[:k], x_r1[:k]))

    def _fit_sub(tr_it: list[tuple[int, int, str, int, np.ndarray, np.ndarray]]) -> LinearModelSpec:
        x_cat = np.vstack([x[5] for x in tr_it])
        mu = x_cat.mean(axis=0)
        sd = np.maximum(x_cat.std(axis=0), 1e-6)
        qd = [(np.clip((x[5] - mu) / sd, -5.0, 5.0), x[4], x[3]) for x in tr_it]
        n_q_tr = float(len(qd))

        def _lg(w: np.ndarray) -> tuple[float, np.ndarray]:
            nll = 0.0
            g = np.zeros(2, dtype=np.float64)
            for xk, b, y in qd:
                s = b + xk @ w
                sm = s - float(np.max(s))
                ex = np.exp(sm)
                se = float(np.sum(ex))
                p = ex / se
                nll -= float(sm[y] - math.log(se))
                pm = p.copy()
                pm[y] -= 1.0
                g += xk.T @ pm
            return nll / n_q_tr + 0.5 * 1.0 * float(w @ w), g / n_q_tr + 1.0 * w

        w_opt = minimize(_lg, np.zeros(2, dtype=np.float64), jac=True, method="L-BFGS-B", bounds=[(0.0, 3.0)] * 2).x
        return LinearModelSpec(
            center=tuple(float(v) for v in mu),
            scale=tuple(float(v) for v in sd),
            coefficients=tuple(float(v) for v in w_opt),
            intercept=0.0,
        )

    oof_models: dict[int, LinearModelSpec] = {}
    for f in DEV:
        tr_it = [x for x in fit_items if x[1] != f]
        _assert_ck_hygiene({x[2] for x in tr_it}, eval_cks, set(true_cks[folds == f]), label=f"B16-1-fold{f}")
        oof_models[f] = _fit_sub(tr_it)
    _assert_ck_hygiene({x[2] for x in fit_items}, eval_cks, None, label="B16-1-serving")
    srv_model = _fit_sub(fit_items)
    return oof_models, srv_model


def upgrade_b12_to_batch(
    bundle: Mapping[str, Any],
    b12_oof_specs: Mapping[int, NeonFusionSpec],
    b12_serving_spec: NeonFusionSpec,
    *,
    batch: int,
    extra_judge_reorder: ExtraJudgeReorderSpec,
    extra_judge_scores: Sequence[Mapping[str, Mapping[str, tuple[float, float]]]],
    train_splits: frozenset[str],
) -> tuple[dict[int, NeonFusionSpec], NeonFusionSpec]:
    """Upgrade B12 OOF + serving specs through Batches 13..18 with strict OOF & zero-overlap hygiene."""
    if batch < 13 or batch > 18:
        raise ValueError(f"upgrade_b12_to_batch expects 13 <= batch <= 18, got {batch}")

    df = bundle["df"]
    folds = df["panel_fold"].to_numpy()
    is_ev = df["is_eval_only"].to_numpy()
    splits = df["split"].to_numpy()
    true_cks = df["true_ck"].to_numpy()
    has_mh_arr = df["has_mh"].to_numpy().astype(bool)
    eval_cks = set(true_cks[is_ev])

    # -------------------------------------------------------------------------
    # Batch 13 (`[B13-1..5]`): Structural R1/D1 3-judge upgrades (zero new fitted parameters).
    # -------------------------------------------------------------------------
    oof_specs: dict[int, NeonFusionSpec] = {
        f: _apply_b13_upgrades(b12_oof_specs[f], ej_base=extra_judge_reorder) for f in DEV
    }
    serving_spec = _apply_b13_upgrades(b12_serving_spec, ej_base=extra_judge_reorder)
    if batch == 13:
        return oof_specs, serving_spec

    # -------------------------------------------------------------------------
    # Apply upstream pre-EMRR structural settings (`B14-1` alpha_arm_d=0, `B15-1` max_r0_lib=0.30,
    # `B16-1..5` R1/D1 upgrades) BEFORE fitting downstream Arm-D and EMRR models so train & serving match.
    # -------------------------------------------------------------------------
    ej_upd_pre: dict[str, Any] = {"alpha_arm_d": 0.0, "permute_s_d": True}
    if batch >= 15:
        ej_upd_pre["max_r0_lib_arm_r"] = 0.30
    if batch >= 16:
        ej_upd_pre.update(
            {
                "r1_unlock_max_g_cal": 0.06,
                "r1_unlock_max_r0_lib": 0.05,
                "r1_unlock_min_ds_r": -0.30,
                "r1_unlock_min_dfg": -0.05,
                "r1_unlock_min_ez": 0.50,
            }
        )
    oof_specs = {
        f: sp.model_copy(update={"extra_judge_reorder": sp.extra_judge_reorder.model_copy(update=ej_upd_pre)})
        for f, sp in oof_specs.items()
    }
    assert serving_spec.extra_judge_reorder is not None
    serving_spec = serving_spec.model_copy(
        update={"extra_judge_reorder": serving_spec.extra_judge_reorder.model_copy(update=ej_upd_pre)}
    )

    if batch >= 16:
        b16_1_oof, b16_1_srv = _fit_b16_1_r1_mh_j3_models(bundle, oof_specs, extra_judge_scores, train_splits)
        for f in DEV:
            sp = oof_specs[f]
            assert (
                sp.extra_judge_reorder is not None
                and sp.direct_leader_anchor is not None
                and sp.arm_d_rerank is not None
            )
            oof_specs[f] = sp.model_copy(
                update={
                    "extra_judge_reorder": sp.extra_judge_reorder.model_copy(
                        update={"r1_mh_j3_columns": ARM_R_R1_MH_J3_2_COLUMNS, "r1_mh_j3_model": b16_1_oof[f]}
                    ),
                    "direct_leader_anchor": sp.direct_leader_anchor.model_copy(
                        update={
                            "vote_j3_max_r_falsify_nats": -2.0,
                            "vote_j3_nonmh_min_dr_net": 3.0,
                            "vote_j3_nonmh_min_dr_spec": 3.0,
                            "vote_j3_nonmh_min_vmean": 0.25,
                            "anchor_apply_post_platt": True,
                        }
                    ),
                    "arm_d_rerank": sp.arm_d_rerank.model_copy(update={"j3_single_over_single_enable": True}),
                }
            )
        assert (
            serving_spec.extra_judge_reorder is not None
            and serving_spec.direct_leader_anchor is not None
            and serving_spec.arm_d_rerank is not None
        )
        serving_spec = serving_spec.model_copy(
            update={
                "extra_judge_reorder": serving_spec.extra_judge_reorder.model_copy(
                    update={"r1_mh_j3_columns": ARM_R_R1_MH_J3_2_COLUMNS, "r1_mh_j3_model": b16_1_srv}
                ),
                "direct_leader_anchor": serving_spec.direct_leader_anchor.model_copy(
                    update={
                        "vote_j3_max_r_falsify_nats": -2.0,
                        "vote_j3_nonmh_min_dr_net": 3.0,
                        "vote_j3_nonmh_min_dr_spec": 3.0,
                        "vote_j3_nonmh_min_vmean": 0.25,
                        "anchor_apply_post_platt": True,
                    }
                ),
                "arm_d_rerank": serving_spec.arm_d_rerank.model_copy(update={"j3_single_over_single_enable": True}),
            }
        )

    # -------------------------------------------------------------------------
    # Batch 14 (`[B14-1..5]`) & Batch 17 (`[B17-1..5]`): Arm-D `LR54`/`LR56`, inner-OOF `ArmDJ3ResidualSpec`,
    # `sm_j3_linear_model` (`59f`, `blend=0.50`), Zipf & Two-Tier Arm-D `Morgan2Div`.
    # -------------------------------------------------------------------------
    # Note: WAD-SS (`B16-4`) depends on `j3_residual`, so extract Arm-D training features with
    # `j3_single_over_single_enable=False` on pre-EMRR states (avoids circularity cleanly).
    rts_pre_armd = {
        f: NeonFusionRuntime(
            oof_specs[f].model_copy(
                update={
                    "arm_d_rerank": oof_specs[f].arm_d_rerank.model_copy(
                        update={"j3_single_over_single_enable": False}
                    )
                }
            )
        )
        for f in DEV
    }
    train_pool_d: list[dict[str, Any]] = []
    for qi, (res, sel, sig, d_sigs, ej) in enumerate(
        zip(
            bundle["results"],
            bundle["selectors"],
            bundle["signals"],
            bundle["arm_d_signals"],
            extra_judge_scores,
            strict=True,
        )
    ):
        if bool(is_ev[qi]) or str(splits[qi]) not in train_splits:
            continue
        f_q = int(folds[qi])
        pre_res, _ = rts_pre_armd[f_q].apply_pre_emrr(
            res, sig, sel, arm_d_signals=d_sigs, extra_judge_scores=ej, has_mh=bool(has_mh_arr[qi])
        )
        union = pre_res.union
        if not union.arm_r or len(union.arm_d) < 2:
            continue
        d_keys = union.connectivity_keys[len(union.arm_r) :]
        tck = str(true_cks[qi])
        if tck not in d_keys:
            continue
        pos = d_keys.index(tck)
        d_feat = extract_arm_d_emrr_features(pre_res, d_sigs, include_murcko=True)
        j3_feat = extract_arm_d_j3_features(pre_res, d_sigs, d_feat, ej, cl_tan_thresholds=(0.80,))
        assert j3_feat is not None
        train_pool_d.append(
            {"qi": qi, "pos": pos, "fold": f_q, "ck": tck, "n_d": len(d_keys), "d_feat": d_feat, "j3_feat": j3_feat}
        )

    ord_cols = ARM_D_LR_56_MR_COLUMNS if batch >= 17 else ARM_D_LR_54_MR_COLUMNS
    outer_oof_ord_z: dict[int, np.ndarray] = {}

    emrr_upd: dict[str, Any] = {"d_zipf_eps": 0.04, "d_zipf_gamma": 2.0}
    if batch >= 17:
        emrr_upd.update(
            {
                "d_zipf_min_pi": 0.08,
                "d_zipf_gamma": 2.2,
                "diversity_alpha_d": 0.50,
                "diversity_tanimoto_threshold_d2": 0.90,
                "diversity_alpha_d2": 0.80,
            }
        )

    for fold in DEV:
        tr_all = [q for q in train_pool_d if q["fold"] != fold]
        va_all = [q for q in train_pool_d if q["fold"] == fold]
        tr_cks = {q["ck"] for q in tr_all}
        _assert_ck_hygiene(tr_cks, eval_cks, set(true_cks[folds == fold]), label=f"ArmD-B14/17-fold{fold}")

        ord_spec, mu_o, sd_o, w_o = _fit_pl_linear_spec(
            [np.column_stack([q["d_feat"][c] for c in ord_cols]) for q in tr_all],
            [int(q["pos"]) for q in tr_all],
            [q["ck"] for q in tr_all],
            l2=0.20,
            clip_z=8.0,
        )
        # Store strictly OOF outer predictions for serving's `ArmDJ3ResidualSpec`!
        for q in va_all:
            xq_v = np.column_stack([q["d_feat"][c] for c in ord_cols])
            xv_std = np.clip((np.where(np.isfinite(xq_v), xq_v, mu_o) - mu_o) / sd_o, -8.0, 8.0)
            outer_oof_ord_z[q["qi"]] = _mol_z_scores(xv_std @ w_o)

        # 3-fold inner group-OOF `ord_cols` by connectivity key for outer-fold `ArmDJ3ResidualSpec`.
        ck_to_inner = {ck: (idx % 3) for idx, ck in enumerate(sorted(tr_cks))}
        inner_z: dict[int, np.ndarray] = {}
        for infold in DEV:
            sub_tr = [q for q in tr_all if ck_to_inner[q["ck"]] != infold]
            sub_va = [q for q in tr_all if ck_to_inner[q["ck"]] == infold]
            _, mu_s, sd_s, w_s = _fit_pl_linear_spec(
                [np.column_stack([q["d_feat"][c] for c in ord_cols]) for q in sub_tr],
                [int(q["pos"]) for q in sub_tr],
                [q["ck"] for q in sub_tr],
                l2=0.20,
                clip_z=8.0,
            )
            for q in sub_va:
                xq_v = np.column_stack([q["d_feat"][c] for c in ord_cols])
                xv_std = np.clip((np.where(np.isfinite(xq_v), xq_v, mu_s) - mu_s) / sd_s, -8.0, 8.0)
                inner_z[q["qi"]] = _mol_z_scores(xv_std @ w_s)

        tr_d2 = [q for q in tr_all if q["pos"] >= 1 and q["n_d"] >= 3]
        j3_spec = _fit_arm_d_j3_residual_spec(tr_d2, inner_z)

        sp = oof_specs[fold]
        assert sp.arm_d_emrr_scorer is not None and sp.emrr is not None
        ad_upd: dict[str, Any] = {
            "ord_lr_columns": ord_cols,
            "ord_linear_model": ord_spec,
            "j3_residual": j3_spec,
        }
        if batch >= 17:
            sm_j3_spec, _, _, _ = _fit_pl_linear_spec(
                [
                    np.column_stack(
                        [q["j3_feat"][c] if c in q["j3_feat"] else q["d_feat"][c] for c in ARM_D_SM_J3_59_COLUMNS]
                    )
                    for q in tr_all
                ],
                [int(q["pos"]) for q in tr_all],
                [q["ck"] for q in tr_all],
                l2=0.20,
                clip_z=8.0,
            )
            ad_upd.update(
                {
                    "sm_j3_columns": ARM_D_SM_J3_59_COLUMNS,
                    "sm_j3_linear_model": sm_j3_spec,
                    "sm_j3_blend": 0.50,
                }
            )
        oof_specs[fold] = sp.model_copy(
            update={
                "arm_d_emrr_scorer": sp.arm_d_emrr_scorer.model_copy(update=ad_upd),
                "emrr": sp.emrr.model_copy(update=emrr_upd),
            }
        )

    # Full non-eval DEV `{0, 1, 2}` serving Arm-D fit (with strictly outer-OOF base scores for `j3_residual`!).
    _assert_ck_hygiene({q["ck"] for q in train_pool_d}, eval_cks, None, label="ArmD-B14/17-serving")
    srv_ord_spec, _, _, _ = _fit_pl_linear_spec(
        [np.column_stack([q["d_feat"][c] for c in ord_cols]) for q in train_pool_d],
        [int(q["pos"]) for q in train_pool_d],
        [q["ck"] for q in train_pool_d],
        l2=0.20,
        clip_z=8.0,
    )
    srv_d2 = [q for q in train_pool_d if q["pos"] >= 1 and q["n_d"] >= 3]
    srv_j3_spec = _fit_arm_d_j3_residual_spec(srv_d2, outer_oof_ord_z)
    assert serving_spec.arm_d_emrr_scorer is not None and serving_spec.emrr is not None
    srv_ad_upd: dict[str, Any] = {
        "ord_lr_columns": ord_cols,
        "ord_linear_model": srv_ord_spec,
        "j3_residual": srv_j3_spec,
    }
    if batch >= 17:
        srv_sm_j3_spec, _, _, _ = _fit_pl_linear_spec(
            [
                np.column_stack(
                    [q["j3_feat"][c] if c in q["j3_feat"] else q["d_feat"][c] for c in ARM_D_SM_J3_59_COLUMNS]
                )
                for q in train_pool_d
            ],
            [int(q["pos"]) for q in train_pool_d],
            [q["ck"] for q in train_pool_d],
            l2=0.20,
            clip_z=8.0,
        )
        srv_ad_upd.update(
            {
                "sm_j3_columns": ARM_D_SM_J3_59_COLUMNS,
                "sm_j3_linear_model": srv_sm_j3_spec,
                "sm_j3_blend": 0.50,
            }
        )
    serving_spec = serving_spec.model_copy(
        update={
            "arm_d_emrr_scorer": serving_spec.arm_d_emrr_scorer.model_copy(update=srv_ad_upd),
            "emrr": serving_spec.emrr.model_copy(update=emrr_upd),
        }
    )

    if batch == 14:
        return oof_specs, serving_spec

    # -------------------------------------------------------------------------
    # Batch 15 (`[B15-2..5]`) & Batch 18 (`[B18-1..5]`): Fit on exact upstream post-pre-EMRR states!
    # -------------------------------------------------------------------------
    rts_emrr = {f: NeonFusionRuntime(oof_specs[f]) for f in DEV}
    train_st: list[tuple[int, int, str, bool, dict[str, Any], dict[str, Any]]] = []
    for i, (res, sel, sig, d_sigs, ej) in enumerate(
        zip(
            bundle["results"],
            bundle["selectors"],
            bundle["signals"],
            bundle["arm_d_signals"],
            extra_judge_scores,
            strict=True,
        )
    ):
        if bool(is_ev[i]) or str(splits[i]) not in train_splits:
            continue
        f = int(folds[i])
        rt = rts_emrr[f]
        vote_cache: dict[tuple[Any, ...], np.ndarray] = {}
        fps_cache: dict[str, Any] = {}
        arm_d_j3_cache: dict[str, Any] = {}
        after_pre, g_cal = rt.apply_pre_emrr(
            res,
            sig,
            sel,
            arm_d_signals=d_sigs,
            extra_judge_scores=ej,
            has_mh=bool(has_mh_arr[i]),
            _vote_row_cache=vote_cache,
            _fps_cache=fps_cache,
            _arm_d_j3_cache=arm_d_j3_cache,
        )
        if not after_pre.union.arm_r or not after_pre.union.arm_d or not after_pre.ranked_keys:
            continue
        anc = rt.spec.direct_leader_anchor
        use_platt_step_d = bool(anc is not None and anc.anchor_apply_post_platt)
        assert rt.pi_d_cal is not None and rt.spec.emrr is not None
        st = _prepare_emrr_state(
            after_pre,
            sig,
            d_sigs,
            rt.pi_d_cal,
            rt.spec.emrr,
            use_unified_fg2_mean=rt.spec.vote_config.use_unified_fg2_mean,
            g_cal=g_cal,
            direct_d1_cal=rt.direct_d1_cal,
            direct_r1_cal=rt.direct_r1_cal,
            direct_emrr_alpha=anc.emrr_alpha if anc is not None else 0.0,
            direct_anchor_max_g_eff=anc.anchor_max_g_eff if anc is not None else None,
            direct_anchor_exclude_lib_mass=anc.anchor_exclude_lib_mass if anc is not None else False,
            direct_anchor_scale_d_on_drop=anc.anchor_scale_d_on_drop if anc is not None else False,
            direct_d1_post_platt=anc.d1_post_platt if (anc is not None and use_platt_step_d) else None,
            direct_r1_post_platt=anc.r1_post_platt if (anc is not None and use_platt_step_d) else None,
            arm_d_emrr_scorer=rt.arm_d_emrr_scorer,
            arm_r_consensus=rt.spec.arm_r_consensus,
            extra_judge_scores=ej,
            fps_cache=fps_cache,
            _vote_row_cache=vote_cache,
            _arm_d_j3_cache=arm_d_j3_cache,
        )
        j3 = _extract_emrr_j3_arrays(st, sig, d_sigs, ej)
        train_st.append((i, f, str(true_cks[i]), bool(has_mh_arr[i]), st, j3))

    # 1. Fit `[B15-3]` 1-feature `r_j3_d_fmass` (`l2=0.5`, `g_eff < 0.20, pi_q >= 0.03`).
    c2_rows: list[tuple[int, int, str, np.ndarray, np.ndarray, int]] = []
    for i, f, tck, _, st, j3 in train_st:
        r_keys = st["ordered_r_bk"]
        if len(r_keys) < 3 or tck not in r_keys:
            continue
        tpos = r_keys.index(tck)
        if tpos < 1:
            continue
        x2 = extract_arm_r_j3_fmass(j3)[1:]
        x2_ctr = x2 - float(x2.mean())
        base_lg = np.log(np.maximum(st["pr_mono"][1:], 1e-12))
        c2_rows.append((i, f, tck, x2_ctr, base_lg, tpos - 1))

    def _fit_c2(tr: list[tuple[int, int, str, np.ndarray, np.ndarray, int]]) -> tuple[float, float]:
        sd2 = max(float(np.concatenate([x[3] for x in tr]).std()), 0.01)
        w_q = _ck_dedup_weights(np.asarray([x[2] for x in tr]))
        w_q /= max(float(w_q.mean()), 1e-12)
        blocks = [(x[3] / sd2, x[4], x[5], float(w)) for x, w in zip(tr, w_q, strict=True)]
        wt = sum(b[3] for b in blocks)

        def _obj2(b: np.ndarray) -> tuple[float, np.ndarray]:
            bv = float(b[0])
            loss, g = 0.0, 0.0
            for xb, base, tp, w in blocks:
                lg = base + bv * xb
                mx = float(lg.max())
                ex = np.exp(lg - mx)
                se = float(ex.sum())
                p = ex / se
                loss += w * (mx + math.log(se) - float(lg[tp]))
                p[tp] -= 1.0
                g += w * float(xb @ p)
            return loss / wt + 0.5 * 0.5 * bv * bv, np.array([g / wt + 0.5 * bv])

        opt = minimize(_obj2, np.zeros(1), method="L-BFGS-B", jac=True)
        return sd2, float(opt.x[0])

    c2_by_f: dict[int, tuple[float, float]] = {}
    for f in DEV:
        tr = [x for x in c2_rows if x[1] != f]
        _assert_ck_hygiene({x[2] for x in tr}, eval_cks, set(true_cks[folds == f]), label=f"B15-3-fold{f}")
        c2_by_f[f] = _fit_c2(tr)
    _assert_ck_hygiene({x[2] for x in c2_rows}, eval_cks, None, label="B15-3-serving")
    c2_srv = _fit_c2(c2_rows)

    # 2. Fit `[B15-4]` 4-feature `TailCalibJ3Spec` (`l2=15/wt`, `max_g_eff=0.10, min_pi_d=0.18`).
    c4_rows: list[tuple[int, int, str, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
    for i, f, tck, _, st, j3 in train_st:
        bk = st["result"].ranked_keys
        r1_key = bk[0]
        if tck == r1_key or ((tck not in st["r_set"]) and (tck not in st["d_set"])):
            continue
        pr_m = st["pr_mono"].copy()
        pd_m = st["pd_ne"].copy()
        if len(pr_m) >= 3 and st["g_eff"] < 0.20 and st["pi_q"] >= 0.03:
            sd2, b2 = c2_by_f[f]
            x2 = extract_arm_r_j3_fmass(j3)[1:]
            d2 = np.clip(((x2 - float(x2.mean())) / sd2) * b2, -5.0, 5.0)
            s1 = float(pr_m[1:].sum())
            if s1 > 1e-12:
                pr_m[1:] *= np.exp(d2)
                pr_m[1:] *= s1 / max(float(pr_m[1:].sum()), 1e-12)
        cand_lp: list[float] = []
        cand_arm: list[float] = []
        cand_lrk: list[float] = []
        tpos = -1
        for rk_i, k in enumerate(st["ordered_r_bk"]):
            if k == r1_key:
                continue
            if k == tck:
                tpos = len(cand_lp)
            cand_lp.append(math.log(max(float(pr_m[rk_i]), 1e-9)))
            cand_arm.append(0.0)
            cand_lrk.append(math.log(rk_i + 1))
        for rk_i, k in enumerate(st["non_echo_d"]):
            if k == r1_key:
                continue
            if k == tck:
                tpos = len(cand_lp)
            cand_lp.append(math.log(max(float(pd_m[rk_i]), 1e-9)))
            cand_arm.append(1.0)
            cand_lrk.append(math.log(rk_i + 1))
        if tpos >= 0:
            qf4 = extract_tail_calib_j3_features(j3)
            r1_is_d = bool(bk and bk[0] in st["d_set"])
            c4_rows.append(
                (i, f, tck, r1_is_d, np.asarray(cand_lp), np.asarray(cand_arm), np.asarray(cand_lrk), qf4, tpos)
            )

    def _fit_c4(
        tr: list[tuple[int, int, str, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]],
    ) -> TailCalibJ3Spec:
        w_q = _ck_dedup_weights(np.asarray([x[2] for x in tr]))
        w_q /= max(float(w_q.mean()), 1e-12)
        jf_m = np.vstack([x[7] for x in tr])
        mu_j, sd_j = jf_m.mean(axis=0), np.maximum(jf_m.std(axis=0), 0.01)
        d_p = 4 + len(TAIL_CALIB_J3_4_COLUMNS)
        blocks = []
        for (_, _, _, r1d, lp, arm, lrk, jf, tp), w in zip(tr, w_q, strict=True):
            xm = np.zeros((len(lp), d_p), dtype=np.float64)
            is_d = arm > 0.5
            xm[is_d, 0] = 1.0
            if r1d:
                xm[is_d, 1] = 1.0
            xm[~is_d, 2] = lrk[~is_d]
            xm[is_d, 3] = lrk[is_d]
            jf_z = (jf - mu_j) / sd_j
            for kj in range(len(TAIL_CALIB_J3_4_COLUMNS)):
                xm[is_d, 4 + kj] = jf_z[kj]
            blocks.append((lp, xm, tp, float(w)))
        wt = sum(b[3] for b in blocks)
        rp = 15.0 / max(wt, 1.0)

        def _obj4(th: np.ndarray) -> tuple[float, np.ndarray]:
            loss, grad = 0.0, np.zeros(d_p, dtype=np.float64)
            for lp, xm, tp, w in blocks:
                lg = lp + xm @ th
                mx = float(lg.max())
                ex = np.exp(lg - mx)
                se = float(ex.sum())
                p = ex / se
                loss += w * (mx + math.log(se) - float(lg[tp]))
                p[tp] -= 1.0
                grad += w * (xm.T @ p)
            return loss / wt + 0.5 * rp * float(th @ th), grad / wt + rp * th

        th = minimize(_obj4, np.zeros(d_p, dtype=np.float64), method="L-BFGS-B", jac=True).x
        return TailCalibJ3Spec(
            columns=TAIL_CALIB_J3_4_COLUMNS,
            a_d_bias=float(th[0]),
            a_d_r1d=float(th[1]),
            b_r=float(th[2]),
            b_d=float(th[3]),
            model=LinearModelSpec(
                center=tuple(float(v) for v in mu_j),
                scale=tuple(float(v) for v in sd_j),
                coefficients=tuple(float(v) for v in th[4:]),
                intercept=0.0,
            ),
            max_g_eff=0.10,
            min_pi_d=0.18,
            clip_ad=3.0,
        )

    c4_by_f: dict[int, TailCalibJ3Spec] = {}
    for f in DEV:
        tr = [x for x in c4_rows if x[1] != f]
        _assert_ck_hygiene({x[2] for x in tr}, eval_cks, set(true_cks[folds == f]), label=f"B15-4-fold{f}")
        c4_by_f[f] = _fit_c4(tr)
    _assert_ck_hygiene({x[2] for x in c4_rows}, eval_cks, None, label="B15-4-serving")
    c4_srv = _fit_c4(c4_rows)

    # 3. Compute post-Step-G.5/H/H.5a `p_blend` on every training state for `[B15-5]` & `[B18-2..5]`.
    slot_states: list[dict[str, Any]] = []
    for i, f, tck, q_mh, st, j3 in train_st:
        if st["g_eff"] >= 0.20:
            continue
        sc = oof_specs[f].slot_calib
        assert sc is not None
        pr_m = st["pr_mono"].copy()
        pd_m = st["pd_ne"].copy()
        if len(pr_m) >= 3 and st["g_eff"] < 0.20 and st["pi_q"] >= 0.03:
            sd2, b2 = c2_by_f[f]
            x2 = extract_arm_r_j3_fmass(j3)[1:]
            d2 = np.clip(((x2 - float(x2.mean())) / sd2) * b2, -5.0, 5.0)
            s1 = float(pr_m[1:].sum())
            if s1 > 1e-12:
                pr_m[1:] *= np.exp(d2)
                pr_m[1:] *= s1 / max(float(pr_m[1:].sum()), 1e-12)
        jc = c4_by_f[f]
        bk = st["result"].ranked_keys
        r1_is_d = bool(bk and bk[0] in st["d_set"])
        if st["g_eff"] < jc.max_g_eff and st["pi_q"] >= jc.min_pi_d:
            lrk_r = np.log(np.arange(1, len(pr_m) + 1, dtype=np.float64))
            lrk_d = np.log(np.arange(1, len(pd_m) + 1, dtype=np.float64))
            qf4 = extract_tail_calib_j3_features(j3)
            qf4_z = (qf4 - np.asarray(jc.model.center)) / np.asarray(jc.model.scale)
            ad = (
                float(jc.a_d_bias)
                + (float(jc.a_d_r1d) if r1_is_d else 0.0)
                + float(qf4_z @ np.asarray(jc.model.coefficients))
            )
            ad = float(np.clip(ad, -float(jc.clip_ad), float(jc.clip_ad)))
            pr_m = pr_m * np.exp(float(jc.b_r) * lrk_r)
            pd_m = pd_m * np.exp(ad + float(jc.b_d) * lrk_d)

        prob_map: dict[str, float] = {}
        for pos_r, k in enumerate(st["ordered_r_bk"]):
            prob_map[k] = float(pr_m[pos_r])
        for pos_d, k in enumerate(st["non_echo_d"]):
            prob_map[k] = float(pd_m[pos_d])
        for k in st["ordered_d_bk"]:
            prob_map.setdefault(k, 0.0)

        locked = list(bk[: st["lock_n"]])
        lset = set(locked)
        b12_on = bool(sc.blend_weight > 0.0 and st["g_eff"] < sc.max_g_eff and st["pi_q"] >= sc.min_pi_d)
        if b12_on:
            slot_meta, x_slot = extract_slot_calib_features(
                st["result"],
                bundle["signals"][i],
                bundle["arm_d_signals"][i],
                st["ordered_r_bk"],
                st["non_echo_d"],
                locked,
                r_keys=st["r_keys"],
                d_keys=st["d_keys"],
                cur_d_keys=st["cur_d_keys"],
                s_r=st["s_r"],
                cur_s_d=st["cur_s_d"],
                cand_by_key=st["cand_by_key"],
                columns=sc.columns,
                fps_cache=st["fps_smi_cache"],
                top_other_k=sc.top_other_k,
                tau_r_w=sc.tau_r_w,
                tau_d_w=sc.tau_d_w,
                tau_r_spec=sc.tau_r_spec,
            )
        else:
            slot_meta = [(k, False, j) for j, k in enumerate(st["ordered_r_bk"]) if k not in lset] + [
                (k, True, j) for j, k in enumerate(st["non_echo_d"]) if k not in lset
            ]
            x_slot = None
        if len(slot_meta) < 2:
            continue
        p_cur = np.asarray([prob_map[m[0]] for m in slot_meta], dtype=np.float64)
        p_sum = float(p_cur.sum())
        if p_sum <= 1e-12:
            continue
        p_norm = p_cur / p_sum
        if b12_on and x_slot is not None:
            z_slot = score_slot_calib(x_slot, sc)
            if sc.preserve_arm_r_order:
                is_r_mask = np.asarray([not m[1] for m in slot_meta], dtype=bool)
                if is_r_mask.any():
                    z_slot = z_slot.copy()
                    z_slot[is_r_mask] = float(z_slot[is_r_mask].mean())
            lg = np.log(np.maximum(p_norm, 1e-9)) + z_slot
            ex = np.exp(lg - float(lg.max()))
            bw = float(sc.blend_weight)
            p_blend = (1.0 - bw) * p_norm + bw * (ex / max(float(ex.sum()), 1e-12))
        else:
            p_blend = p_norm
        od_slot = extract_union_orth_disc(j3, slot_meta)
        slot_states.append(
            {
                "qi": i,
                "fold": f,
                "ck": tck,
                "has_mh": q_mh,
                "g_eff": float(st["g_eff"]),
                "pi_q": float(st["pi_q"]),
                "st": st,
                "j3": j3,
                "slot_meta": slot_meta,
                "p_blend": p_blend,
                "od_slot": od_slot,
            }
        )

    # 4. Fit `[B15-5]` 1-feature `orth_disc` (`g_eff < 0.20, pi_q >= 0.03, l2=0.01`).
    od_rows: list[tuple[int, int, str, np.ndarray, np.ndarray, int]] = []
    for ss in slot_states:
        if ss["pi_q"] < 0.03:
            continue
        slot_meta = ss["slot_meta"]
        r_idx = [j for j, m in enumerate(slot_meta) if not m[1]]
        if len(r_idx) < 2:
            continue
        r_keys_sub = [slot_meta[j][0] for j in r_idx]
        if ss["ck"] not in r_keys_sub:
            continue
        lp_r = np.log(np.maximum(ss["p_blend"][r_idx], 1e-9))
        od_r = ss["od_slot"][r_idx]
        od_rows.append((ss["qi"], ss["fold"], ss["ck"], lp_r, od_r, r_keys_sub.index(ss["ck"])))

    def _fit_od(tr: list[tuple[int, int, str, np.ndarray, np.ndarray, int]]) -> tuple[float, float, float]:
        x_cat = np.concatenate([x[4] for x in tr])
        mu = float(np.nanmean(x_cat))
        sd = max(float(np.where(np.isfinite(x_cat), x_cat, mu).std()), 1e-6)
        w_q = _ck_dedup_weights(np.asarray([x[2] for x in tr]))
        w_q /= max(float(w_q.mean()), 1e-12)
        blocks = [
            (x[3], (np.where(np.isfinite(x[4]), x[4], mu) - mu) / sd, x[5], float(w))
            for x, w in zip(tr, w_q, strict=True)
        ]
        wt = sum(b[3] for b in blocks)

        def _obj_od(b: np.ndarray) -> tuple[float, np.ndarray]:
            bv = float(b[0])
            loss, g = 0.0, 0.0
            for lp_m, xv, tp, w in blocks:
                lg = lp_m + bv * xv
                mx = float(lg.max())
                ex = np.exp(lg - mx)
                se = float(ex.sum())
                p = ex / se
                loss += w * (mx + math.log(se) - float(lg[tp]))
                p[tp] -= 1.0
                g += w * float(xv @ p)
            return loss / wt + 0.5 * 0.01 * bv * bv, np.array([g / wt + 0.01 * bv])

        beta = float(minimize(_obj_od, np.zeros(1), method="L-BFGS-B", jac=True).x[0])
        return mu, sd, beta

    od_by_f: dict[int, tuple[float, float, float]] = {}
    for f in DEV:
        tr = [x for x in od_rows if x[1] != f]
        _assert_ck_hygiene({x[2] for x in tr}, eval_cks, set(true_cks[folds == f]), label=f"B15-5-fold{f}")
        od_by_f[f] = _fit_od(tr)
    _assert_ck_hygiene({x[2] for x in od_rows}, eval_cks, None, label="B15-5-serving")
    od_srv = _fit_od(od_rows)

    # 5. Optional `[B18-1..5]`: Fit the 4 non-negative 2x2 slot-preserving Arm-R v3 sub-models!
    b18_subs_oof: dict[int, dict[str, SlotCalibJ3SubModelSpec]] = {f: {} for f in DEV}
    b18_subs_srv: dict[str, SlotCalibJ3SubModelSpec] = {}
    if batch >= 18:
        all_v3_cols = {
            "r_disc_z",
            "orth_rtr10",
            "r_fg_z",
            "wf_f_rtr_s",
            "wf_f_ex_s",
            "r_cl80_m_wf_f_ex",
            "r_cl80_m_j3",
        }
        v3_feats_by_qi: dict[int, dict[str, np.ndarray]] = {}
        for ss in slot_states:
            qi = ss["qi"]
            v3_feats_by_qi[qi] = extract_slot_arm_r_v3_features(
                ss["st"],
                ss["j3"],
                bundle["signals"][qi],
                bundle["arm_d_signals"][qi],
                extra_judge_scores[qi],
                need_cols=all_v3_cols,
            )

        sub_defs: list[tuple[str, tuple[str, ...], str, bool, float, float | None, float, bool]] = [
            ("lp_nmh_model", ("wf_f_rtr_s", "orth_rtr10", "r_cl80_m_wf_f_ex"), "nmh", True, 0.20, 2.0, 1.00, False),
            ("b15_mh_model", ("wf_f_ex_s", "r_fg_z"), "b15_mh", True, 0.20, 2.0, 0.55, True),
            ("b15_nmh_model", ("r_disc_z", "r_cl80_m_j3"), "nmh", True, 0.15, None, 1.00, False),
            ("lp_mh_model", ("r_disc_z",), "all", False, 0.10, None, 0.70, True),
        ]
        for field_name, cols, gate_kind, use_od_base, l2_val, mrr_c, scale_r, pin_top1 in sub_defs:
            sub_rows: list[tuple[int, int, str, np.ndarray, np.ndarray, int, int]] = []
            for ss in slot_states:
                if gate_kind == "nmh" and ss["has_mh"]:
                    continue
                if gate_kind == "b15_mh" and not (ss["pi_q"] >= 0.03 and ss["has_mh"]):
                    continue
                slot_meta = ss["slot_meta"]
                r_libs = ss["j3"]["r_libs"]
                mask_r = np.asarray(
                    [(not m[1]) and m[2] < len(r_libs) and r_libs[m[2]] < 0.05 for m in slot_meta], dtype=bool
                )
                if int(mask_r.sum()) < (3 if pin_top1 else 2):
                    continue
                ks = [slot_meta[j][0] for j in range(len(slot_meta)) if mask_r[j]]
                if ss["ck"] not in ks:
                    continue
                p_b = ss["p_blend"]
                lp = np.log(np.maximum(p_b[mask_r], 1e-9))
                if use_od_base and ss["pi_q"] >= 0.03:
                    mu_od, sd_od, b_od = od_by_f[ss["fold"]]
                    od_r = ss["od_slot"][mask_r]
                    od_r = np.where(np.isfinite(od_r), od_r, mu_od)
                    z_r = np.clip(((od_r - mu_od) / sd_od) * b_od, -5.0, 5.0)
                    lp = lp + 1.50 * z_r
                r_apos = np.asarray([slot_meta[j][2] for j in range(len(slot_meta)) if mask_r[j]], dtype=np.int64)
                fd = v3_feats_by_qi[ss["qi"]]
                xq = np.column_stack([fd[c][r_apos] for c in cols])
                tpos = ks.index(ss["ck"])
                ord_base = np.argsort(-lp)
                pos_base = int(np.where(ord_base == tpos)[0][0])
                if pin_top1:
                    top_i = int(np.argmax(lp))
                    if tpos == top_i:
                        continue
                    keep = [j for j in range(len(lp)) if j != top_i]
                    lp = lp[keep]
                    xq = xq[keep]
                    tpos = keep.index(tpos)
                sub_rows.append((ss["qi"], ss["fold"], ss["ck"], lp, xq, tpos, pos_base))

            def _fit_sub_m(
                tr: list[tuple[int, int, str, np.ndarray, np.ndarray, int, int]],
                *,
                _cols: tuple[str, ...] = cols,
                _l2: float = l2_val,
                _mrr_c: float | None = mrr_c,
                _scale_r: float = scale_r,
                _pin_top1: bool = pin_top1,
            ) -> SlotCalibJ3SubModelSpec:
                x_st = np.vstack([x[4] for x in tr])
                mu = np.where(np.isfinite(m := np.nanmean(x_st, axis=0)), m, 0.0)
                sd = np.where((s := np.std(np.where(np.isfinite(x_st), x_st, mu), axis=0)) > 1e-6, s, 1.0)
                w_q = _ck_dedup_weights(np.asarray([x[2] for x in tr]))
                if _mrr_c is not None:
                    w_q = w_q * np.asarray([1.0 / (float(x[6]) + _mrr_c) for x in tr], dtype=np.float64)
                w_q /= max(float(w_q.mean()), 1e-12)
                blocks = [
                    (x[3], np.clip((np.where(np.isfinite(x[4]), x[4], mu) - mu) / sd, -5.0, 5.0), x[5], float(w))
                    for x, w in zip(tr, w_q, strict=True)
                ]
                wt = sum(b[3] for b in blocks)
                dc = len(_cols)

                def _obj_s(beta: np.ndarray) -> tuple[float, np.ndarray]:
                    loss, grad = 0.0, np.zeros(dc, dtype=np.float64)
                    for lp_m, xq_m, tp, w in blocks:
                        lg = lp_m + xq_m @ beta
                        mx = float(lg.max())
                        ex = np.exp(lg - mx)
                        se = float(ex.sum())
                        p = ex / se
                        loss += w * (mx + math.log(se) - float(lg[tp]))
                        p[tp] -= 1.0
                        grad += w * (p @ xq_m)
                    return loss / wt + 0.5 * _l2 * float(beta @ beta), grad / wt + _l2 * beta

                opt = minimize(
                    _obj_s,
                    np.zeros(dc, dtype=np.float64),
                    method="L-BFGS-B",
                    jac=True,
                    bounds=[(0.0, 5.0)] * dc,
                )
                return SlotCalibJ3SubModelSpec(
                    columns=_cols,
                    model=LinearModelSpec(
                        center=tuple(float(v) for v in mu),
                        scale=tuple(float(v) for v in sd),
                        coefficients=tuple(float(v) for v in opt.x),
                        intercept=0.0,
                    ),
                    scale_r=_scale_r,
                    pin_top1=_pin_top1,
                    clip_z=5.0,
                )

            for f in DEV:
                tr = [x for x in sub_rows if x[1] != f]
                _assert_ck_hygiene(
                    {x[2] for x in tr}, eval_cks, set(true_cks[folds == f]), label=f"B18-{field_name}-f{f}"
                )
                b18_subs_oof[f][field_name] = _fit_sub_m(tr)
            _assert_ck_hygiene({x[2] for x in sub_rows}, eval_cks, None, label=f"B18-{field_name}-serving")
            b18_subs_srv[field_name] = _fit_sub_m(sub_rows)

    # Assemble final OOF + serving specs for Batch 15..18!
    def _attach_post(
        sp: NeonFusionSpec,
        c2_pair: tuple[float, float],
        c4_spec: TailCalibJ3Spec,
        od_triple: tuple[float, float, float],
        sub_map: Mapping[str, SlotCalibJ3SubModelSpec] | None,
    ) -> NeonFusionSpec:
        assert sp.arm_r_consensus is not None and sp.tail_calib is not None and sp.slot_calib is not None
        sd2, b2 = c2_pair
        mu_od, sd_od, b_od = od_triple
        jr_kwargs: dict[str, Any] = {
            "center": mu_od,
            "scale": sd_od,
            "beta": b_od,
            "scale_r": 1.50,
            "max_g_eff": 0.20,
            "min_pi_d": 0.03,
            "max_cand_library": 0.05,
            "clip_z": 5.0,
        }
        if batch >= 18 and sub_map is not None:
            jr_kwargs["slot_preserving"] = True
            jr_kwargs.update(sub_map)
        return sp.model_copy(
            update={
                "arm_r_consensus": sp.arm_r_consensus.model_copy(
                    update={
                        "j3_fmass_beta": b2,
                        "j3_fmass_scale": sd2,
                        "j3_fmass_max_g_eff": 0.20,
                        "j3_fmass_min_pi_d": 0.03,
                    }
                ),
                "tail_calib": sp.tail_calib.model_copy(update={"j3_calib": c4_spec}),
                "slot_calib": sp.slot_calib.model_copy(
                    update={"j3_residual": SlotCalibJ3ResidualSpec(**jr_kwargs)}
                ),
            }
        )

    final_oof = {
        f: _attach_post(oof_specs[f], c2_by_f[f], c4_by_f[f], od_by_f[f], b18_subs_oof[f] if batch >= 18 else None)
        for f in DEV
    }
    final_srv = _attach_post(serving_spec, c2_srv, c4_srv, od_srv, b18_subs_srv if batch >= 18 else None)
    return final_oof, final_srv
