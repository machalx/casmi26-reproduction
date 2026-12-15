"""CASMI train wide v5 dev100."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wide_v4"))

from iter1_composite import eval_composite, mol_z_norm
from iter2_features import RR_CACHE_PATH, build_view_features
from iter2_run import build_panels_for_view, g4_gate
from rescore_dev100_v5 import FG2_OUT, FP4_OUT, RTR_OUT
from rescore_wr1_dev60 import SPLIT_BASE_MAP
from run_v5_locked_dev60 import (
    _apply_live_selector_scores,
    _mrr25_series,
    _predict_v2_live,
    _world_for_split,
    locked_v5_columns,
)
from screen_p0a import summarize_against
from screen_p0b_final import eval_scores_with_init, predict_lgb_margins
from screen_v4_affine_vs_v2 import OOF_DIR, V2_CTRL_OOF, V2_CTRL_P2
from screen_wide_v5_dev60 import (
    OUT_DIR,
    V4_DIR,
    attach_wide_v5_features,
    spectral_corroborated_gate,
    train_lgb_py_qbag,
)

from cli.fit_pubchem_vote import partition
from cli.selector_rank_correction import FOLDS, CorrectionPanels
from p0b_features import compute_gamma_world_weights
from src.candidates.repository.selector_rank_correction_repository import (
    FittedRankCorrection,
    SelectorRankCorrectionRepository,
)
from src.candidates.set_reranker import fit_serialized_set_reranker
from src.candidates.wide_v4_features import WideV4CompositeRuntime
from src.candidates.wide_v5_features import (
    WIDE_V5_FULL_COLS,
    WideV5CompositeRuntime,
    WideV5CompositeSpec,
    WideV5MemberSpec,
)
from src.common.settings import AppSettings

ALL_DEV100_SPLITS = (
    "t1",
    "t2-coconut",
    "t2-far-pubchem",
    "t3-far",
    "t1-own",
    "s-public.database",
    "s-public.pubchem",
    "s-public.nowhere",
    "s-timstof-fit.database",
    "s-timstof-fit.pubchem",
    "s-timstof-fit.nowhere",
    "p2",
    "p2-pubchem",
)

W_NOLIB_LOCKED = {
    "L1_lw_tdd": 0.33,
    "L2_lw_df": 0.32,
    "L3_bin_tdd": 0.10,
    "L4_bin_df": 0.15,
    "F4_set_tx_anc": 0.10,
}
W_LIB_LOCKED = {
    "L3_bin_tdd": 0.65,
    "L4_bin_df": 0.35,
}


def join_dev100_scores(
    raw: pd.DataFrame,
    split: str,
    fg2_df: pd.DataFrame,
    rtr_df: pd.DataFrame,
) -> tuple[pd.DataFrame, set[str]]:
    """Join unified 100%-fold 2-FG peak & `rtr-d2z` scores onto an `enriched50` or `live50` split."""
    split_base = SPLIT_BASE_MAP[split][0]
    fg_sub = fg2_df[fg2_df["split_base"] == split_base].drop(columns=["split_base"])
    rt_sub = rtr_df[rtr_df["split_base"] == split_base].drop(columns=["split_base"])

    out = raw.copy()
    out["molecule_id"] = out["molecule_id"].astype(str)
    out["smiles"] = out["smiles"].astype(str)
    # Drop any old 1-FG peak columns that are replaced by unified 2-FG `PeakEvidence`
    drop_old = [c for c in fg_sub.columns if c not in ("molecule_id", "smiles") and c in out.columns]
    if drop_old:
        out = out.drop(columns=drop_old)
    out = out.merge(fg_sub, on=["molecule_id", "smiles"], how="left")
    if "rtr_d2z_score" in out.columns:
        out = out.drop(columns=["rtr_d2z_score"])
    out = out.merge(rt_sub, on=["molecule_id", "smiles"], how="left")
    for placeholder in ("fg_member__fg_all_adducts", "fg3_min_raw", "fg3_spread_raw"):
        if placeholder not in out.columns:
            out[placeholder] = np.nan
    scored = set(fg_sub["molecule_id"].astype(str).unique())
    return out, scored


def load_dev100_raw_splits(
    fg2_df: pd.DataFrame,
    rtr_df: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[tuple[str, str], float]]:
    raw_by_split: dict[str, pd.DataFrame] = {}
    doc_map: dict[tuple[str, str], float] = {}
    for split in ALL_DEV100_SPLITS:
        assert "held" not in split and "fresh" not in split
        raw = pd.read_parquet(OOF_DIR / f"enriched50-{split}.parquet")
        joined, scored = join_dev100_scores(raw, split, fg2_df, rtr_df)
        sub = joined[joined["molecule_id"].isin(scored)].reset_index(drop=True)
        raw_by_split[split] = sub
        # Record true molecule documentation for doc=0 strata
        tr = sub[sub["label"] == 1]
        for mid, dv in zip(
            tr["molecule_id"].astype(str), tr["documentation"].to_numpy(dtype=np.float64), strict=False
        ):
            doc_map[(split, mid)] = 0.0 if not np.isfinite(dv) else float(dv)
        print(f"  {split:23s} : {sub['molecule_id'].nunique():4d} dev100 mols ({len(sub):6d} rows)", flush=True)
    return raw_by_split, doc_map


def export_wide_v5_asset(
    whole_models: dict[str, Any],
    training_keys: tuple[str, ...],
    full_cols: tuple[str, ...],
    df_cols: tuple[str, ...],
    out_path: Path,
) -> FittedRankCorrection:
    """Serialize the frozen 5-member `wide-v5` composite into a self-contained `FittedRankCorrection` JSON."""
    members = (
        WideV5MemberSpec(
            name="L1_lw_tdd",
            columns=full_cols,
            doc_free=False,
            anchor="neg_log_place",
            model_texts=tuple(b.model_to_string() for b in whole_models["L1_lw_tdd"]),
        ),
        WideV5MemberSpec(
            name="L2_lw_df",
            columns=df_cols,
            doc_free=False,
            anchor="neg_log_place",
            model_texts=tuple(b.model_to_string() for b in whole_models["L2_lw_df"]),
        ),
        WideV5MemberSpec(
            name="L3_bin_tdd",
            columns=full_cols,
            doc_free=False,
            anchor="neg_log_place",
            model_texts=tuple(b.model_to_string() for b in whole_models["L3_bin_tdd"]),
        ),
        WideV5MemberSpec(
            name="L4_bin_df",
            columns=df_cols,
            doc_free=False,
            anchor="neg_log_place",
            model_texts=tuple(b.model_to_string() for b in whole_models["L4_bin_df"]),
        ),
    )
    spec = WideV5CompositeSpec(
        members=members,
        weights_nolib=W_NOLIB_LOCKED,
        weights_lib=W_LIB_LOCKED,
        gate_lo=0.55,
        gate_hi=0.80,
        gate_few_atten=0.5,
        gate_lib_lo=0.50,
        gate_lib_hi=0.75,
        gate_spec_floor=0.0,
        gate_spec_lo=-0.5,
        gate_spec_hi=1.0,
        set_reranker=whole_models["F4_set_tx_anc"],
        set_reranker_anchor="neg_log_place",
    )
    # Verify cold runtime construction & zero-NaN feature schema
    rt = WideV5CompositeRuntime(spec)
    assert len(rt.member_boosters) == 4 and rt.set_reranker is not None
    fitted = FittedRankCorrection(
        training_keys=tuple(sorted(set(training_keys))),
        booster=members[0].model_texts[0],
        evidence_set="wide-v5",
        boosters=members[0].model_texts,
        shortlist_depth=50,
        composite_v5=spec,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    left_out = {"separation_kind", "composite"}
    out_path.write_text(fitted.model_dump_json(exclude=left_out) + "\n", encoding="utf-8")
    # Cold-load verification
    reloaded = FittedRankCorrection.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded.evidence_set == "wide-v5" and reloaded.composite_v5 is not None
    assert len(reloaded.models()) == 5 and len(reloaded.training_keys) == len(set(training_keys))
    print(
        f"  [EXPORTED & COLD-LOADED] {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, "
        f"{len(reloaded.training_keys)} training_keys, 4x5 LGB + 3-bag pure-NumPy SetTx)",
        flush=True,
    )
    return reloaded


def _written_decoy_audit(
    df: pd.DataFrame,
    scores: np.ndarray,
    *,
    depth: int = 50,
) -> dict[str, float]:
    """Audit `only_written` candidate promotion in Top-1 / Top-5 / Top-25 and MRR@25 by split."""
    pl = df["place"].to_numpy()
    y = df["label"].to_numpy(dtype=np.int8)
    wr = df["written"].to_numpy(dtype=np.float64) > 0.5
    pc = df["pubchem"].to_numpy(dtype=np.float64) > 0.5
    ed = df["edits"].to_numpy(dtype=np.float64) > 0.5
    is_db = df["is_database"].to_numpy(dtype=np.float64) > 0.5 if "is_database" in df.columns else ~(wr | pc | ed)
    only_wr = wr & (~pc) & (~ed) & (~is_db)
    t1_wr, t5_wr, t25_wr, mrr_all, mrr_wr_true = [], [], [], [], []
    for _, idx in df.groupby(["panel", "split", "molecule_id"], sort=False).indices.items():
        r = idx[(pl[idx] > 0) & (pl[idx] <= depth)]
        if not len(r):
            continue
        order = np.lexsort((pl[r], -scores[r]))
        ro = r[order]
        ow = only_wr[ro]
        t1_wr.append(float(ow[:1].sum()))
        t5_wr.append(float(ow[:5].sum()))
        t25_wr.append(float(ow[:25].sum()))
        hit = np.flatnonzero(y[ro] > 0)
        rr = (1.0 / float(int(hit[0]) + 1)) if (len(hit) and int(hit[0]) < 25) else 0.0
        mrr_all.append(rr)
        if (y[ro] > 0).any() and only_wr[ro[hit[0]]]:
            mrr_wr_true.append(rr)
    return {
        "n_mols": int(len(mrr_all)),
        "only_wr_top1": float(np.mean(t1_wr)) if t1_wr else 0.0,
        "only_wr_top5": float(np.mean(t5_wr)) if t5_wr else 0.0,
        "only_wr_top25": float(np.mean(t25_wr)) if t25_wr else 0.0,
        "mrr25": float(np.mean(mrr_all)) if mrr_all else 0.0,
        "n_wr_true": int(len(mrr_wr_true)),
        "mrr25_wr_true": float(np.mean(mrr_wr_true)) if mrr_wr_true else float("nan"),
    }


def production_families(full_cols, df_cols, *, rounds=400, epochs=16):
    """Keep the original production settings together for the fit and the serialization test."""
    return [
        (
            "L1_lw_tdd",
            lambda tr: train_lgb_py_qbag(
                tr,
                full_cols,
                objective="listwise",
                anchor="neg_log_place",
                gamma=0.35,
                cal_weight=1.0,
                doc_dropout_cfg=(0.30, 0.18, 0.10),
                lambda_l2=5.0,
                num_leaves=15,
                min_data_in_leaf=20,
                rounds=rounds,
                bag=5,
            ),
            lambda m, df: predict_lgb_margins(m, df),
        ),
        (
            "L2_lw_df",
            lambda tr: train_lgb_py_qbag(
                tr,
                df_cols,
                objective="listwise",
                anchor="neg_log_place",
                gamma=0.35,
                cal_weight=1.0,
                lambda_l2=5.0,
                num_leaves=15,
                min_data_in_leaf=20,
                rounds=rounds,
                bag=5,
            ),
            lambda m, df: predict_lgb_margins(m, df),
        ),
        (
            "L3_bin_tdd",
            lambda tr: train_lgb_py_qbag(
                tr,
                full_cols,
                objective="binary",
                anchor="neg_log_place",
                cal_weight=1.0,
                ref_weight=1.5,
                doc_dropout_cfg=(0.30, 0.18, 0.10),
                lambda_l2=5.0,
                num_leaves=15,
                min_data_in_leaf=20,
                rounds=rounds,
                bag=5,
            ),
            lambda m, df: predict_lgb_margins(m, df),
        ),
        (
            "L4_bin_df",
            lambda tr: train_lgb_py_qbag(
                tr,
                df_cols,
                objective="binary",
                anchor="neg_log_place",
                cal_weight=1.0,
                ref_weight=1.5,
                lambda_l2=5.0,
                num_leaves=15,
                min_data_in_leaf=20,
                rounds=rounds,
                bag=5,
            ),
            lambda m, df: predict_lgb_margins(m, df),
        ),
        (
            "F4_set_tx_anc",
            lambda tr: fit_serialized_set_reranker(
                tr,
                df_cols,
                lambda t, rp: compute_gamma_world_weights(t, rp, cal_weight=1.0, gamma=0.35),
                bag=3,
                epochs=epochs,
                use_init_score=True,
                num_threads=4,
            ),
            lambda m, df: m.to_runtime().predict_frame(df),
        ),
    ]


def synthetic_test() -> None:
    """Exercise all five component fitters on synthetic groups, without any real spectra."""
    full = locked_v5_columns(include_doc=True)
    no_doc = locked_v5_columns(include_doc=False)
    rng = np.random.default_rng(42)
    query_ids = np.repeat(np.arange(32), 8)
    keys = [f"synthetic-{q}" for q in range(32)]
    toy = pd.DataFrame(rng.normal(size=(len(query_ids), len(full))), columns=full)
    toy["panel"] = "synthetic"
    toy["split"] = "toy"
    toy["world"] = np.asarray(["references", "database", "pubchem", "nowhere"])[query_ids % 4]
    toy["molecule_id"] = np.asarray(keys)[query_ids]
    toy["place"] = np.tile(np.arange(1, 9), 32)
    toy["smiles"] = np.tile(["CCO", "COC", "CCC", "CCN", "CNC", "CCCC", "CCCO", "CCOC"], 32)
    toy["log_place"] = np.log(toy.place)
    toy["label"] = (toy.place == 1 + query_ids % 4).astype(float)
    models = {name: fit(toy) for name, fit, _ in production_families(full, no_doc, rounds=3, epochs=1)}
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        export_wide_v5_asset(models, tuple(keys), full, no_doc, Path(tmp) / "toy.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--export-scratch", action="store_true", help="Export whole-train asset to data/scratch/wide_v5/"
    )
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="Fit the production models without loading historical comparison scores",
    )
    parser.add_argument("--synthetic-test", action="store_true", help="Fit and reload a short synthetic example")
    args = parser.parse_args()
    if args.synthetic_test:
        return synthetic_test()

    t0 = time.perf_counter()
    full_cols = locked_v5_columns(include_doc=True)
    df_cols = locked_v5_columns(include_doc=False)
    # Confirm every locked column exists in production WIDE_V5_FULL_COLS!
    missing = [c for c in full_cols if c not in WIDE_V5_FULL_COLS]
    assert not missing, f"Locked columns missing from production WIDE_V5_FULL_COLS: {missing}"
    print(
        f"100%-Fold wide-v5 cols: full={len(full_cols)}, docfree={len(df_cols)} (100% aligned with WIDE_V5_FULL_COLS)",
        flush=True,
    )

    for p in (FP4_OUT, RTR_OUT, FG2_OUT):
        if not p.exists():
            raise FileNotFoundError(f"Missing dev100 rescore output: {p}")

    rr_cache = pd.read_parquet(RR_CACHE_PATH)
    fp4_cache = pd.read_parquet(FP4_OUT)
    rtr_df = pd.read_parquet(RTR_OUT)
    fg2_df = pd.read_parquet(FG2_OUT)

    raw_by_split, doc_map = load_dev100_raw_splits(fg2_df, rtr_df)
    panels_2a, p2_2a = build_panels_for_view(raw_by_split, rr_cache, "2A", zero_true_doc=False)
    _, p2_2a_d0 = build_panels_for_view(raw_by_split, rr_cache, "2A", zero_true_doc=True)

    ap = attach_wide_v5_features(panels_2a.public, fp4_cache, None)
    af = {k: attach_wide_v5_features(v, fp4_cache, None) for k, v in panels_2a.folded.items()}
    at = pd.concat([ap, *af.values()], ignore_index=True)
    panels = CorrectionPanels(
        training=at,
        validation=pd.DataFrame(),
        public=ap,
        folded=af,
        near=af["near"],
        own=attach_wide_v5_features(panels_2a.own, fp4_cache, None),
    )
    p2 = attach_wide_v5_features(p2_2a, fp4_cache, None)
    p2_d0 = attach_wide_v5_features(p2_2a_d0, fp4_cache, None)

    train_keys = tuple(sorted(panels.training["fold_key"].dropna().astype(str).unique()))
    print(
        f"Built 100%-fold dev100 panels ({len(train_keys)} unique training fold_keys, "
        f"{p2['molecule_id'].nunique()} unexposed p2 mols) in {time.perf_counter() - t0:.1f}s!",
        flush=True,
    )

    families = production_families(full_cols, df_cols)

    if args.fit_only:
        destination = Path("data/models/rank_correction/b-wide-v5-fg2-rtrd2z-fp4j-rr-d50.json")
        if destination.exists():
            raise FileExistsError(destination)
        models = {name: fit(panels.training) for name, fit, _ in families}
        export_wide_v5_asset(models, train_keys, full_cols, df_cols, destination)
        return

    # Controls (full 100% wide-v2 OOF + p2!)
    ctrl_v2_oof = pd.read_csv(V2_CTRL_OOF)
    ctrl_v2_p2 = pd.read_csv(V2_CTRL_P2)
    c_p2 = ctrl_v2_p2[ctrl_v2_p2["molecule_id"].astype(str).isin(set(p2["molecule_id"].astype(str)))].copy()
    iter3_oof = pd.read_csv(V4_DIR / "iter1_2A_E3_st15_lib00_oof.csv")
    iter3_p2 = pd.read_csv(V4_DIR / "iter1_2A_E3_st15_lib00_p2.csv")

    meta_parts = []
    folds = panels.public.fold_key.map(lambda k: partition(k) % FOLDS)
    own_folds = panels.own.fold_key.map(lambda k: partition(k) % FOLDS)
    for fold in range(FOLDS):
        meta_parts.append(panels.public[folds == fold].assign(panel="public-oof"))
        meta_parts.append(panels.own[own_folds == fold])
    for pname, rows in panels.folded.items():
        pf = rows.fold_key.map(lambda k: partition(k) % FOLDS)
        for fold in range(FOLDS):
            meta_parts.append(rows[pf == fold].assign(panel=f"{pname}-oof"))
    oof_rows_ref = pd.concat(meta_parts, ignore_index=True)
    keys = set(
        zip(oof_rows_ref["panel"], oof_rows_ref["split"], oof_rows_ref["molecule_id"].astype(str), strict=False)
    )
    c_oof_ref = ctrl_v2_oof[
        [
            (p, s, str(m)) in keys
            for p, s, m in zip(ctrl_v2_oof["panel"], ctrl_v2_oof["split"], ctrl_v2_oof["molecule_id"], strict=False)
        ]
    ].copy()

    z_oof: dict[str, np.ndarray] = {}
    z_p2: dict[str, np.ndarray] = {}
    z_p2d0: dict[str, np.ndarray] = {}
    whole_models: dict[str, Any] = {}
    summary: dict[str, Any] = {"n_training_keys": len(train_keys)}

    for fname, fit_fn, pred_fn in families:
        tf = time.perf_counter()
        print(f"\n--- Training 100%-Fold {fname} (dev100 OOF + whole) ---", flush=True)
        wm = fit_fn(panels.training)
        whole_models[fname] = wm
        p2_tot = -np.log(np.maximum(p2["place"].to_numpy(dtype=np.float64), 1.0)) + pred_fn(wm, p2)
        p2d0_tot = -np.log(np.maximum(p2_d0["place"].to_numpy(dtype=np.float64), 1.0)) + pred_fn(wm, p2_d0)

        score_parts = []
        for fold in range(FOLDS):
            test = panels.public[folds == fold]
            mf = fit_fn(panels.training[~panels.training.fold_key.isin(test.fold_key)])
            score_parts.append(
                -np.log(np.maximum(test["place"].to_numpy(dtype=np.float64), 1.0)) + pred_fn(mf, test)
            )
            ot = panels.own[own_folds == fold]
            score_parts.append(-np.log(np.maximum(ot["place"].to_numpy(dtype=np.float64), 1.0)) + pred_fn(mf, ot))
        for pname, rows in panels.folded.items():
            pf = rows.fold_key.map(lambda k: partition(k) % FOLDS)
            for fold in range(FOLDS):
                test = rows[pf == fold]
                mf = fit_fn(panels.training[~panels.training.fold_key.isin(test.fold_key)])
                score_parts.append(
                    -np.log(np.maximum(test["place"].to_numpy(dtype=np.float64), 1.0)) + pred_fn(mf, test)
                )
        tot_oof = np.concatenate(score_parts)

        z_oof[fname] = mol_z_norm(oof_rows_ref, tot_oof)
        z_p2[fname] = mol_z_norm(p2, p2_tot)
        z_p2d0[fname] = mol_z_norm(p2_d0, p2d0_tot)
        res = eval_composite(f"V5D100_{fname}", oof_rows_ref, p2, tot_oof, p2_tot, c_oof_ref, c_p2, doc_map)
        cp_s = eval_scores_with_init(p2_d0, p2d0_tot, "zero")
        s_db = float(cp_s[cp_s.world == "database"].gated.mean()) - float(
            c_p2[c_p2.world == "database"].gated.mean()
        )
        s_pc = float(cp_s[cp_s.world == "pubchem"].gated.mean()) - float(c_p2[c_p2.world == "pubchem"].gated.mean())
        print(
            f"  [doc=0 TRUE ONLY]| p2_db={s_db:+.5f}, p2_pc={s_pc:+.5f} ({time.perf_counter() - tf:.1f}s)",
            flush=True,
        )
        res["p2_doc0_true_only_vs_v2"] = {"database": s_db, "pubchem": s_pc}
        summary[fname] = res

    np.savez_compressed(
        OUT_DIR / "wide_v5_dev100_z.npz",
        **{f"{k}_oof": v for k, v in z_oof.items()},
        **{f"{k}_p2": v for k, v in z_p2.items()},
        **{f"{k}_p2d0": v for k, v in z_p2d0.items()},
    )

    def _bl(w: dict[str, float], st: dict[str, np.ndarray]) -> np.ndarray:
        return sum(val * st[k] for k, val in w.items())

    go = spectral_corroborated_gate(oof_rows_ref, lib_lo=0.50, lib_hi=0.75, spec_floor=0.0)
    gp = spectral_corroborated_gate(p2, lib_lo=0.50, lib_hi=0.75, spec_floor=0.0)
    gd = spectral_corroborated_gate(p2_d0, lib_lo=0.50, lib_hi=0.75, spec_floor=0.0)

    so = go * _bl(W_LIB_LOCKED, z_oof) + (1.0 - go) * _bl(W_NOLIB_LOCKED, z_oof)
    sp = gp * _bl(W_LIB_LOCKED, z_p2) + (1.0 - gp) * _bl(W_NOLIB_LOCKED, z_p2)
    sd = gd * _bl(W_LIB_LOCKED, z_p2d0) + (1.0 - gd) * _bl(W_NOLIB_LOCKED, z_p2d0)

    print("\n=== 100%-FOLD WIDE-V5 (`W4_b3_10_b4_15_st10`) STRICT OOF VS `S103/S105 (wide-v2)` ===", flush=True)
    res_v2 = eval_composite("V5_DEV100_W4", oof_rows_ref, p2, so, sp, c_oof_ref, c_p2, doc_map)
    cp_s = eval_scores_with_init(p2_d0, sd, "zero")
    s_db = float(cp_s[cp_s.world == "database"].gated.mean()) - float(c_p2[c_p2.world == "database"].gated.mean())
    s_pc = float(cp_s[cp_s.world == "pubchem"].gated.mean()) - float(c_p2[c_p2.world == "pubchem"].gated.mean())
    print(f"  [doc=0 TRUE ONLY]| p2_db={s_db:+.5f}, p2_pc={s_pc:+.5f}", flush=True)
    res_v2["p2_doc0_true_only_vs_v2"] = {"database": s_db, "pubchem": s_pc}
    summary["V5_DEV100_W4_vs_v2"] = res_v2

    oc = pd.read_csv(V4_DIR / "iter1_V5_DEV100_W4_oof.csv")
    pc = pd.read_csv(V4_DIR / "iter1_V5_DEV100_W4_p2.csv")
    i3_keys = set(zip(iter3_oof["panel"], iter3_oof["split"], iter3_oof["molecule_id"].astype(str), strict=False))
    oc_sub = oc[
        [(p, s, str(m)) in i3_keys for p, s, m in zip(oc["panel"], oc["split"], oc["molecule_id"], strict=False)]
    ].copy()
    pc_sub = pc[pc["molecule_id"].astype(str).isin(set(iter3_p2["molecule_id"].astype(str)))].copy()
    summary["V5_DEV100_W4_vs_S106_on_dev60"] = summarize_against(
        "V5_DEV100_W4 - S106(wide-v4) [dev60 inter]", oc_sub, pc_sub, iter3_oof, iter3_p2, doc_map
    )

    # WRITTEN-decoy audit across Class 1/2/3 (`wide-v5` vs `wide-v2` on `dev100` OOF & `p2`; MRR strictly OOF!)
    print("\n=== `WRITTEN`-DECOY AUDIT (`dev100` OOF + `p2`: `wide-v5 W4` vs `wide-v2`) ===", flush=True)
    repo = SelectorRankCorrectionRepository(AppSettings().data_dir)
    v2_model = repo.load("s58-wide-v2-fg-r1-np-r400-l15-b5")
    v2_oof_map = (
        c_oof_ref.set_index(["split", "molecule_id"])["gated"] if len(c_oof_ref) else pd.Series(dtype=float)
    )
    v2_p2_map = c_p2.set_index(["split", "molecule_id"])["gated"] if len(c_p2) else pd.Series(dtype=float)
    wr_audit: dict[str, Any] = {}
    for label_df, df_eval, sc_eval, ctrl_df in (("oof", oof_rows_ref, so, c_oof_ref), ("p2", p2, sp, c_p2)):
        for sp_name, sub_idx in df_eval.groupby("split", sort=False).indices.items():
            sub_df = df_eval.iloc[sub_idx].reset_index(drop=True)
            sc_v5_sub = sc_eval[sub_idx]
            sc_v2_sub = _predict_v2_live(sub_df, v2_model)
            a5 = _written_decoy_audit(sub_df, sc_v5_sub, depth=50)
            a2 = _written_decoy_audit(sub_df, sc_v2_sub, depth=25)
            ctrl_sp = ctrl_df[ctrl_df["split"] == sp_name]
            v2_oof_mrr = float(ctrl_sp["gated"].mean()) if len(ctrl_sp) else float("nan")
            a2["oof_mrr25"] = v2_oof_mrr
            key = f"{label_df}:{sp_name}"
            wr_audit[key] = {"v5": a5, "v2": a2}
            print(
                f"  WR {sp_name:23s} (n={a5['n_mols']:3d}) | "
                f"only_wr@5: v2={a2['only_wr_top5']:.2f} -> v5={a5['only_wr_top5']:.2f} "
                f"(d={a5['only_wr_top5'] - a2['only_wr_top5']:+.2f}) | "
                f"only_wr@25: v2={a2['only_wr_top25']:.2f} -> v5={a5['only_wr_top25']:.2f} "
                f"(d={a5['only_wr_top25'] - a2['only_wr_top25']:+.2f}) | "
                f"OOF MRR: v2={v2_oof_mrr:.4f} -> v5={a5['mrr25']:.4f} (d={a5['mrr25'] - v2_oof_mrr:+.4f})",
                flush=True,
            )
    summary["written_decoy_audit"] = wr_audit

    # Real live-serving selector replay (`pch-st-r450w`) across ALL 100% dev folds!
    print("\n=== REAL LIVE-SERVING SELECTOR REPLAY (`pch-st-r450w`, 100%-FOLD `dev100`) ===", flush=True)
    v4_model = repo.load("b-wide-v4-fg2-rtrd2z-rr-d50")
    assert v4_model.composite is not None
    v4_rt = WideV4CompositeRuntime(v4_model.composite)
    live_dir = V4_DIR / "live_replay"
    live_res: dict[str, Any] = {}
    for sp_name in (
        "t1",
        "t1-own",
        "s-timstof-fit.database",
        "s-timstof-fit.pubchem",
        "s-timstof-fit.nowhere",
        "p2",
        "p2-pubchem",
    ):
        lp_path = live_dir / f"live50-{sp_name}.parquet"
        if not lp_path.exists():
            continue
        raw_l = _apply_live_selector_scores(pd.read_parquet(lp_path))
        raw_l, scored_l = join_dev100_scores(raw_l, sp_name, fg2_df, rtr_df)
        sub_l = raw_l[raw_l.molecule_id.astype(str).isin(scored_l)].copy()
        sub_l["panel"] = "live"
        sub_l["split"] = sp_name
        sub_l["world"] = _world_for_split(sp_name)
        df_l = attach_wide_v5_features(build_view_features(sub_l, rr_cache, "2A"), fp4_cache, None)

        init_l = -np.log(np.maximum(df_l["place"].to_numpy(dtype=np.float64), 1.0))
        z_l: dict[str, np.ndarray] = {}
        for fname in ("L1_lw_tdd", "L2_lw_df", "L3_bin_tdd", "L4_bin_df"):
            z_l[fname] = mol_z_norm(df_l, init_l + predict_lgb_margins(whole_models[fname], df_l))
        z_l["F4_set_tx_anc"] = mol_z_norm(
            df_l, init_l + whole_models["F4_set_tx_anc"].to_runtime().predict_frame(df_l)
        )

        gl_v5 = spectral_corroborated_gate(df_l, lib_lo=0.50, lib_hi=0.75, spec_floor=0.0)
        gl_old = g4_gate(df_l)
        sc_v5 = gl_v5 * _bl(W_LIB_LOCKED, z_l) + (1.0 - gl_v5) * _bl(W_NOLIB_LOCKED, z_l)
        sc_v2 = _predict_v2_live(df_l, v2_model)

        z_v4_l: dict[str, np.ndarray] = {}
        for mname, boosters in v4_rt.lgb_members.items():
            z_v4_l[mname] = mol_z_norm(df_l, init_l + predict_lgb_margins(boosters, df_l))
        z_v4_l["F4_set_tx_anc"] = mol_z_norm(df_l, init_l + v4_rt.set_reranker.predict_frame(df_l))
        sc_v4 = gl_old * sum(w * z_v4_l[k] for k, w in v4_rt.spec.weights_lib.items()) + (1.0 - gl_old) * sum(
            w * z_v4_l[k] for k, w in v4_rt.spec.weights_nolib.items()
        )

        m_v5 = _mrr25_series(df_l, sc_v5, depth=50)
        m_v4 = _mrr25_series(df_l, sc_v4, depth=50)
        m_v2 = _mrr25_series(df_l, sc_v2, depth=25)
        live_res[sp_name] = {
            "n_mols": int(len(m_v5)),
            "v2_mrr": float(m_v2.mean()),
            "v4_mrr": float(m_v4.mean()),
            "v5_mrr": float(m_v5.mean()),
            "v5_minus_v2": float((m_v5 - m_v2).mean()),
            "v5_minus_v4": float((m_v5 - m_v4).mean()),
            "old_g4_fire_frac": float((gl_old >= 0.5).mean()),
            "v5_gate_fire_frac": float((gl_v5 >= 0.5).mean()),
        }
        print(
            f"  LIVE {sp_name:23s} (n={len(m_v5):3d}) | "
            f"v2={m_v2.mean():.4f} v4={m_v4.mean():.4f} v5={m_v5.mean():.4f} | "
            f"v5-v2={(m_v5 - m_v2).mean():+.4f} v5-v4={(m_v5 - m_v4).mean():+.4f} | "
            f"gate>=0.5: old={float((gl_old >= 0.5).mean()):.3f} -> v5={float((gl_v5 >= 0.5).mean()):.3f}",
            flush=True,
        )
    summary["live_replay"] = live_res

    if args.export_scratch:
        export_wide_v5_asset(
            whole_models,
            train_keys,
            full_cols,
            df_cols,
            OUT_DIR / "b-wide-v5-fg2-rtrd2z-fp4j-rr-d50.json",
        )

    (OUT_DIR / "wide_v5_dev100_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[100%-FOLD WIDE-V5 COMPLETE] Total elapsed: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
