"""CASMI refit chooser v2 everything."""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np

from src.candidates.record_chooser import (
    GBDT_CHOOSER_FEATURES as GBDT_CHOOSER_V2_FEATURES,
    ChooserMatches,
    GbdtChooserMetadata,
    GbdtPubchemChooser,
    build_chooser_features,
    chosen_order,
    precut_pubchem_indices,
    quota_union_order,
    train_gbdt_chooser,
)
from src.pipeline.submission.privacy_check import check_text_privacy
from src.pipeline.submission.privacy_check import check_text_privacy as _scan_text_strict

# The serving version names the 21-column schema GBDT_CHOOSER_FEATURES.
DATA_DIR = Path("data")
CACHE_DEV_1504 = Path("data/scratch/chooser_v2_dev_1504_fpsep.pkl")
CACHE_CONF_975 = Path("data/scratch/chooser_v2_conf_975_fpsep.pkl")
OUT_MODEL = DATA_DIR / "models" / "pubchem_chooser" / "gbdt-pubchem-chooser-v2-everything.json"
OUT_SUMMARY = Path("data/scratch/gbdt_chooser_v2_refit_summary.json")

FROZEN_V2_CFG = {
    "precut_limit": 700,
    "precut_sep_weight": 0.50,
    "precut_rte_floor": 250,
    "precut_sep_floor": 150,
    "chooser_doc_quota": 25,
    "order_blend_alpha": 0.25,
    "temperature": 2.5,
    "seeds": (0, 1, 2, 3, 4),
    "num_boost_round": 150,
    "num_leaves": 15,
    "min_data_in_leaf": 100,
    "learning_rate": 0.04,
    "lambda_l2": 10.0,
    "query_subsample": 0.8,
}


def _prepare_v2(
    rec: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if rec["empty"] or len(rec["rte"]) == 0:
        return (
            np.zeros((0, len(GBDT_CHOOSER_V2_FEATURES)), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0),
            np.zeros(0),
            np.zeros(0),
            np.zeros(0),
            [],
        )
    k = min(1500, len(rec["rte"]))
    if k > FROZEN_V2_CFG["precut_limit"]:
        sel = precut_pubchem_indices(
            rec["rte"][:k],
            rec["fp_sep"][:k],
            FROZEN_V2_CFG["precut_limit"],
            sep_weight=FROZEN_V2_CFG["precut_sep_weight"],
            rte_floor=FROZEN_V2_CFG["precut_rte_floor"],
            sep_floor=FROZEN_V2_CFG["precut_sep_floor"],
            keys=rec["keys"][:k],
        )
    else:
        sel = np.arange(k, dtype=np.int64)
    rte = rec["rte"][:k][sel]
    fg = rec["fg"][:k][sel]
    doc = rec["doc"][:k][sel]
    fp_sep = rec["fp_sep"][:k][sel]
    keys = [rec["keys"][int(i)] for i in sel]
    y = rec["y"][:k][sel]
    X = build_chooser_features(
        rte,
        fg_record_match=fg if np.isfinite(fg).any() else None,
        documentation=doc,
        fp_separation=(fp_sep if np.isfinite(fp_sep).any() else None),
        has_direct_ion=rec["has_direct"],
        few_peaks=rec["few_peaks"],
        neutral_mass=rec["neutral_mass"],
    )
    return X, y, rte, fg, doc, fp_sep, keys


def main() -> None:
    t0 = time.perf_counter()
    with CACHE_DEV_1504.open("rb") as fh:
        dev_data = pickle.load(fh)
    with CACHE_CONF_975.open("rb") as fh:
        conf_data = pickle.load(fh)

    train_splits = ("t2-far-pubchem", "cal500", "s-public")
    Xs, ys, sizes, weights = [], [], [], []
    sample_recs = []
    counts_by_split = {}
    for sp in train_splits:
        all_recs = list(dev_data[sp]) + list(conf_data[sp])
        counts_by_split[sp] = len(all_recs)
        for rec in all_recs:
            X, y, rte, fg, doc, fp_sep, keys = _prepare_v2(rec)
            if len(y) == 0:
                continue
            Xs.append(X)
            ys.append(y)
            sizes.append(len(y))
            weights.append(1.5 if sp == "cal500" else 1.0)
            if len(sample_recs) < 50:
                sample_recs.append((rec, X, rte, fg, doc, fp_sep, keys))

    print(
        f"Training v2-everything across folds 0..4: {counts_by_split} (active lists={len(sizes)}, rows={sum(sizes):,})",
        flush=True,
    )
    model = train_gbdt_chooser(
        np.vstack(Xs),
        np.concatenate(ys),
        sizes,
        query_weights=np.array(weights, dtype=np.float64),
        features=GBDT_CHOOSER_V2_FEATURES,
        train_docfree_twin=True,
        objective="listwise",
        temperature=FROZEN_V2_CFG["temperature"],
        order_blend_alpha=FROZEN_V2_CFG["order_blend_alpha"],
        seeds=FROZEN_V2_CFG["seeds"],
        num_boost_round=FROZEN_V2_CFG["num_boost_round"],
        num_leaves=FROZEN_V2_CFG["num_leaves"],
        min_data_in_leaf=FROZEN_V2_CFG["min_data_in_leaf"],
        learning_rate=FROZEN_V2_CFG["learning_rate"],
        lambda_l2=FROZEN_V2_CFG["lambda_l2"],
        query_subsample=FROZEN_V2_CFG["query_subsample"],
        num_threads=2,
    )

    meta = GbdtChooserMetadata(
        features=GBDT_CHOOSER_V2_FEATURES,
        num_boost_round=FROZEN_V2_CFG["num_boost_round"],
        num_leaves=FROZEN_V2_CFG["num_leaves"],
        seeds=FROZEN_V2_CFG["seeds"],
        notes="v2 PC700(f=250/150,w=0.50) tri-modal normalized fp_sep, tau=2.5, b=5 Python query-bagged, true doc-free twin, q=25 order_blend_alpha=0.25",
    )
    model.save(OUT_MODEL, meta)
    raw_bytes = OUT_MODEL.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    # Cold-load parity + live-vs-offline parity + latency verification
    loaded = GbdtPubchemChooser.load(OUT_MODEL)
    assert loaded.features == GBDT_CHOOSER_V2_FEATURES
    assert loaded.has_docfree
    assert loaded.order_blend_alpha == FROZEN_V2_CFG["order_blend_alpha"]

    max_diff_da = 0.0
    max_diff_df = 0.0
    t_lat = 0.0
    for rec, X, rte, fg, doc, fp_sep, keys in sample_recs:
        t1 = time.perf_counter()
        da_ld = loaded.score_matrix(X, feature_names=GBDT_CHOOSER_V2_FEATURES)
        df_ld = loaded.score_docfree_matrix(X, feature_names=GBDT_CHOOSER_V2_FEATURES)
        t_lat += time.perf_counter() - t1
        da_mem = model.score_matrix(X, feature_names=GBDT_CHOOSER_V2_FEATURES)
        df_mem = model.score_docfree_matrix(X, feature_names=GBDT_CHOOSER_V2_FEATURES)
        max_diff_da = max(max_diff_da, float(np.max(np.abs(da_mem - da_ld))))
        max_diff_df = max(max_diff_df, float(np.max(np.abs(df_mem - df_ld))))
        # Live chosen_order vs offline quota_union_order parity
        matches = ChooserMatches(
            fg if np.isfinite(fg).any() else np.full(len(rte), np.nan),
            made=0,
            gbdt_chooser=loaded,
            context_features={
                "documentation": doc,
                "fp_separation": fp_sep if np.isfinite(fp_sep).any() else None,
                "has_direct_ion": rec["has_direct"],
                "few_peaks": rec["few_peaks"],
                "neutral_mass": rec["neutral_mass"],
            },
        )
        ord_live = chosen_order(rte, matches, weight=0.5, pooled=250, doc_quota=25, keys=keys)
        ord_off = quota_union_order(
            df_ld, da_ld, pooled=250, doc_quota=25, keys=keys, order_blend_alpha=FROZEN_V2_CFG["order_blend_alpha"]
        )
        np.testing.assert_array_equal(ord_live, ord_off)

    assert max_diff_da == 0.0 and max_diff_df == 0.0

    text = raw_bytes.decode("utf-8")
    v_repo = check_text_privacy(text, label=str(OUT_MODEL))
    v_strict = _scan_text_strict(text, label=str(OUT_MODEL))
    assert not v_repo, f"Privacy violations (check_text_privacy): {v_repo}"
    assert not v_strict, f"Privacy violations (_scan_text_strict): {v_strict}"

    ms_mol = 1000.0 * t_lat / max(len(sample_recs), 1)
    summary = {
        "artifact": str(OUT_MODEL),
        "sha256": sha256,
        "bytes": len(raw_bytes),
        "counts_by_split": counts_by_split,
        "total_lists": len(sizes),
        "total_rows": int(sum(sizes)),
        "cold_load_max_abs_diff_da": max_diff_da,
        "cold_load_max_abs_diff_df": max_diff_df,
        "live_vs_offline_order_exact": True,
        "cpu_ms_per_mol": round(ms_mol, 3),
        "privacy_violations": 0,
        "frozen_v2_cfg": FROZEN_V2_CFG,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
