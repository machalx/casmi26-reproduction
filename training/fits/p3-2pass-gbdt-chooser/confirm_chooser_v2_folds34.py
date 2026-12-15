"""CASMI confirm chooser v2 folds34."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cli.fit_pubchem_vote import partition
from src.candidates.mass_evidence import mass_evidence
from src.candidates.record_chooser import (
    DIRECT_ADDUCTS,
    GBDT_CHOOSER_FEATURES as GBDT_CHOOSER_V2_FEATURES,
    FP_SEP_CHOOSER_FEATURES,
    build_chooser_features,
    precut_pubchem_indices,
    quota_union_order,
    train_gbdt_chooser,
)
from src.candidates.repository.documented_structure_repository import DocumentedStructureRepository
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.evaluation.b_panel import DEVELOPMENT_FOLDS, Stage, panel_fold, panel_stage
from src.evaluation.repository.kept_pool_repository import KeptPoolRepository
from src.fingerprint.predictor import NetworkFingerprintPredictor
from src.fingerprint.repository.fingerprint_model_repository import FingerprintModelRepository
from src.joint.fingerprint_scorer import FingerprintSeparationScorer

# The serving version names the 21-column schema GBDT_CHOOSER_FEATURES.
GBDT_CHOOSER_FEATURES = tuple(k for k in GBDT_CHOOSER_V2_FEATURES if k not in FP_SEP_CHOOSER_FEATURES)
DATA_DIR = Path("data")
CACHE_DEV_1504 = Path("data/scratch/chooser_v2_dev_1504_fpsep.pkl")
CACHE_CONF_975 = Path("data/scratch/chooser_v2_conf_975_fpsep.pkl")
OUT_JSON = Path("data/scratch/chooser_v2_confirm_folds34_report.json")
EVAL_SPLITS = ("t2-far-pubchem", "cal500", "250-p2", "s-public", "o-new-held")

# FROZEN ITERATION 3 DEV WINNER (ZERO TUNING ON CONFIRMATION FOLDS!)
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


def _paired_stat(a: np.ndarray, b: np.ndarray) -> dict:
    diff = b - a
    n = len(diff)
    delta = float(diff.mean()) if n else 0.0
    se = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "a": round(float(a.mean()), 5) if n else 0.0,
        "b": round(float(b.mean()), 5) if n else 0.0,
        "delta": round(delta, 5),
        "se": round(se, 5),
        "z": round(delta / se, 2) if se > 0 else 0.0,
        "better": int((diff > 1e-12).sum()),
        "worse": int((diff < -1e-12).sum()),
    }


def _score_order(scores: np.ndarray) -> np.ndarray:
    return (
        np.zeros(0, dtype=np.int64)
        if len(scores) == 0
        else np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")
    )


def _eval_orders(orders_by_mol: list[np.ndarray], y_by_mol: list[np.ndarray]) -> dict[str, np.ndarray]:
    n = len(y_by_mol)
    r25 = np.zeros(n, dtype=np.float64)
    r100 = np.zeros(n, dtype=np.float64)
    r250 = np.zeros(n, dtype=np.float64)
    for i, (order, y) in enumerate(zip(orders_by_mol, y_by_mol, strict=True)):
        if len(y) == 0 or y.sum() <= 0 or len(order) == 0:
            continue
        pos = np.flatnonzero(y[order] > 0.5)
        if len(pos):
            rk = int(pos[0]) + 1
            r25[i] = 1.0 if rk <= 25 else 0.0
            r100[i] = 1.0 if rk <= 100 else 0.0
            r250[i] = 1.0 if rk <= 250 else 0.0
    return {"r25": r25, "r100": r100, "r250": r250}


def _true_has_zero_doc(rec: dict) -> bool:
    if rec["empty"] or len(rec["y"]) == 0:
        return False
    pos = np.flatnonzero(rec["y"] > 0.5)
    return bool(len(pos) and float(np.max(rec["doc"][pos])) <= 0.0)


def _extract_conf_splits() -> dict[str, list[dict]]:
    if CACHE_CONF_975.exists():
        with CACHE_CONF_975.open("rb") as fh:
            return pickle.load(fh)

    torch.set_num_threads(4)
    keyer = ConnectivityKeyer()
    repo = KeptPoolRepository(DATA_DIR)
    documented = DocumentedStructureRepository(DATA_DIR).load()

    fit_kept = repo.load_without_pools("FF-NP-ORG", "s-timstof-fit.pubchem")
    fit_ids = sorted({m.molecule_id for m in fit_kept.molecules}, key=partition)
    assert len(fit_ids) == 750
    fresh_250 = set(fit_ids[:250])
    cal500_ids = set(fit_ids[250:])

    sep_net = FingerprintModelRepository(DATA_DIR).load("pt-fp-sep", torch.device("cpu"))
    assert not getattr(sep_net, "trained_on_everything", False), "Refusing -all/-everything separation model!"
    fp = StructureFingerprinter(2, 4096)
    sep_scorer = FingerprintSeparationScorer(
        fp, NetworkFingerprintPredictor(sep_net, torch.device("cpu")), sep_net.config.adducts
    )

    split_specs = [
        ("t2-far-pubchem", "FF-NP-FAR-sep", "t2-far-pubchem", None, True),
        ("cal500", "FF-NP-ORG", "s-timstof", cal500_ids, True),
        ("250-p2", "FF-NP-250-sep", "p2-pubchem", None, True),
        ("s-public", "FF-NP-SPUB-sep", "s-public", None, True),
        ("o-new-held", "FS-PCH-twin-r450w-ONEW-held", "o-new-held", None, False),
    ]

    conf_data: dict[str, list[dict]] = {}
    for label, run_id, split, allowed, use_rt in split_specs:
        kept = repo.load_without_pools(run_id, split)
        mol_meta, mol_objs = {}, {}
        for m in kept.molecules:
            if allowed is not None and m.molecule_id not in allowed:
                continue
            if label == "cal500":
                assert m.molecule_id not in fresh_250
            tck = keyer.key(m.true_smiles)
            if not tck:
                continue
            fold = panel_fold(tck)
            if panel_stage(fold) != Stage.CONFIRMATION:
                continue
            specs = m.spectra
            mol_meta[m.molecule_id] = {
                "true_ck": tck,
                "fold": fold,
                "has_direct": 1.0 if any(s.adduct in DIRECT_ADDUCTS for s in specs) else 0.0,
                "few_peaks": float(np.mean([1.0 if len(s.mzs) < 5 else 0.0 for s in specs])) if specs else 0.0,
                "neutral_mass": float(mass_evidence(m).neutral_mass),
            }
            mol_objs[m.molecule_id] = m

        sp_path = DATA_DIR / "validation/runs" / run_id / split / "stage_proposals.parquet"
        df = pd.read_parquet(sp_path)
        df = df[(df["group"] == "pubchem") & (df["molecule_id"].isin(mol_meta))].copy()
        by_mid = {mid: grp for mid, grp in df.groupby("molecule_id", sort=False)}

        recs = []
        t_sep = 0.0
        for mid, meta in sorted(mol_meta.items()):
            grp = by_mid.get(mid)
            if grp is None:
                recs.append(
                    {
                        "molecule_id": mid,
                        "split": split,
                        **meta,
                        "empty": True,
                        "keys": [],
                        "rte": np.zeros(0, dtype=np.float64),
                        "fg": np.zeros(0, dtype=np.float64),
                        "doc": np.zeros(0, dtype=np.float64),
                        "fp_sep": np.zeros(0, dtype=np.float64),
                        "y": np.zeros(0, dtype=np.float32),
                    }
                )
                continue

            sel_df = grp[grp["stage"] == "selected"].drop_duplicates("identity", keep="first")
            cho_df = grp[grp["stage"] == "chosen"].drop_duplicates("identity", keep="first")
            rt_df = grp[grp["stage"] == "round-trip"].drop_duplicates("identity", keep="first")

            sel_map = dict(zip(sel_df["identity"].astype(str), sel_df["score"].astype(float), strict=True))
            cho_map = dict(zip(cho_df["identity"].astype(str), cho_df["score"].astype(float), strict=True))
            rt_map = dict(zip(rt_df["identity"].astype(str), rt_df["score"].astype(float), strict=True))

            smi_map = {}
            for sub_df in (rt_df, sel_df, cho_df):
                for k, smi in zip(sub_df["identity"].astype(str), sub_df["smiles"].astype(str), strict=True):
                    if k not in smi_map:
                        smi_map[k] = smi

            has_rt = len(rt_df) > 0 and use_rt
            primary_keys = list(rt_df["identity"].astype(str)) if has_rt else list(sel_df["identity"].astype(str))
            seen = set(primary_keys)
            extra_keys = [k for k in sel_df["identity"].astype(str) if k not in seen] if has_rt else []
            all_keys = primary_keys + extra_keys
            all_smiles = [smi_map[k] for k in all_keys]

            n = len(all_keys)
            rte_arr = np.full(n, np.nan, dtype=np.float64)
            sel_arr = np.full(n, np.nan, dtype=np.float64)
            fg_arr = np.full(n, np.nan, dtype=np.float64)
            doc_arr = np.zeros(n, dtype=np.float64)
            y = np.zeros(n, dtype=np.float32)

            tck = meta["true_ck"]
            for i, k in enumerate(all_keys):
                if k in rt_map:
                    rte_arr[i] = rt_map[k]
                if k in sel_map:
                    sel_arr[i] = sel_map[k]
                if k in cho_map and k in sel_map:
                    fg_arr[i] = max(0.0, (cho_map[k] - sel_map[k]) / 0.5)
                d = documented.documentation_of(k)
                if d is not None:
                    doc_arr[i] = float(d)
                if k[:14] == tck:
                    y[i] = 1.0

            if has_rt:
                primary_score = rte_arr.copy()
                miss = ~np.isfinite(primary_score)
                if miss.any() and np.isfinite(primary_score).any():
                    floor = float(np.nanmin(primary_score)) - 0.5
                    primary_score[miss] = floor + 0.5 * np.nan_to_num(sel_arr[miss], nan=0.0)
            else:
                primary_score = sel_arr.copy()

            t0 = time.perf_counter()
            fp_sep = (
                np.asarray(sep_scorer.scores(mol_objs[mid].spectra, all_smiles), dtype=np.float64)
                if n
                else np.zeros(0)
            )
            t_sep += time.perf_counter() - t0

            recs.append(
                {
                    "molecule_id": mid,
                    "split": split,
                    **meta,
                    "empty": False,
                    "keys": all_keys,
                    "rte": primary_score,
                    "fg": fg_arr,
                    "doc": doc_arr,
                    "fp_sep": fp_sep,
                    "y": y,
                    "has_rt": has_rt,
                }
            )
        conf_data[label] = recs
        print(
            f"  [conf-975] {label:16s}: n={len(recs):3d}, sep_avg={1000.0 * t_sep / max(len(recs), 1):.1f} ms/mol",
            flush=True,
        )

    with CACHE_CONF_975.open("wb") as fh:
        pickle.dump(conf_data, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return conf_data


def _prepare(
    rec: dict,
    *,
    proposed: int,
    precut_limit: int | None,
    include_fp_sep: bool,
    include_v2: bool,
    zero_doc: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    ncols = len(GBDT_CHOOSER_V2_FEATURES) if include_v2 else len(GBDT_CHOOSER_FEATURES)
    if rec["empty"] or len(rec["rte"]) == 0:
        return np.zeros((0, ncols), dtype=np.float32), np.zeros(0, dtype=np.float32), np.zeros(0), np.zeros(0), []
    k = min(proposed, len(rec["rte"]))
    if precut_limit is not None and k > precut_limit:
        sel = precut_pubchem_indices(
            rec["rte"][:k],
            rec["fp_sep"][:k],
            precut_limit,
            sep_weight=FROZEN_V2_CFG["precut_sep_weight"],
            rte_floor=FROZEN_V2_CFG["precut_rte_floor"],
            sep_floor=FROZEN_V2_CFG["precut_sep_floor"],
            keys=rec["keys"][:k],
        )
    else:
        sel = np.arange(k, dtype=np.int64)
    rte = rec["rte"][:k][sel]
    fg = rec["fg"][:k][sel]
    doc = np.zeros(len(sel), dtype=np.float64) if zero_doc else rec["doc"][:k][sel]
    fp_sep = rec["fp_sep"][:k][sel]
    keys = [rec["keys"][int(i)] for i in sel]
    y = rec["y"][:k][sel]
    X = build_chooser_features(
        rte,
        fg_record_match=fg if np.isfinite(fg).any() else None,
        documentation=doc,
        fp_separation=(fp_sep if (include_fp_sep and np.isfinite(fp_sep).any()) else None),
        has_direct_ion=rec["has_direct"],
        few_peaks=rec["few_peaks"],
        neutral_mass=rec["neutral_mass"],
    )
    if not include_v2:
        X = X[:, [i for i, key in enumerate(GBDT_CHOOSER_V2_FEATURES) if key in GBDT_CHOOSER_FEATURES]]
    return X, y, rte, fg, keys


def main() -> None:
    t0 = time.perf_counter()
    with CACHE_DEV_1504.open("rb") as fh:
        dev_data = pickle.load(fh)
    print("=== Extracting sealed confirmation folds {3, 4} (n=975) with held-out pt-fp-sep ===", flush=True)
    conf_data = _extract_conf_splits()

    total_conf = sum(len(conf_data[sp]) for sp in EVAL_SPLITS)
    assert total_conf == 975, f"Expected 975 sealed confirmation molecules, got {total_conf}"

    # Verify ZERO connectivity-key overlap between training (dev folds 0-2) and confirmation (folds 3-4)!
    train_splits = ("t2-far-pubchem", "cal500", "s-public")
    train_cks = {r["true_ck"] for sp in train_splits for r in dev_data[sp]}
    conf_cks = {r["true_ck"] for sp in EVAL_SPLITS for r in conf_data[sp]}
    overlap = train_cks & conf_cks
    assert not overlap, f"FATAL LEAK: {len(overlap)} connectivity keys overlap between dev and confirmation!"
    print(
        f"Verified 0 connectivity-key overlap: {len(train_cks)} train keys vs {len(conf_cks)} sealed conf keys (n={total_conf} mols)."
    )

    # Fit frozen v1 (1500) and frozen v2 (PC700 f=250/150 w=0.50, v2-norm, tau=2.5, b=5, q=25, a=0.25) STRICTLY on dev folds {0, 1, 2}!
    def _build_train_arrays(precut_limit: int | None, include_fp_sep: bool, include_v2: bool):
        Xs, ys, sizes, weights = [], [], [], []
        for sp in train_splits:
            for rec in dev_data[sp]:
                assert rec["fold"] in DEVELOPMENT_FOLDS
                X, y, _, _, _ = _prepare(
                    rec,
                    proposed=1500,
                    precut_limit=precut_limit,
                    include_fp_sep=include_fp_sep,
                    include_v2=include_v2,
                )
                if len(y) == 0:
                    continue
                Xs.append(X)
                ys.append(y)
                sizes.append(len(y))
                weights.append(1.5 if sp == "cal500" else 1.0)
        return np.vstack(Xs), np.concatenate(ys), sizes, np.array(weights, dtype=np.float64)

    X_tr_v1, y_tr_v1, sz_tr_v1, w_tr_v1 = _build_train_arrays(None, False, False)
    m_v1 = train_gbdt_chooser(
        X_tr_v1,
        y_tr_v1,
        sz_tr_v1,
        query_weights=w_tr_v1,
        features=GBDT_CHOOSER_FEATURES,
        train_docfree_twin=False,
        objective="listwise",
        temperature=1.0,
        seeds=(0, 1, 2),
        num_boost_round=150,
        num_leaves=15,
        min_data_in_leaf=100,
        learning_rate=0.04,
        lambda_l2=10.0,
        query_subsample=0.8,
        num_threads=2,
    )

    X_tr_v2, y_tr_v2, sz_tr_v2, w_tr_v2 = _build_train_arrays(FROZEN_V2_CFG["precut_limit"], True, True)
    m_v2 = train_gbdt_chooser(
        X_tr_v2,
        y_tr_v2,
        sz_tr_v2,
        query_weights=w_tr_v2,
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

    # Evaluate ONCE on sealed confirmation folds {3, 4} (n=975)!
    eval_res = {"scalar_0.5": {}, "v1_1500": {}, "v2_pc700": {}}
    t_v1 = t_v2 = 0.0
    n_sc = 0
    fg_vol_v1 = fg_vol_v2 = 0

    for sp in EVAL_SPLITS:
        recs = conf_data[sp]
        doc0_mask = np.array([_true_has_zero_doc(r) for r in recs], dtype=bool)
        ord_sc, ord_v1, ord_v1_d0, ord_v2, ord_v2_d0 = [], [], [], [], []
        y_1500, y_pc700 = [], []
        for rec in recs:
            X1, y1, rte1, fg1, _ = _prepare(
                rec, proposed=1500, precut_limit=None, include_fp_sep=False, include_v2=False, zero_doc=False
            )
            X1_0, _, _, _, _ = _prepare(
                rec, proposed=1500, precut_limit=None, include_fp_sep=False, include_v2=False, zero_doc=True
            )
            X2, y2, _, _, keys2 = _prepare(
                rec,
                proposed=1500,
                precut_limit=FROZEN_V2_CFG["precut_limit"],
                include_fp_sep=True,
                include_v2=True,
                zero_doc=False,
            )
            X2_0, _, _, _, _ = _prepare(
                rec,
                proposed=1500,
                precut_limit=FROZEN_V2_CFG["precut_limit"],
                include_fp_sep=True,
                include_v2=True,
                zero_doc=True,
            )
            y_1500.append(y1)
            y_pc700.append(y2)
            fg_vol_v1 += len(y1)
            fg_vol_v2 += len(y2)

            if len(rte1) == 0:
                ord_sc.append(np.zeros(0, dtype=np.int64))
                ord_v1.append(np.zeros(0, dtype=np.int64))
                ord_v1_d0.append(np.zeros(0, dtype=np.int64))
                ord_v2.append(np.zeros(0, dtype=np.int64))
                ord_v2_d0.append(np.zeros(0, dtype=np.int64))
                continue

            sc_arr = rte1 + 0.5 * np.nan_to_num(fg1, nan=0.0) if np.isfinite(fg1).any() else rte1
            ord_sc.append(_score_order(sc_arr))

            ts = time.perf_counter()
            s_v1 = m_v1.score_matrix(X1, feature_names=GBDT_CHOOSER_FEATURES)
            t_v1 += time.perf_counter() - ts
            ord_v1.append(_score_order(s_v1))
            ord_v1_d0.append(_score_order(m_v1.score_matrix(X1_0, feature_names=GBDT_CHOOSER_FEATURES)))

            ts2 = time.perf_counter()
            da_v2 = m_v2.score_matrix(X2, feature_names=GBDT_CHOOSER_V2_FEATURES)
            df_v2 = m_v2.score_docfree_matrix(X2, feature_names=GBDT_CHOOSER_V2_FEATURES)
            t_v2 += time.perf_counter() - ts2
            n_sc += 1
            ord_v2.append(
                quota_union_order(
                    df_v2,
                    da_v2,
                    pooled=250,
                    doc_quota=FROZEN_V2_CFG["chooser_doc_quota"],
                    keys=keys2,
                    order_blend_alpha=FROZEN_V2_CFG["order_blend_alpha"],
                )
            )
            da_v2_0 = m_v2.score_matrix(X2_0, feature_names=GBDT_CHOOSER_V2_FEATURES)
            df_v2_0 = m_v2.score_docfree_matrix(X2_0, feature_names=GBDT_CHOOSER_V2_FEATURES)
            ord_v2_d0.append(
                quota_union_order(
                    df_v2_0,
                    da_v2_0,
                    pooled=250,
                    doc_quota=FROZEN_V2_CFG["chooser_doc_quota"],
                    keys=keys2,
                    order_blend_alpha=FROZEN_V2_CFG["order_blend_alpha"],
                )
            )

        ev_sc = _eval_orders(ord_sc, y_1500)
        ev_v1 = _eval_orders(ord_v1, y_1500)
        ev_v1_0 = _eval_orders(ord_v1_d0, y_1500)
        ev_v2 = _eval_orders(ord_v2, y_pc700)
        ev_v2_0 = _eval_orders(ord_v2_d0, y_pc700)
        eval_res["scalar_0.5"][sp] = {**ev_sc, "r250_d0s": ev_sc["r250"], "doc0_mask": doc0_mask}
        eval_res["v1_1500"][sp] = {**ev_v1, "r250_d0s": ev_v1_0["r250"], "doc0_mask": doc0_mask}
        eval_res["v2_pc700"][sp] = {**ev_v2, "r250_d0s": ev_v2_0["r250"], "doc0_mask": doc0_mask}

    print("\n" + "=" * 145)
    print("SINGLE FROZEN SEALED CONFIRMATION READ — FOLDS {3, 4} (n = 975, ZERO TUNING!)")
    print("=" * 145)
    print(
        f"{'Split':18s} | {'n':>3s} | {'sc0.5 R250':>10s} | {'v1 R250':>7s} | {'v2 R250':>7s} | "
        f"{'v2-v1 R250 (SE, B/W)':>22s} | {'v2-sc0.5 R250 (SE, B/W)':>23s} | {'v1 R25':>6s} | {'v2 R25':>6s} | {'v2-v1 R25 (SE)':>15s}"
    )
    print("-" * 145)

    out_splits = {}
    for sp in (*EVAL_SPLITS, "ALL_975", "TRUE_DOC0", "DOC0_STRESS"):
        if sp == "ALL_975":
            sc250 = np.concatenate([eval_res["scalar_0.5"][s]["r250"] for s in EVAL_SPLITS])
            v1_250 = np.concatenate([eval_res["v1_1500"][s]["r250"] for s in EVAL_SPLITS])
            v2_250 = np.concatenate([eval_res["v2_pc700"][s]["r250"] for s in EVAL_SPLITS])
            v1_25 = np.concatenate([eval_res["v1_1500"][s]["r25"] for s in EVAL_SPLITS])
            v2_25 = np.concatenate([eval_res["v2_pc700"][s]["r25"] for s in EVAL_SPLITS])
        elif sp == "TRUE_DOC0":
            sc250 = np.concatenate(
                [eval_res["scalar_0.5"][s]["r250"][eval_res["v1_1500"][s]["doc0_mask"]] for s in EVAL_SPLITS]
            )
            v1_250 = np.concatenate(
                [eval_res["v1_1500"][s]["r250"][eval_res["v1_1500"][s]["doc0_mask"]] for s in EVAL_SPLITS]
            )
            v2_250 = np.concatenate(
                [eval_res["v2_pc700"][s]["r250"][eval_res["v2_pc700"][s]["doc0_mask"]] for s in EVAL_SPLITS]
            )
            v1_25 = np.concatenate(
                [eval_res["v1_1500"][s]["r25"][eval_res["v1_1500"][s]["doc0_mask"]] for s in EVAL_SPLITS]
            )
            v2_25 = np.concatenate(
                [eval_res["v2_pc700"][s]["r25"][eval_res["v2_pc700"][s]["doc0_mask"]] for s in EVAL_SPLITS]
            )
        elif sp == "DOC0_STRESS":
            sc250 = np.concatenate([eval_res["scalar_0.5"][s]["r250_d0s"] for s in EVAL_SPLITS])
            v1_250 = np.concatenate([eval_res["v1_1500"][s]["r250_d0s"] for s in EVAL_SPLITS])
            v2_250 = np.concatenate([eval_res["v2_pc700"][s]["r250_d0s"] for s in EVAL_SPLITS])
            v1_25 = np.concatenate([eval_res["v1_1500"][s]["r25"] for s in EVAL_SPLITS])
            v2_25 = np.concatenate([eval_res["v2_pc700"][s]["r25"] for s in EVAL_SPLITS])
        else:
            sc250 = eval_res["scalar_0.5"][sp]["r250"]
            v1_250 = eval_res["v1_1500"][sp]["r250"]
            v2_250 = eval_res["v2_pc700"][sp]["r250"]
            v1_25 = eval_res["v1_1500"][sp]["r25"]
            v2_25 = eval_res["v2_pc700"][sp]["r25"]

        st_v1 = _paired_stat(v1_250, v2_250)
        st_sc = _paired_stat(sc250, v2_250)
        st_25 = _paired_stat(v1_25, v2_25)
        out_splits[sp] = {
            "n": len(v1_250),
            "scalar05_r250": round(float(sc250.mean()), 5),
            "v1_r250": round(float(v1_250.mean()), 5),
            "v2_r250": round(float(v2_250.mean()), 5),
            "v2_vs_v1_r250": st_v1,
            "v2_vs_scalar05_r250": st_sc,
            "v1_r25": round(float(v1_25.mean()), 5),
            "v2_r25": round(float(v2_25.mean()), 5),
            "v2_vs_v1_r25": st_25,
        }
        if sp == "ALL_975":
            print("-" * 145)
        print(
            f"{sp:18s} | {len(v1_250):3d} | {sc250.mean():10.4f} | {v1_250.mean():7.4f} | {v2_250.mean():7.4f} | "
            f"{st_v1['delta']:+.4f}±{st_v1['se']:.4f} ({st_v1['better']:2d}/{st_v1['worse']:2d}) | "
            f"{st_sc['delta']:+.4f}±{st_sc['se']:.4f} ({st_sc['better']:2d}/{st_sc['worse']:2d}) | "
            f"{v1_25.mean():6.4f} | {v2_25.mean():6.4f} | {st_25['delta']:+.4f}±{st_25['se']:.4f}"
        )

    vol_reduction = 1.0 - (fg_vol_v2 / max(fg_vol_v1, 1))
    print(
        f"\nStage-2 FG volume on sealed 975: v1={fg_vol_v1:,} -> v2={fg_vol_v2:,} "
        f"({-100.0 * vol_reduction:+.1f}% vs v1; -53.3% vs full 1500 cap)"
    )
    print(
        f"CPU GBDT latency: v1={1000.0 * t_v1 / max(n_sc, 1):.2f} ms/mol, v2(b=5, 2 twins)={1000.0 * t_v2 / max(n_sc, 1):.2f} ms/mol"
    )

    OUT_JSON.write_text(
        json.dumps(
            {
                "frozen_v2_cfg": FROZEN_V2_CFG,
                "train_keys": len(train_cks),
                "conf_keys": len(conf_cks),
                "overlap": len(overlap),
                "stage2_fg_vol_v1": fg_vol_v1,
                "stage2_fg_vol_v2": fg_vol_v2,
                "stage2_fg_vol_reduction_pct": round(100.0 * vol_reduction, 2),
                "ms_per_mol_v1": round(1000.0 * t_v1 / max(n_sc, 1), 3),
                "ms_per_mol_v2": round(1000.0 * t_v2 / max(n_sc, 1), 3),
                "splits": out_splits,
                "elapsed_seconds": round(time.perf_counter() - t0, 1),
            },
            indent=2,
        )
    )
    print(f"Saved sealed confirmation report to {OUT_JSON} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
