"""CASMI screen p0b final."""

from __future__ import annotations


import lightgbm as lgb
import numpy as np
import pandas as pd


from src.evaluation.submission import TOP_K


def _init_array(df: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "neg_log_place":
        return -df["log_place"].to_numpy(dtype=np.float64)
    if mode == "zero":
        return np.zeros(len(df), dtype=np.float64)
    if mode == "raw_sel_gap":
        v = df["raw_selector_score_gap"].to_numpy(dtype=np.float64)
        return np.where(np.isfinite(v), v, 0.0)
    raise ValueError(mode)


def eval_scores_with_init(
    rows: pd.DataFrame, margins: np.ndarray, init_mode: str = "neg_log_place"
) -> pd.DataFrame:
    """Rank candidates by `init_score + margins` and score exact MRR@25."""
    by = ["panel", "split", "world", "molecule_id", "fold_key"]
    data = rows[[*by, "log_place", "place", "label", "padding_rr"]].copy()
    init_s = _init_array(rows, init_mode)
    data["corrected"] = init_s + margins
    ordered = data.sort_values(["corrected", "place"], ascending=[False, True], kind="stable")
    ordered["after_place"] = ordered.groupby(by, sort=False).cumcount() + 1
    correct = ordered[ordered["label"] == 1].set_index(by)
    r = data[by].drop_duplicates().set_index(by)
    base_rr = np.where((correct["place"] > 0) & (correct["place"] <= TOP_K), 1.0 / correct["place"], 0.0)
    gated_rr = np.where(
        (correct["after_place"] > 0) & (correct["after_place"] <= TOP_K), 1.0 / correct["after_place"], 0.0
    )
    r["base"] = pd.Series(base_rr, index=correct.index).reindex(r.index)
    r["gated"] = pd.Series(gated_rr, index=correct.index).reindex(r.index)
    fixed = data.groupby(by, sort=False)["padding_rr"].first()
    r["base"] = r["base"].fillna(fixed)
    r["gated"] = r["gated"].fillna(fixed)
    ordered["moved"] = (ordered["after_place"] != ordered["place"]) & (ordered["place"] > 0)
    r["vote"] = ordered.groupby(by, sort=False)["moved"].any()
    return r.reset_index()


def predict_lgb_margins(model: tuple[lgb.Booster, ...], rows: pd.DataFrame) -> np.ndarray:
    return np.mean([m.predict(rows[m.feature_name()], raw_score=True, num_threads=1) for m in model], axis=0)
