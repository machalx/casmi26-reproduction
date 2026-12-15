"""CASMI run v5 locked dev60."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


from iter2_features import feature_cols_for_view
from iter4b_wr1_judge import LEGACY_R4_COLS, SINGLE_JUDGE_COLS
from screen_wide_v5_dev60 import EXTRA_GATE_COLS, SPEC_ORDER_COLS, STRUCT_6_COLS

from src.candidates.selector_rank_correction import augment_wide_v2_frame

PURE_DOC_COLS = frozenset({"documentation", "documentation_z", "documentation_formula_lead", "doc_rank_boost"})


def locked_v5_columns(*, include_doc: bool) -> tuple[str, ...]:
    base_2a = feature_cols_for_view("2A", include_doc=True)
    clean_base = tuple(c for c in base_2a if c not in LEGACY_R4_COLS)
    leaked = [c for c in clean_base if "decoder" in c or c.startswith(("quad_", "penta_"))]
    assert not leaked, f"Legacy r4-50 leaked into locked wide-v5: {leaked}"
    full = (*clean_base, *SPEC_ORDER_COLS, "doc_rank_boost", *SINGLE_JUDGE_COLS, *STRUCT_6_COLS, *EXTRA_GATE_COLS)
    seen: set[str] = set()
    ordered: list[str] = []
    for c in full:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    if not include_doc:
        return tuple(c for c in ordered if c not in PURE_DOC_COLS)
    return tuple(ordered)


def _world_for_split(sp_name: str) -> str:
    if "." in sp_name:
        return sp_name.split(".")[-1]
    if "pubchem" in sp_name or "coconut" in sp_name:
        return "pubchem"
    if "t3-" in sp_name or "nowhere" in sp_name:
        return "nowhere"
    return "database"


def _mrr25_series(df: pd.DataFrame, scores: np.ndarray, *, depth: int = 50) -> pd.Series:
    pl = df["place"].to_numpy()
    y = df["label"].to_numpy(dtype=np.int8)
    out: dict[str, float] = {}
    for mid, idx in df.groupby("molecule_id", sort=False).indices.items():
        r = idx[(pl[idx] > 0) & (pl[idx] <= depth)]
        if not len(r):
            out[str(mid)] = 0.0
            continue
        sc = scores[r]
        order = np.lexsort((pl[r], -sc))
        hit_pos = np.flatnonzero(y[r][order] > 0)
        out[str(mid)] = (1.0 / float(int(hit_pos[0]) + 1)) if (len(hit_pos) and int(hit_pos[0]) < 25) else 0.0
    return pd.Series(out)


def _predict_v2_live(raw_df: pd.DataFrame, v2_model: Any) -> np.ndarray:
    df25 = raw_df[raw_df["place"] <= 25].copy()
    feat = augment_wide_v2_frame(df25)
    boosters = v2_model.models()
    cols = list(boosters[0].feature_name())
    for col in cols:
        if col not in feat.columns:
            feat[col] = np.nan
    x = feat.loc[:, cols]
    init = -np.log(np.maximum(feat["place"].to_numpy(dtype=np.float64), 1.0))
    deltas = np.mean([b.predict(x, raw_score=True) for b in boosters], axis=0)
    full = np.full(len(raw_df), -1e9, dtype=np.float64)
    full[raw_df["place"].to_numpy() <= 25] = init + deltas
    return full


def _apply_live_selector_scores(raw_l: pd.DataFrame) -> pd.DataFrame:
    """Overwrite offline selector scores with REAL live serving `pch-st-r450w` scores & re-rank `place`."""
    out = raw_l.copy()
    out["selector_score"] = out["live_masked_selector_score"]
    out["raw_selector_score"] = out["live_raw_selector_score"]
    out["spectral_selector_score"] = out["live_spectral_selector_score"]
    out["peak_reader_score"] = out["live_peak_reader_score"]
    # Recompute 1-based `place` per molecule strictly from `live_masked_selector_score` (keeping standing rows place<=0 untouched)
    new_place = out["place"].to_numpy(dtype=np.int64).copy()
    sc = out["selector_score"].to_numpy(dtype=np.float64)
    sm = out["smiles"].astype(str).to_numpy()
    for _, idx in out.groupby("molecule_id", sort=False).indices.items():
        r = idx[new_place[idx] > 0]
        if not len(r):
            continue
        order = sorted(range(len(r)), key=lambda i: (-float(np.nan_to_num(sc[r[i]], nan=-1e9)), sm[r[i]]))
        for pos, i in enumerate(order, start=1):
            new_place[r[i]] = pos
    out["place"] = new_place
    return out
