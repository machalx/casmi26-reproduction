"""CASMI iter1 composite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from p0b_features import _margin_to_best_other
from screen_p0a import summarize_against
from screen_p0b_final import eval_scores_with_init

from cli.fit_pubchem_vote import OWN_PANEL

OUT_DIR = Path("data/scratch/wide_v4")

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


def add_cross_modal_and_lib_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    n = len(out)

    # Global within-slate z-sums (handle NaNs cleanly as 0 contribution when one judge is missing, e.g. noFG)
    z_tw = np.nan_to_num(out["tower_score_z"].to_numpy(dtype=np.float64), nan=0.0)
    z_fp = np.nan_to_num(out["fingerprint_separation_score_z"].to_numpy(dtype=np.float64), nan=0.0)
    z_fg = np.nan_to_num(out["fragment_explanation_z"].to_numpy(dtype=np.float64), nan=0.0)
    z_dn = np.nan_to_num(out["decoder_net_z"].to_numpy(dtype=np.float64), nan=0.0)
    out["tri_rte_sep_fg_z"] = z_tw + z_fp + z_fg
    out["quad_rte_sep_fg_dec_z"] = z_tw + z_fp + z_fg + z_dn

    # Within-formula z-sums (directly targets 95% same-formula isomer duels!)
    fz_tw = np.nan_to_num(out["tower_score_formula_z"].to_numpy(dtype=np.float64), nan=0.0)
    fz_fp = np.nan_to_num(out["fingerprint_separation_score_formula_z"].to_numpy(dtype=np.float64), nan=0.0)
    fz_fg = np.nan_to_num(out["fragment_explanation_formula_z"].to_numpy(dtype=np.float64), nan=0.0)
    fz_dn = np.nan_to_num(out["decoder_net_formula_z"].to_numpy(dtype=np.float64), nan=0.0)
    out["tri_formula_z"] = fz_tw + fz_fp + fz_fg
    out["quad_formula_z"] = fz_tw + fz_fp + fz_fg + fz_dn

    # Library standout margin & query-level max/second library score (zero panel-ID leak!)
    lib_all = out["library_score"].to_numpy(dtype=np.float64)
    place_all = out["place"].to_numpy()
    lib_margin = np.full(n, np.nan, dtype=np.float64)
    max_lib = np.zeros(n, dtype=np.float64)
    sec_lib = np.zeros(n, dtype=np.float64)
    is_leader = np.zeros(n, dtype=np.float64)

    group_cols = [c for c in ("panel", "split", "molecule_id") if c in out.columns]
    for idx in out.groupby(group_cols, sort=False).indices.values():
        rmask = place_all[idx] > 0
        if not rmask.any():
            continue
        ridx = idx[rmask]
        lv = lib_all[ridx]
        lib_margin[ridx] = _margin_to_best_other(lv)
        fin = np.sort(lv[np.isfinite(lv)])[::-1]
        m1 = float(fin[0]) if len(fin) >= 1 else 0.0
        m2 = float(fin[1]) if len(fin) >= 2 else 0.0
        max_lib[ridx] = m1
        sec_lib[ridx] = m2
        if m1 >= 0.8:
            is_leader[ridx] = (np.isfinite(lv) & (lv >= m1 - 1e-12)).astype(np.float64)

    out["lib_margin_other"] = lib_margin
    out["slate_max_lib"] = max_lib
    out["slate_second_lib"] = sec_lib
    out["is_lib_leader"] = is_leader
    return out


def mol_z_norm(rows: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    out = np.zeros(len(scores), dtype=np.float64)
    place_all = rows["place"].to_numpy()
    group_cols = [c for c in ("panel", "split", "molecule_id") if c in rows.columns]
    for idx in rows.groupby(group_cols, sort=False).indices.values():
        ridx = idx[place_all[idx] > 0]
        if not len(ridx):
            continue
        v = scores[ridx]
        sd = float(v.std())
        out[ridx] = (v - float(v.mean())) / sd if sd > 1e-6 else 0.0
    return out


def eval_composite(
    name: str,
    oof_rows: pd.DataFrame,
    p2_rows: pd.DataFrame,
    oof_score: np.ndarray,
    p2_score: np.ndarray,
    ctrl_v2_oof: pd.DataFrame,
    ctrl_v2_p2: pd.DataFrame,
    doc_map: dict,
) -> dict:
    co = eval_scores_with_init(oof_rows, oof_score, "zero")
    cp = eval_scores_with_init(p2_rows, p2_score, "zero")
    res = summarize_against(name, co, cp, ctrl_v2_oof, ctrl_v2_p2, doc_map)
    t1_c = res["cells"]["public-oof/references"]
    own_c = res["cells"][f"{OWN_PANEL}/references"]
    print(
        f"  [Class-1 check]  | t1={t1_c['delta']:+.5f}({t1_c['z']:+.2f}) B/W={t1_c['better']}/{t1_c['worse']} | "
        f"t1-own={own_c['delta']:+.5f}({own_c['z']:+.2f}) B/W={own_c['better']}/{own_c['worse']}",
        flush=True,
    )
    co.to_csv(OUT_DIR / f"iter1_{name}_oof.csv", index=False)
    cp.to_csv(OUT_DIR / f"iter1_{name}_p2.csv", index=False)
    return res
