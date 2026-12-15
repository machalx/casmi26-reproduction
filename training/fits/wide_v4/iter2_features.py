"""CASMI iter2 features."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from iter1_composite import CROSS_MODAL_COLS, add_cross_modal_and_lib_features
from p0b_features import B1_LANDED_COLS, B3_FORMULA_PHYSICS_COLS, _margin_to_best_other
from screen_v4_affine_vs_v2 import AFF_SEL_ALL, DOC_COLS, build_affine_features

from cli.selector_rank_correction import feature_columns_for
from src.candidates.selector_rank_correction import _formula_group_arrays

RR_CACHE_PATH = Path("data/scratch/wide_v4/ref_readings_cache.parquet")

FG3_RUN_MAP: dict[str, tuple[str, str]] = {
    "t1": ("FF-NP-NEAR-fg3-rtr", "t1"),
    "t2-coconut": ("FF-NP-NEAR-fg3-rtr", "t2-coconut"),
    "t2-far-pubchem": ("FF-NP-FAR-fg3-rtr", "t2-far-pubchem"),
    "t3-far": ("FF-NP-FAR-fg3-rtr", "t3-far"),
    "t1-own": ("FF-NP-T1OWN-fg3-rtr", "t1-own"),
    "s-public.database": ("FF-NP-SPUB-fg3-rtr", "s-public.database"),
    "s-public.pubchem": ("FF-NP-SPUB-fg3-rtr", "s-public.pubchem"),
    "s-public.nowhere": ("FF-NP-SPUB-fg3-rtr", "s-public.nowhere"),
    "s-timstof-fit.database": ("FF-NP-ORG-fg3-rtr", "s-timstof-fit.database"),
    "s-timstof-fit.pubchem": ("FF-NP-ORG-fg3-rtr", "s-timstof-fit.pubchem"),
    "s-timstof-fit.nowhere": ("FF-NP-ORG-fg3-rtr", "s-timstof-fit.nowhere"),
    "p2": ("FF-NP-250-fg3-rtr", "p2"),
    "p2-pubchem": ("FF-NP-250-fg3-rtr", "p2-pubchem"),
}

RR_FEATURE_COLS = (
    "rr_matched_log",
    "rr_entropy",
    "rr_query_explained",
    "rr_top3_covered",
    "rr_few_pairs",
    "rr_named_twice",
    "rr_gap",
    "leader_top3_covered",
    "leader_few_pairs",
)

VIEW_2A_EXTRA_COLS = (
    "fg_np_z",
    "fg_gen_z",
    "fg2_min",
    "fg2_min_z",
    "fg2_min_formula_z",
    "fg2_spread",
    "fg_pred_prec_new",
    "fg_pred_prec_new_z",
    "fg_excl_net_new",
    "fg_excl_net_new_z",
    "rtr_d2z_z",
    "rtr_d2z_group_lead",
    "rtr_d2z_formula_z",
    "rtr_d2z_formula_lead",
    "rtr_d2z_margin_other",
    "rtr_minus_rte_z",
    "rtr_available",
    "penta_with_rtr_z",
    "penta_formula_z",
)

VIEW_2B_EXTRA_COLS = (
    *VIEW_2A_EXTRA_COLS,
    "fg_all_z",
    "fg_all_formula_z",
    "fg3_min",
    "fg3_min_z",
    "fg3_spread",
    "fg_all_repaired_nondirect",
)


def _split_to_rr_key(split: str) -> str:
    if split.startswith("s-timstof-fit"):
        return "s-timstof-fit"
    if split.startswith("s-public"):
        return "s-public"
    return split


def _slate_z(values: np.ndarray) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    fin = np.isfinite(values)
    if not fin.any():
        return out
    vf = values[fin]
    sd = float(vf.std())
    out[fin] = (vf - float(vf.mean())) / sd if sd > 1e-12 else 0.0
    return out


def _group_lead_by_flags(values: np.ndarray, group_tags: list[str]) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    by_g: dict[str, list[int]] = {}
    for i, tag in enumerate(group_tags):
        by_g.setdefault(tag, []).append(i)
    for idxs in by_g.values():
        pos = np.asarray(idxs, dtype=np.int64)
        v = values[pos]
        fin = np.isfinite(v)
        if fin.any():
            out[pos[fin]] = v[fin] - float(v[fin].max())
    return out


def _formula_z_and_lead(values: np.ndarray, formula_groups: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    n = len(values)
    fz = np.full(n, np.nan, dtype=np.float64)
    fl = np.full(n, np.nan, dtype=np.float64)
    for pos in formula_groups:
        v = values[pos]
        fin = np.isfinite(v)
        if not fin.any():
            continue
        vf = v[fin]
        mx = float(vf.max())
        fl[pos[fin]] = vf - mx
        if len(vf) >= 2:
            sd = float(vf.std())
            fz[pos[fin]] = (vf - float(vf.mean())) / sd if sd > 1e-12 else 0.0
        else:
            fz[pos[fin]] = 0.0
    return fz, fl


def attach_reference_readings(df: pd.DataFrame, rr_cache: pd.DataFrame) -> pd.DataFrame:
    """Attach exact `ReferenceReadings` + query-level leader quality (`leader_top3_covered`, `leader_few_pairs`)."""
    out = df.copy()
    out["_skey"] = out["split"].map(_split_to_rr_key)
    m = out[["_skey", "molecule_id", "smiles"]].merge(
        rr_cache[
            [
                "split_key",
                "molecule_id",
                "smiles",
                "rr_matched",
                "rr_entropy",
                "rr_query_explained",
                "rr_top3_covered",
                "rr_few_pairs",
                "rr_named_twice",
                "rr_gap",
            ]
        ],
        left_on=["_skey", "molecule_id", "smiles"],
        right_on=["split_key", "molecule_id", "smiles"],
        how="left",
    )
    matched = m["rr_matched"].to_numpy(dtype=np.float64)
    out["rr_matched_log"] = np.where(np.isfinite(matched), np.log1p(np.maximum(matched, 0.0)), 0.0)
    out["rr_entropy"] = m["rr_entropy"].to_numpy(dtype=np.float64)
    out["rr_query_explained"] = m["rr_query_explained"].to_numpy(dtype=np.float64)
    out["rr_top3_covered"] = m["rr_top3_covered"].to_numpy(dtype=np.float64)
    few = m["rr_few_pairs"].to_numpy(dtype=np.float64)
    nt = m["rr_named_twice"].to_numpy(dtype=np.float64)
    out["rr_few_pairs"] = np.where(np.isfinite(few), few, 0.0)
    out["rr_named_twice"] = np.where(np.isfinite(nt), nt, 0.0)
    out["rr_gap"] = m["rr_gap"].to_numpy(dtype=np.float64)

    # Query-level leader quality for smooth regime gate (zero panel-ID leak, strictly affine-invariant!)
    n = len(out)
    l_top3 = np.zeros(n, dtype=np.float64)
    l_few = np.zeros(n, dtype=np.float64)
    lib_all = out["library_score"].to_numpy(dtype=np.float64)
    t3_all = out["rr_top3_covered"].to_numpy(dtype=np.float64)
    few_all = out["rr_few_pairs"].to_numpy(dtype=np.float64)
    pl_all = out["place"].to_numpy()
    gcols = [c for c in ("panel", "split", "molecule_id") if c in out.columns]
    for idx in out.groupby(gcols, sort=False).indices.values():
        ridx = idx[pl_all[idx] > 0]
        lv = lib_all[ridx]
        fin = np.where(np.isfinite(lv))[0]
        if not len(fin):
            continue
        bi = ridx[fin[int(np.argmax(lv[fin]))]]
        l_top3[ridx] = float(t3_all[bi]) if np.isfinite(t3_all[bi]) else 0.0
        l_few[ridx] = float(few_all[bi]) if np.isfinite(few_all[bi]) else 0.0
    out["leader_top3_covered"] = l_top3
    out["leader_few_pairs"] = l_few
    return out.drop(columns=["_skey"])


def build_view_features(
    raw_df: pd.DataFrame,
    rr_cache: pd.DataFrame,
    view: Literal["1R", "2A", "2B"],
    depth: int = 50,
    *,
    zero_true_doc: bool = False,
) -> pd.DataFrame:
    """Build strictly affine-invariant feature table for View 1R, 2A (`2-FG + rtr-d2z`), or 2B (`3-FG + rtr-d2z`)."""
    work = raw_df.copy()
    if zero_true_doc and "documentation" in work.columns:
        work.loc[work["label"] > 0, "documentation"] = 0.0

    # For View 2A / 2B, replace `fragment_explanation` BEFORE `build_affine_features` so all base
    # `fragment_explanation{_z,_group_lead,_formula_z,_formula_lead}` match 2-FG or 3-FG serving identically!
    if view == "2A":
        fg_np = work["fg_member__fg_r1_np"].to_numpy(dtype=np.float64)
        fg_gen = work["fg_member__fg_r1_general"].to_numpy(dtype=np.float64)
        both = np.isfinite(fg_np) & np.isfinite(fg_gen)
        fg2_mean = np.where(both, 0.5 * (fg_np + fg_gen), np.where(np.isfinite(fg_np), fg_np, fg_gen))
        work["fragment_explanation"] = fg2_mean
    elif view == "2B":
        work["fragment_explanation"] = work["fg3_mean_raw"].to_numpy(dtype=np.float64)

    # Run Iteration 1 affine-invariant + cross-modal + ReferenceReadings pipeline
    df = build_affine_features(work, depth)
    df = add_cross_modal_and_lib_features(df)
    df = attach_reference_readings(df, rr_cache)

    if view == "1R":
        return df

    # Compute View 2A & 2B extra per-member FG + rtr-d2z features (strictly within-slate/within-formula!)
    n = len(df)
    fg_np = df["fg_member__fg_r1_np"].to_numpy(dtype=np.float64)
    fg_gen = df["fg_member__fg_r1_general"].to_numpy(dtype=np.float64)
    fg_all = df["fg_member__fg_all_adducts"].to_numpy(dtype=np.float64)
    both2 = np.isfinite(fg_np) & np.isfinite(fg_gen)
    fg2_min = np.where(both2, np.minimum(fg_np, fg_gen), np.where(np.isfinite(fg_np), fg_np, fg_gen))
    fg2_spread = np.where(both2, np.abs(fg_np - fg_gen), np.nan)
    prec_new = df["fg_pred_prec_new"].to_numpy(dtype=np.float64)
    excl_new = df["fg_excl_net_new"].to_numpy(dtype=np.float64)
    rtr = df["rtr_d2z_score"].to_numpy(dtype=np.float64)
    fg3_min = df["fg3_min_raw"].to_numpy(dtype=np.float64)
    fg3_spread = df["fg3_spread_raw"].to_numpy(dtype=np.float64)

    fg_np_z = np.full(n, np.nan)
    fg_gen_z = np.full(n, np.nan)
    fg2_min_z = np.full(n, np.nan)
    fg2_min_fz = np.full(n, np.nan)
    prec_z = np.full(n, np.nan)
    excl_z = np.full(n, np.nan)
    rtr_z = np.full(n, np.nan)
    rtr_gl = np.full(n, np.nan)
    rtr_fz = np.full(n, np.nan)
    rtr_fl = np.full(n, np.nan)
    rtr_m = np.full(n, np.nan)
    fg_all_z = np.full(n, np.nan)
    fg_all_fz = np.full(n, np.nan)
    fg3_min_z = np.full(n, np.nan)

    place_all = df["place"].to_numpy()
    smiles_all = df["smiles"].astype(str).to_numpy()
    groups_all = df["groups"].to_numpy()
    gcols = [c for c in ("panel", "split", "molecule_id") if c in df.columns]

    for idx in df.groupby(gcols, sort=False).indices.values():
        ridx = idx[place_all[idx] > 0]
        if not len(ridx):
            continue
        fgroups = _formula_group_arrays(smiles_all[ridx])
        gtags = [
            str(g[0]) if isinstance(g, (list, tuple, np.ndarray)) and len(g) else str(g) for g in groups_all[ridx]
        ]

        fg_np_z[ridx] = _slate_z(fg_np[ridx])
        fg_gen_z[ridx] = _slate_z(fg_gen[ridx])
        fg2_min_z[ridx] = _slate_z(fg2_min[ridx])
        fg2_min_fz[ridx], _ = _formula_z_and_lead(fg2_min[ridx], fgroups)
        prec_z[ridx] = _slate_z(prec_new[ridx])
        excl_z[ridx] = _slate_z(excl_new[ridx])

        rv = rtr[ridx]
        rtr_z[ridx] = _slate_z(rv)
        rtr_gl[ridx] = _group_lead_by_flags(rv, gtags)
        rtr_fz[ridx], rtr_fl[ridx] = _formula_z_and_lead(rv, fgroups)
        rtr_m[ridx] = _margin_to_best_other(rv)

        if view == "2B":
            fg_all_z[ridx] = _slate_z(fg_all[ridx])
            fg_all_fz[ridx], _ = _formula_z_and_lead(fg_all[ridx], fgroups)
            fg3_min_z[ridx] = _slate_z(fg3_min[ridx])

    df["fg_np_z"] = fg_np_z
    df["fg_gen_z"] = fg_gen_z
    df["fg2_min"] = fg2_min
    df["fg2_min_z"] = fg2_min_z
    df["fg2_min_formula_z"] = fg2_min_fz
    df["fg2_spread"] = fg2_spread
    df["fg_pred_prec_new_z"] = prec_z
    df["fg_excl_net_new_z"] = excl_z
    df["rtr_d2z_z"] = rtr_z
    df["rtr_d2z_group_lead"] = rtr_gl
    df["rtr_d2z_formula_z"] = rtr_fz
    df["rtr_d2z_formula_lead"] = rtr_fl
    df["rtr_d2z_margin_other"] = rtr_m
    df["rtr_minus_rte_z"] = rtr_z - df["tower_score_z"].to_numpy(dtype=np.float64)
    df["rtr_available"] = np.isfinite(rtr).astype(np.float64)
    df["penta_with_rtr_z"] = df["quad_rte_sep_fg_dec_z"].to_numpy(dtype=np.float64) + np.nan_to_num(rtr_z, nan=0.0)
    df["penta_formula_z"] = df["quad_formula_z"].to_numpy(dtype=np.float64) + np.nan_to_num(rtr_fz, nan=0.0)

    if view == "2B":
        df["fg_all_z"] = fg_all_z
        df["fg_all_formula_z"] = fg_all_fz
        df["fg3_min"] = fg3_min
        df["fg3_min_z"] = fg3_min_z
        df["fg3_spread"] = fg3_spread
        df["fg_all_repaired_nondirect"] = (np.isnan(fg_np) & np.isfinite(fg_all)).astype(np.float64)
    return df


def feature_cols_for_view(view: Literal["1R", "2A", "2B"], *, include_doc: bool = True) -> tuple[str, ...]:
    v2_cols = feature_columns_for("wide-v2")
    base = (*v2_cols, *AFF_SEL_ALL, *B1_LANDED_COLS, *B3_FORMULA_PHYSICS_COLS, *CROSS_MODAL_COLS, *RR_FEATURE_COLS)
    if view == "1R":
        cols = base
    elif view == "2A":
        cols = (*base, *VIEW_2A_EXTRA_COLS)
    elif view == "2B":
        cols = (*base, *VIEW_2B_EXTRA_COLS)
    else:
        raise ValueError(view)
    return (*cols, *DOC_COLS) if include_doc else cols
