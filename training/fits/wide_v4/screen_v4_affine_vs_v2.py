"""CASMI screen v4 affine vs v2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from p0b_features import _margin_to_best_other, augment_p0b_frame

from src.candidates.selector_rank_correction import (
    GROUPS,
    WIDE_EVIDENCE,
    _formula_group_arrays,
    _group_primary,
    augment_wide_v2_frame,
    feature_columns,
)

OOF_DIR = Path("data/scratch/wide_v4/oof_enriched")
V2_CTRL_OOF = Path("data/scratch/ranker_listwise/oof_ctrl_scores.csv")
V2_CTRL_P2 = Path("data/scratch/ranker_listwise/oof_ctrl_p2_scores.csv")

# Strictly affine-invariant selector features (NO raw scores, NO unnormalized gaps!)
AFF_RAW_SEL_COLS = (
    "raw_sel_z",
    "raw_sel_gap_norm",
    "raw_sel_margin_norm",
    "raw_sel_formula_lead",
)
AFF_SPEC_SEL_COLS = (
    "spec_sel_z",
    "spec_sel_gap_norm",
    "spec_sel_formula_lead",
)
AFF_PR_COLS = (
    "pr_z",
    "pr_gap_norm",
    "pr_formula_lead",
)
AFF_SEL_ALL = (*AFF_RAW_SEL_COLS, *AFF_SPEC_SEL_COLS, *AFF_PR_COLS)
DOC_COLS = ("documentation", "documentation_z", "documentation_formula_lead")


def _affine_stats(
    arr: np.ndarray, f_arrays: list[np.ndarray], *, with_margin: bool = False
) -> tuple[np.ndarray, ...]:
    """Compute strictly positive-affine-invariant per-molecule stats: `(z, gap_norm, [margin_norm,] formula_lead)`.
    Guarantees `f(alpha * s + c) == f(s)` for all `alpha > 0, c in R`!
    """
    n = len(arr)
    z = np.full(n, np.nan, dtype=np.float64)
    gap_n = np.full(n, np.nan, dtype=np.float64)
    marg_n = np.full(n, np.nan, dtype=np.float64)
    flead = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    if not valid.any():
        return (z, gap_n, marg_n, flead) if with_margin else (z, gap_n, flead)
    v = arr[valid]
    std = float(v.std())
    if std <= 1e-12:
        # Constant vector -> all affine-invariant relative differences are exactly 0.0!
        z[valid] = 0.0
        gap_n[valid] = 0.0
        if with_margin:
            marg_n[valid] = 0.0
        flead[valid] = 0.0
        return (z, gap_n, marg_n, flead) if with_margin else (z, gap_n, flead)

    s_max = float(v.max())
    z[valid] = (v - float(v.mean())) / std
    gap_n[valid] = (v - s_max) / std
    if with_margin:
        m_raw = _margin_to_best_other(arr)
        m_valid = np.isfinite(m_raw)
        marg_n[m_valid] = m_raw[m_valid] / std
    for places in f_arrays:
        known = places[valid[places]]
        if len(known):
            vals = arr[known]
            flead[known] = (vals - float(vals.max())) / std
    return (z, gap_n, marg_n, flead) if with_margin else (z, gap_n, flead)


def build_affine_features(raw_df: pd.DataFrame, depth: int, *, zero_true_doc: bool = False) -> pd.DataFrame:
    """Truncate enriched table to `place <= depth` and compute exact `wide-v2` (47 cols) + strictly affine-invariant
    unmasked selector features (10 cols) + `documentation*` (3 cols) + `B1_landed` + `B3_formula`.
    """
    df = raw_df[raw_df["place"] <= depth].reset_index(drop=True).copy()
    if zero_true_doc:
        # Stress test: zero documentation ONLY on true candidate while rivals keep real pubchem documentation!
        df.loc[df["label"] == 1, "documentation"] = np.nan

    n = len(df)
    base_cols = feature_columns(WIDE_EVIDENCE)
    base_mat = np.full((n, len(base_cols)), np.nan, dtype=np.float64)

    grp_strs = df["groups"].fillna("").tolist()
    pub_f = np.array(["pubchem" in (g.split("+") if g else ()) for g in grp_strs], dtype=bool)
    wr_f = np.array(["written" in (g.split("+") if g else ()) for g in grp_strs], dtype=bool)
    ed_f = np.array(["edits" in (g.split("+") if g else ()) for g in grp_strs], dtype=bool)
    flags_all = np.column_stack([pub_f, wr_f, ed_f])

    ev_all = {name: df[name].to_numpy(dtype=np.float64) for name in WIDE_EVIDENCE}
    raw_sel_all = df["raw_selector_score"].to_numpy(dtype=np.float64)
    spec_sel_all = df["spectral_selector_score"].to_numpy(dtype=np.float64)
    pr_all = df["peak_reader_score"].to_numpy(dtype=np.float64)
    doc_all = df["documentation"].fillna(0.0).to_numpy(dtype=np.float64)
    smiles_all = df["smiles"].tolist()
    place_all = df["place"].to_numpy()

    aff_raw_m = np.full((n, 4), np.nan, dtype=np.float64)
    aff_spec_m = np.full((n, 3), np.nan, dtype=np.float64)
    aff_pr_m = np.full((n, 3), np.nan, dtype=np.float64)
    doc_m = np.full((n, 3), np.nan, dtype=np.float64)

    group_cols = [c for c in ("panel", "split", "molecule_id") if c in df.columns]
    for idx in df.groupby(group_cols, sort=False).indices.values():
        real_mask = place_all[idx] > 0
        if not real_mask.any():
            continue
        ridx = idx[real_mask]
        count = len(ridx)
        flags = flags_all[ridx]
        primary = _group_primary(flags)
        by_group = [np.flatnonzero(primary == g) for g in np.unique(primary)]

        base_mat[ridx, 0] = np.log(np.arange(1, count + 1, dtype=np.float64))
        base_mat[ridx, 3 : 3 + len(GROUPS)] = flags.astype(np.float64)
        for places in by_group:
            base_mat[ridx[places], 1] = np.log(np.arange(1, len(places) + 1, dtype=np.float64))
            base_mat[ridx[places], 2] = float(len(places))

        for i, name in enumerate(WIDE_EVIDENCE):
            col = 3 + len(GROUPS) + 3 * i
            scores = ev_all[name][ridx]
            valid = np.isfinite(scores)
            if not valid.any():
                continue
            base_mat[ridx[valid], col] = scores[valid]
            spread = max(float(scores[valid].std()), 1e-9)
            base_mat[ridx[valid], col + 1] = (scores[valid] - scores[valid].mean()) / spread
            for places in by_group:
                known = places[valid[places]]
                if len(known):
                    base_mat[ridx[known], col + 2] = (scores[known] - scores[known].max()) / spread

        f_arrays = _formula_group_arrays([smiles_all[i] for i in ridx])

        # Strictly affine-invariant UNMASKED selector features
        rz, rg, rm, rfl = _affine_stats(raw_sel_all[ridx], f_arrays, with_margin=True)
        aff_raw_m[ridx, 0], aff_raw_m[ridx, 1], aff_raw_m[ridx, 2], aff_raw_m[ridx, 3] = rz, rg, rm, rfl

        sz, sg, sfl = _affine_stats(spec_sel_all[ridx], f_arrays, with_margin=False)
        aff_spec_m[ridx, 0], aff_spec_m[ridx, 1], aff_spec_m[ridx, 2] = sz, sg, sfl

        pz, pg, pfl = _affine_stats(pr_all[ridx], f_arrays, with_margin=False)
        aff_pr_m[ridx, 0], aff_pr_m[ridx, 1], aff_pr_m[ridx, 2] = pz, pg, pfl

        # Anti-leak documentation features (missing -> 0.0)
        docs = doc_all[ridx]
        d_std = float(docs.std())
        d_spread = max(d_std, 1e-9)
        doc_m[ridx, 0] = docs
        doc_m[ridx, 1] = (docs - docs.mean()) / d_spread if d_std > 1e-9 else 0.0
        for places in f_arrays:
            vals = docs[places]
            doc_m[ridx[places], 2] = (vals - vals.max()) / d_spread if d_std > 1e-9 else 0.0

    for i, c in enumerate(base_cols):
        df[c] = base_mat[:, i]
    df = augment_wide_v2_frame(df)
    for i, c in enumerate(AFF_RAW_SEL_COLS):
        df[c] = aff_raw_m[:, i]
    for i, c in enumerate(AFF_SPEC_SEL_COLS):
        df[c] = aff_spec_m[:, i]
    for i, c in enumerate(AFF_PR_COLS):
        df[c] = aff_pr_m[:, i]
    for i, c in enumerate(DOC_COLS):
        df[c] = doc_m[:, i]

    # Attach P0b landed + formula physics (note: augment_p0b_frame needs raw_selector_score only for its unused smargin;

    df = augment_p0b_frame(df)
    return df
