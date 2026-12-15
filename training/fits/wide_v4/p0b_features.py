"""CASMI p0b features."""

from __future__ import annotations


import lightgbm as lgb
import numpy as np
import pandas as pd

from cli.fit_pubchem_vote import SHARES
from src.candidates.selector_rank_correction import _formula_group_arrays

LANDED_BASE_COLS = (
    "fg_pred_prec",
    "fg_meas_rec",
    "fg_idf_cosine",
    "fg_excl_gain",
    "fg_excl_loss",
    "fg_excl_net",
    "fg_min_scan",
    "fg_scan_spread",
)
LANDED_MARGIN_COLS = (
    "fg_pred_prec_fmargin",
    "fg_idf_cosine_fmargin",
    "fg_meas_rec_fmargin",
    "fg_min_scan_fmargin",
)
B1_LANDED_COLS = (*LANDED_BASE_COLS, *LANDED_MARGIN_COLS)

MARGIN_SIGNALS = (
    "fragment_explanation",
    "tower_score",
    "fingerprint_separation_score",
    "analog_score",
    "decoder_net",
    "library_score",
    "spectral_selector_score",
    "raw_selector_score",
    "documentation",
)
SLATE_MARGIN_COLS = tuple(f"{s}_smargin" for s in MARGIN_SIGNALS)
FORMULA_MARGIN_COLS = tuple(f"{s}_fmargin" for s in MARGIN_SIGNALS)
JUDGE_AGREE_COLS = (
    "judges_agree_first",
    "mean_formula_rank",
    "worst_formula_rank",
)

B3_FORMULA_PHYSICS_COLS = (
    "formula_explained",
    "formula_explained_gap",
    "formula_log_ways",
    "cl_br_iso_ratio",
    "br_neg_ion",
)

# Pure spectral signals eligible for monotone_constraints = +1 in extra_trees diversity model


def _margin_to_best_other(arr: np.ndarray) -> np.ndarray:
    """For each valid index i: `arr[i] - max_{j != i} arr[j]`. Positive ONLY for the unique strict leader!"""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    valid_idx = np.flatnonzero(np.isfinite(arr))
    if len(valid_idx) < 2:
        if len(valid_idx) == 1:
            out[valid_idx[0]] = 0.0
        return out
    vals = arr[valid_idx]
    # Find top-1 and top-2 indices
    order = np.argsort(-vals)
    best_pos = order[0]
    second_val = float(vals[order[1]])
    best_val = float(vals[best_pos])
    margins = vals - best_val
    margins[best_pos] = best_val - second_val
    out[valid_idx] = margins
    return out


def augment_p0b_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Attach all B1 (`kept_landed`), B2 (`margin_to_best_other` + judge agreement + query context), and B3
    (mass-error-free `FormulaSpectrumScorer` + soft `ElementSigns`) columns onto a `P0a`-enriched DataFrame."""
    out = df.copy()
    n = len(out)
    out["fg_excl_net"] = out["fg_excl_gain"].to_numpy(dtype=np.float64) - out["fg_excl_loss"].to_numpy(
        dtype=np.float64
    )

    landed_m = np.full((n, len(LANDED_MARGIN_COLS)), np.nan, dtype=np.float64)
    slate_m = np.full((n, len(SLATE_MARGIN_COLS)), np.nan, dtype=np.float64)
    form_m = np.full((n, len(FORMULA_MARGIN_COLS)), np.nan, dtype=np.float64)
    agree_m = np.full((n, len(JUDGE_AGREE_COLS)), np.nan, dtype=np.float64)
    qctx_m = np.full((n, 3), np.nan, dtype=np.float64)  # top1_lib, top1_minus_top2_sel, slate_max_fg
    f_expl_gap = np.full(n, np.nan, dtype=np.float64)

    sig_arrays = {s: out[s].to_numpy(dtype=np.float64) for s in MARGIN_SIGNALS}
    landed_sig_arrays = [
        out[c].to_numpy(dtype=np.float64) for c in ("fg_pred_prec", "fg_idf_cosine", "fg_meas_rec", "fg_min_scan")
    ]
    judge_names = (
        "fragment_explanation",
        "tower_score",
        "fingerprint_separation_score",
        "decoder_net",
        "analog_score",
    )
    f_expl_all = out["formula_explained"].to_numpy(dtype=np.float64)
    smiles_all = out["smiles"].tolist()
    place_all = out["place"].to_numpy()

    group_cols = [c for c in ("panel", "split", "molecule_id") if c in out.columns]
    for idx in out.groupby(group_cols, sort=False).indices.values():
        real_mask = place_all[idx] > 0
        if not real_mask.any():
            continue
        ridx = idx[real_mask]
        k = len(ridx)
        f_arrays = _formula_group_arrays([smiles_all[i] for i in ridx])

        # Slate-wide and within-formula margin_to_best_other
        for s_i, s_name in enumerate(MARGIN_SIGNALS):
            vals = sig_arrays[s_name][ridx]
            slate_m[ridx, s_i] = _margin_to_best_other(vals)
            for places in f_arrays:
                form_m[ridx[places], s_i] = _margin_to_best_other(vals[places])

        # Within-formula margin_to_best_other for peak-level landed features
        for l_i, arr in enumerate(landed_sig_arrays):
            vals = arr[ridx]
            for places in f_arrays:
                landed_m[ridx[places], l_i] = _margin_to_best_other(vals[places])

        # Within-formula judge agreement summaries
        agree_first = np.zeros(k, dtype=np.float64)
        rank_sum = np.zeros(k, dtype=np.float64)
        rank_cnt = np.zeros(k, dtype=np.float64)
        worst_rank = np.zeros(k, dtype=np.float64)
        for j_name in judge_names:
            vals = sig_arrays[j_name][ridx]
            for places in f_arrays:
                sub_v = vals[places]
                v_mask = np.isfinite(sub_v)
                if not v_mask.any():
                    continue
                valid_local = places[v_mask]
                v_vals = sub_v[v_mask]
                # Competition ranks (1 = best)
                order = np.argsort(-v_vals, kind="stable")
                ranks = np.empty(len(v_vals), dtype=np.float64)
                ranks[order] = np.arange(1, len(v_vals) + 1, dtype=np.float64)
                max_v = float(v_vals.max())
                agree_first[valid_local] += (v_vals >= max_v - 1e-12).astype(np.float64)
                rank_sum[valid_local] += ranks
                rank_cnt[valid_local] += 1.0
                worst_rank[valid_local] = np.maximum(worst_rank[valid_local], ranks)
        agree_m[ridx, 0] = agree_first
        agree_m[ridx, 1] = np.where(rank_cnt > 0, rank_sum / np.maximum(rank_cnt, 1.0), np.nan)
        agree_m[ridx, 2] = np.where(rank_cnt > 0, worst_rank, np.nan)

        # Query-level context (constant across molecule's slate)
        lib_v = sig_arrays["library_score"][ridx]
        lib_fin = lib_v[np.isfinite(lib_v)]
        top1_lib = float(lib_fin.max()) if len(lib_fin) else 0.0

        sel_v = sig_arrays["raw_selector_score"][ridx]
        sel_fin = np.sort(sel_v[np.isfinite(sel_v)])[::-1]
        t1_t2_sel = float(sel_fin[0] - sel_fin[1]) if len(sel_fin) >= 2 else 0.0

        fg_v = sig_arrays["fragment_explanation"][ridx]
        fg_fin = fg_v[np.isfinite(fg_v)]
        max_fg = float(fg_fin.max()) if len(fg_fin) else np.nan

        qctx_m[ridx, 0] = top1_lib
        qctx_m[ridx, 1] = t1_t2_sel
        qctx_m[ridx, 2] = max_fg

        # Mass-error-free formula_explained_gap vs best formula in slate
        fe_v = f_expl_all[ridx]
        fe_fin = fe_v[np.isfinite(fe_v)]
        if len(fe_fin):
            f_expl_gap[ridx] = np.where(np.isfinite(fe_v), fe_v - float(fe_fin.max()), np.nan)

    for i, c in enumerate(LANDED_MARGIN_COLS):
        out[c] = landed_m[:, i]
    for i, c in enumerate(SLATE_MARGIN_COLS):
        out[c] = slate_m[:, i]
    for i, c in enumerate(FORMULA_MARGIN_COLS):
        out[c] = form_m[:, i]
    for i, c in enumerate(JUDGE_AGREE_COLS):
        out[c] = agree_m[:, i]
    out["slate_top1_library_score"] = qctx_m[:, 0]
    out["top1_minus_top2_selector"] = qctx_m[:, 1]
    out["slate_max_fg"] = qctx_m[:, 2]
    out["formula_explained_gap"] = f_expl_gap
    return out


def compute_gamma_world_weights(
    train: pd.DataFrame,
    real_pos: pd.DataFrame,
    *,
    cal_weight: float = 1.5,
    gamma: float = 0.0,
) -> np.ndarray:
    """Per-group training weights on filtered positive-containing (`has_pos`) lists.

    When `gamma == 0.0`, identical to `world_weights(train, real, cal_weight)` restricted to `has_pos` lists.
    When `gamma > 0.0`, scales each `(world, panel)` by `(total_mols / pos_mols) ** gamma` (interpolating between
    `F2`'s `gamma=0.0` and rejected `F5`'s `gamma=1.0`, restoring `nowhere` effective gradient share smoothly).
    """
    all_mols = train.drop_duplicates(["panel", "split", "molecule_id"])
    total_counts = all_mols.groupby(["world", "panel"]).size().to_dict()
    sources = all_mols.groupby("world").panel.nunique().to_dict()
    n_total = len(all_mols)

    pos_mols = real_pos.drop_duplicates(["panel", "split", "molecule_id"])
    pos_counts = pos_mols.groupby(["world", "panel"]).size().to_dict()

    # Compute per-group base weight (matching world_weights)
    grp_df = (
        real_pos.groupby(["panel", "split", "molecule_id"], sort=False)
        .agg(world=("world", "first"), panel=("panel", "first"))
        .reset_index(drop=True)
    )
    base_w = np.array(
        [
            SHARES[w] / (total_counts[(w, p)] * sources[w]) * n_total
            for w, p in zip(grp_df["world"], grp_df["panel"], strict=True)
        ],
        dtype=np.float64,
    )
    if gamma > 0.0:
        boost = np.array(
            [
                (total_counts[(w, p)] / max(pos_counts.get((w, p), 1), 1)) ** gamma
                for w, p in zip(grp_df["world"], grp_df["panel"], strict=True)
            ],
            dtype=np.float64,
        )
        base_w = base_w * boost

    if cal_weight != 1.0:
        is_cal = grp_df["panel"].to_numpy() == "calibration"
        scaled = np.where(is_cal, base_w * cal_weight, base_w)
        if scaled.sum() > 0:
            scaled *= base_w.sum() / scaled.sum()
        base_w = scaled
    else:
        # Keep mean weight scale consistent
        pass
    if base_w.sum() > 0:
        base_w *= len(base_w) / base_w.sum()
    return base_w


def make_mrr_weighted_listwise_fobj(
    group_sizes: np.ndarray,
    group_weights: np.ndarray,
    *,
    top_weight: float = 0.0,
):
    """Listwise softmax CE optionally weighted by top-heavy MRR sensitivity `1 + top_weight * (1 / rank_pos)`.

    When `top_weight == 0.0`, exact standard listwise softmax CE.
    When `top_weight > 0.0`, upweights lists where the true candidate is currently near the top (ranks 1..5,
    where rank swaps move MRR by 0.20..0.50 rather than 0.02).
    """
    starts = np.cumsum(np.concatenate(([0], group_sizes[:-1]))) if len(group_sizes) else np.empty(0, dtype=np.int64)

    def fobj(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        labels = dataset.get_label()
        y_sums = np.add.reduceat(labels, starts)
        has_pos = y_sums > 0.0
        row_max = np.repeat(np.maximum.reduceat(preds, starts), group_sizes)
        exp_v = np.exp(preds - row_max)
        exp_sum = np.repeat(np.add.reduceat(exp_v, starts), group_sizes)
        probs = exp_v / exp_sum

        eff_w = np.where(has_pos, group_weights, 0.0)
        if top_weight > 0.0:
            # Expected rank of positive candidate from softmax probability: p_pos in (0, 1]
            # Higher p_pos (near top) -> higher 1/rank sensitivity; also keep smooth [1, 1 + top_weight]
            pos_prob = np.add.reduceat(probs * labels, starts) / np.where(has_pos, y_sums, 1.0)
            # Soft rank estimate: ~1 / (1 + (1 - p_pos)/max(p_pos, 0.05)) = p_pos / (p_pos + (1-p_pos)) -> use sqrt(p_pos)
            # Actually exact rank sensitivity of rank 1 vs 2 is highest when p_pos is around 0.15..0.85!
            # Use 1 + top_weight * (4 * p_pos * (1 - p_pos) + 0.5 * p_pos) -> concentrates on contested top-5 duels!
            mrr_factor = 1.0 + top_weight * np.sqrt(np.clip(pos_prob, 0.02, 1.0))
            eff_w = eff_w * mrr_factor

        row_w = np.repeat(eff_w, group_sizes)
        row_ysum = np.repeat(np.where(has_pos, y_sums, 1.0), group_sizes)
        y_norm = labels / row_ysum
        grad = row_w * (probs - y_norm)
        hess = row_w * np.maximum(probs * (1.0 - probs), 1e-6)
        return grad, hess

    return fobj
