"""CASMI iter4b wr1 judge."""

from __future__ import annotations


import numpy as np
import pandas as pd

from iter2_features import _formula_z_and_lead, _group_lead_by_flags, _slate_z
from p0b_features import _margin_to_best_other
from rescore_wr1_dev60 import SPLIT_BASE_MAP

from src.candidates.selector_rank_correction import _formula_group_arrays


SINGLE_JUDGE_COLS = (
    "j_available",
    "j_score_z",
    "j_score_gap_norm",
    "j_score_group_lead_norm",
    "j_score_formula_z",
    "j_score_formula_lead_norm",
    "j_score_margin_norm",
    "j_net_z",
    "j_net_gap_norm",
    "j_net_group_lead_norm",
    "j_net_formula_z",
    "j_net_formula_lead_norm",
    "j_net_margin_norm",
    "j_net_per_heavy_z",
    "j_net_per_tok_z",
    "j_spec_min_z",
    "j_spec_min_formula_z",
    "j_spec_std_z",
    "j_spec_range_norm",
    "j_quad_agree_z",
    "j_quad_formula_z",
    "j_penta_agree_z",
    "j_penta_formula_z",
)


# ALL 15 legacy r4-50-fgr1 columns purged cleanly (including penta_with_rtr_z & penta_formula_z!)
LEGACY_R4_COLS = frozenset(
    {
        "decoder_score",
        "decoder_score_z",
        "decoder_score_group_lead",
        "decoder_formula_score",
        "decoder_formula_score_z",
        "decoder_formula_score_group_lead",
        "decoder_net",
        "decoder_net_z",
        "decoder_net_group_lead",
        "decoder_net_formula_lead",
        "decoder_net_formula_z",
        "quad_rte_sep_fg_dec_z",
        "quad_formula_z",
        "penta_with_rtr_z",
        "penta_formula_z",
    }
)


def _split_to_base(split: str) -> str:
    return SPLIT_BASE_MAP[split][0]


def _group_tag(row_df: pd.DataFrame) -> list[str]:
    """Canonical sorted group tag matching live `wide_v4_features.py:677`."""
    if "groups" in row_df.columns:
        out: list[str] = []
        for g in row_df["groups"].to_numpy():
            if isinstance(g, (list, tuple, np.ndarray)):
                parts = sorted(str(x) for x in g if str(x))
                out.append("+".join(parts) if parts else "database")
            elif isinstance(g, str) and g:
                parts = sorted(p.strip() for p in g.split("+") if p.strip())
                out.append("+".join(parts) if parts else "database")
            else:
                out.append("database")
        return out
    n = len(row_df)
    tags: list[str] = []
    cols = [c for c in ("pubchem", "written", "edits") if c in row_df.columns]
    arrs = {c: row_df[c].to_numpy() for c in cols}
    for i in range(n):
        parts = sorted(c for c in cols if arrs[c][i] > 0.5)
        tags.append("+".join(parts) if parts else "database")
    return tags


def _mean_finite(df: pd.DataFrame, col_names: tuple[str, ...]) -> np.ndarray:
    mat = np.column_stack([df[c].to_numpy(dtype=np.float64) for c in col_names])
    fin = np.isfinite(mat)
    cnt = fin.sum(axis=1)
    tot = np.where(fin, mat, 0.0).sum(axis=1)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def _safe_std(v: np.ndarray) -> float:
    fin = v[np.isfinite(v)]
    if len(fin) < 2:
        return 1.0
    sd = float(fin.std())
    return sd if sd > 1e-12 else 1.0


def _tok_col_for(prefix: str) -> str:
    return "fp4_n_tokens" if prefix.startswith("fp4") else "wr1_n_tokens"


def _compute_single_judge_stats(
    df: pd.DataFrame,
    sc: np.ndarray,
    fs: np.ndarray,
    mn: np.ndarray,
    mx: np.ndarray,
    sd: np.ndarray,
    nh: np.ndarray,
    nt: np.ndarray,
    gtags: list[str],
) -> dict[str, np.ndarray]:
    """Compute scale-invariant (`std`-normalized) within-slate & within-formula arrays for ONE judge."""
    n = len(df)
    net = sc - fs
    srange = mx - mn
    net_h = np.where(np.isfinite(net) & (nh > 0), net / np.maximum(nh, 1.0), np.nan)
    net_t = np.where(np.isfinite(net) & (nt > 0), net / np.maximum(nt, 1.0), np.nan)

    keys = (
        "score_z",
        "score_gap_norm",
        "score_group_lead_norm",
        "score_formula_z",
        "score_formula_lead_norm",
        "score_margin_norm",
        "net_z",
        "net_gap_norm",
        "net_group_lead_norm",
        "net_formula_z",
        "net_formula_lead_norm",
        "net_margin_norm",
        "net_per_heavy_z",
        "net_per_tok_z",
        "spec_min_z",
        "spec_min_formula_z",
        "spec_std_z",
        "spec_range_norm",
    )
    alloc = {k: np.full(n, np.nan, dtype=np.float64) for k in keys}
    pl = df["place"].to_numpy()
    sm = df["smiles"].astype(str).to_numpy()
    gcols = [c for c in ("panel", "split", "molecule_id") if c in df.columns]

    for idx in df.groupby(gcols, sort=False).indices.values():
        r = idx[pl[idx] > 0]
        if not len(r):
            continue
        fg = _formula_group_arrays(sm[r])
        tags_r = [gtags[i] for i in r]

        v_sc = sc[r]
        if np.isfinite(v_sc).any():
            sc_sd = _safe_std(v_sc)
            alloc["score_z"][r] = _slate_z(v_sc)
            alloc["score_gap_norm"][r] = (v_sc - float(np.nanmax(v_sc))) / sc_sd
            alloc["score_group_lead_norm"][r] = _group_lead_by_flags(v_sc, tags_r) / sc_sd
            fz, fl = _formula_z_and_lead(v_sc, fg)
            alloc["score_formula_z"][r] = fz
            alloc["score_formula_lead_norm"][r] = fl / sc_sd
            alloc["score_margin_norm"][r] = _margin_to_best_other(v_sc) / sc_sd
            alloc["spec_range_norm"][r] = srange[r] / sc_sd

        v_net = net[r]
        if np.isfinite(v_net).any():
            net_sd = _safe_std(v_net)
            alloc["net_z"][r] = _slate_z(v_net)
            alloc["net_gap_norm"][r] = (v_net - float(np.nanmax(v_net))) / net_sd
            alloc["net_group_lead_norm"][r] = _group_lead_by_flags(v_net, tags_r) / net_sd
            fz, fl = _formula_z_and_lead(v_net, fg)
            alloc["net_formula_z"][r] = fz
            alloc["net_formula_lead_norm"][r] = fl / net_sd
            alloc["net_margin_norm"][r] = _margin_to_best_other(v_net) / net_sd

        alloc["net_per_heavy_z"][r] = _slate_z(net_h[r])
        alloc["net_per_tok_z"][r] = _slate_z(net_t[r])

        v_mn = mn[r]
        if np.isfinite(v_mn).any():
            alloc["spec_min_z"][r] = _slate_z(v_mn)
            alloc["spec_min_formula_z"][r], _ = _formula_z_and_lead(v_mn, fg)
        alloc["spec_std_z"][r] = _slate_z(sd[r])

    return alloc


def attach_judge_features(
    df: pd.DataFrame,
    cache: pd.DataFrame,
    prefix: str,
    *,
    secondary_prefix: str | None = None,
) -> pd.DataFrame:
    """Attach strictly affine-invariant, scale-normalized judge features (z-space fusion for dual judge)."""
    out = df.copy()
    out["_sbase"] = out["split"].map(_split_to_base)
    tok_a = _tok_col_for(prefix)
    need_cols = [
        "split_base",
        "molecule_id",
        "smiles",
        "n_heavy_atoms",
        tok_a,
        f"{prefix}_score",
        f"{prefix}_formula_score",
        f"{prefix}_spec_min",
        f"{prefix}_spec_max",
        f"{prefix}_spec_std",
    ]
    if secondary_prefix is not None:
        tok_b = _tok_col_for(secondary_prefix)
        if tok_b not in need_cols:
            need_cols.append(tok_b)
        need_cols.extend(
            [
                f"{secondary_prefix}_score",
                f"{secondary_prefix}_formula_score",
                f"{secondary_prefix}_spec_min",
                f"{secondary_prefix}_spec_max",
                f"{secondary_prefix}_spec_std",
            ]
        )
    m = out[["_sbase", "molecule_id", "smiles"]].merge(
        cache[need_cols],
        left_on=["_sbase", "molecule_id", "smiles"],
        right_on=["split_base", "molecule_id", "smiles"],
        how="left",
    )
    gtags = _group_tag(out)
    nh = m["n_heavy_atoms"].to_numpy(dtype=np.float64)

    sa = _compute_single_judge_stats(
        out,
        m[f"{prefix}_score"].to_numpy(dtype=np.float64),
        m[f"{prefix}_formula_score"].to_numpy(dtype=np.float64),
        m[f"{prefix}_spec_min"].to_numpy(dtype=np.float64),
        m[f"{prefix}_spec_max"].to_numpy(dtype=np.float64),
        m[f"{prefix}_spec_std"].to_numpy(dtype=np.float64),
        nh,
        m[tok_a].to_numpy(dtype=np.float64),
        gtags,
    )

    if secondary_prefix is None:
        out["j_available"] = np.isfinite(m[f"{prefix}_score"].to_numpy(dtype=np.float64)).astype(np.float64)
        for k, arr in sa.items():
            out[f"j_{k}"] = arr
    else:
        tok_b = _tok_col_for(secondary_prefix)
        sb = _compute_single_judge_stats(
            out,
            m[f"{secondary_prefix}_score"].to_numpy(dtype=np.float64),
            m[f"{secondary_prefix}_formula_score"].to_numpy(dtype=np.float64),
            m[f"{secondary_prefix}_spec_min"].to_numpy(dtype=np.float64),
            m[f"{secondary_prefix}_spec_max"].to_numpy(dtype=np.float64),
            m[f"{secondary_prefix}_spec_std"].to_numpy(dtype=np.float64),
            nh,
            m[tok_b].to_numpy(dtype=np.float64),
            gtags,
        )
        av_a = np.isfinite(m[f"{prefix}_score"].to_numpy(dtype=np.float64))
        av_b = np.isfinite(m[f"{secondary_prefix}_score"].to_numpy(dtype=np.float64))
        out["j_available"] = (av_a | av_b).astype(np.float64)
        # Strictly z-space / normalized-space fusion (zero raw-nat scale distortion!)
        for k in sa:
            va, vb = sa[k], sb[k]
            both = np.isfinite(va) & np.isfinite(vb)
            out[f"j_{k}"] = np.where(both, 0.5 * (va + vb), np.where(np.isfinite(va), va, vb))
        out["j_b_net_z"] = sb["net_z"]
        out["j_b_net_formula_z"] = sb["net_formula_z"]
        out["j_b_spec_min_z"] = sb["spec_min_z"]
        out["j_a_minus_b_z"] = sa["score_z"] - sb["score_z"]
        out["j_a_minus_b_net_z"] = sa["net_z"] - sb["net_z"]
        out["j_min_ab_net_z"] = np.fmin(sa["net_z"], sb["net_z"])
        out["j_min_ab_formula_z"] = np.fmin(sa["net_formula_z"], sb["net_formula_z"])

    # Formula-prior-cancelled `j_net_z` / `j_net_formula_z` inside multi-modal consensus!
    out["j_quad_agree_z"] = _mean_finite(
        out, ("j_net_z", "fragment_explanation_z", "tower_score_z", "fingerprint_separation_score_z")
    )
    out["j_quad_formula_z"] = _mean_finite(
        out,
        (
            "j_net_formula_z",
            "fragment_explanation_formula_z",
            "tower_score_formula_z",
            "fingerprint_separation_score_formula_z",
        ),
    )
    out["j_penta_agree_z"] = _mean_finite(
        out, ("j_net_z", "fragment_explanation_z", "tower_score_z", "fingerprint_separation_score_z", "rtr_d2z_z")
    )
    out["j_penta_formula_z"] = _mean_finite(
        out,
        (
            "j_net_formula_z",
            "fragment_explanation_formula_z",
            "tower_score_formula_z",
            "fingerprint_separation_score_formula_z",
            "rtr_d2z_formula_z",
        ),
    )
    return out.drop(columns=["_sbase"])
