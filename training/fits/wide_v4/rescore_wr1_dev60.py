"""CASMI rescore wr1 dev60."""

from __future__ import annotations

from pathlib import Path

import numpy as np


OUT_DIR = Path("data/scratch/wide_v4")
OUT_PATH = OUT_DIR / "wr1_judge_dev60.parquet"

SPLIT_BASE_MAP: dict[str, tuple[str, str]] = {
    "t1": ("t1", "t1"),
    "t1-own": ("t1-own", "t1-own"),
    "t2-coconut": ("t2-coconut", "t2-coconut"),
    "t2-far-pubchem": ("t2-far-pubchem", "t2-far-pubchem"),
    "t3-far": ("t3-far", "t3-far"),
    "s-public.database": ("s-public", "s-public.database"),
    "s-public.pubchem": ("s-public", "s-public.database"),
    "s-public.nowhere": ("s-public", "s-public.database"),
    "s-timstof-fit.database": ("s-timstof-fit", "s-timstof-fit.database"),
    "s-timstof-fit.pubchem": ("s-timstof-fit", "s-timstof-fit.database"),
    "s-timstof-fit.nowhere": ("s-timstof-fit", "s-timstof-fit.database"),
    "p2": ("p2", "p2"),
    "p2-pubchem": ("p2", "p2"),
}


def _summarize_matrix(mat: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    """Summarize `(n_spectra + 1, n_cands)` per-spectrum log-probs into mean, formula, min, max, std."""
    spec = mat[:-1]
    form = mat[-1]
    n_cands = mat.shape[1]
    mean = np.full(n_cands, np.nan, dtype=np.float64)
    smin = np.full(n_cands, np.nan, dtype=np.float64)
    smax = np.full(n_cands, np.nan, dtype=np.float64)
    sstd = np.full(n_cands, np.nan, dtype=np.float64)
    if spec.shape[0] > 0:
        valid = np.isfinite(spec).any(axis=0)
        if valid.any():
            sv = spec[:, valid]
            mean[valid] = np.nanmean(sv, axis=0)
            smin[valid] = np.nanmin(sv, axis=0)
            smax[valid] = np.nanmax(sv, axis=0)
            sstd[valid] = np.nanstd(sv, axis=0) if spec.shape[0] > 1 else 0.0
    return {
        f"{prefix}_score": mean,
        f"{prefix}_formula_score": form.astype(np.float64),
        f"{prefix}_spec_min": smin,
        f"{prefix}_spec_max": smax,
        f"{prefix}_spec_std": sstd,
    }
