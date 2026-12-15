"""Deterministic whole-query subsampling for listwise LightGBM trainers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def query_offsets(group_sizes: Sequence[int] | np.ndarray) -> np.ndarray:
    """Starting row index of each contiguous query group in `group_sizes`."""
    sizes = np.asarray(group_sizes, dtype=np.int64)
    if sizes.ndim != 1:
        raise ValueError(f"group_sizes must be 1D, got shape {sizes.shape}")
    if len(sizes) == 0:
        return np.empty(0, dtype=np.int64)
    if np.any(sizes < 0):
        raise ValueError("group_sizes must be non-negative")
    return np.cumsum(np.concatenate(([0], sizes[:-1])))


def subsample_query_groups(
    group_sizes: Sequence[int] | np.ndarray,
    *,
    fraction: float = 0.8,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically sample whole contiguous query groups without replacement.

    Returns `(kept_query_indices, kept_row_indices)` sorted in ascending order so row contiguity is preserved.
    When `fraction >= 1.0` or there is at most one query, returns all queries and all rows unchanged.
    """
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must lie in (0, 1], got {fraction!r}")
    sizes = np.asarray(group_sizes, dtype=np.int64)
    offsets = query_offsets(sizes)
    n_queries = len(sizes)
    total_rows = int(sizes.sum()) if n_queries else 0
    if n_queries <= 1 or fraction >= 1.0:
        return np.arange(n_queries, dtype=np.int64), np.arange(total_rows, dtype=np.int64)
    n_keep = max(1, min(n_queries, round(fraction * n_queries)))
    kept_q = np.sort(np.random.default_rng(seed).choice(n_queries, size=n_keep, replace=False)).astype(np.int64)
    chunks = [np.arange(offsets[q], offsets[q] + sizes[q], dtype=np.int64) for q in kept_q if sizes[q] > 0]
    row_idx = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
    return kept_q, row_idx
