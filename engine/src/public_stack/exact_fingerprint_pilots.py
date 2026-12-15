"""Locked comparison between short exact-target fingerprint fits."""

import numpy as np

EXACT_RAW_FIT_SHA = "4190975da2bf469d3c387da0ba5797c7aeff68ea333fc5763c0e9ca8ed1faa4e"
PCA_PILOT = "exact-pca384-4096"
HARD_PILOT = "exact-hard-rivals-4096"
EXACT_PILOT_STEPS = 4_096
HARD_POOL_SIZE = 32
HARD_RIVALS = 15
HARD_MINIMUM = 16
HARD_INDEX = "hard-rivals.npy"


def most_similar_rivals(bits: np.ndarray, counts: np.ndarray, true: int, first: int, last: int) -> np.ndarray:
    """Return fit row indices in decreasing Tanimoto order, breaking ties by row."""
    candidates = np.r_[first:true, true + 1 : last]
    intersections = np.bitwise_count(bits[candidates] & bits[true]).sum(axis=1, dtype=np.int32)
    unions = counts[candidates] + counts[true] - intersections
    similarity = intersections / np.maximum(unions, 1)
    return candidates[np.argsort(-similarity, kind="stable")[:HARD_POOL_SIZE]]


def replace_rivals(draw: np.ndarray, index: np.ndarray, seed: int, step: int) -> int:
    """Substitute the declared trailing slots without advancing the native training RNG."""
    neighbors = index[draw[:, 0]]
    eligible = neighbors[:, HARD_MINIMUM - 1] >= 0
    rows = neighbors[eligible]
    rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
    draw_keys = rng.random(rows.shape)
    draw_keys[rows < 0] = np.inf
    chosen = np.argpartition(draw_keys, HARD_RIVALS - 1, axis=1)[:, :HARD_RIVALS]
    draw[eligible, -HARD_RIVALS:] = np.take_along_axis(rows, chosen, axis=1)
    return len(rows)
