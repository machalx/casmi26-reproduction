"""Morgan and the attributed published selections in one raw seven-block layout."""

import hashlib

import numpy as np

from src.public_stack.selected_fingerprint import FIRST_BLOCK_BITS, RAW_BITS

UNION_LAYOUT = "morgan4096-union-published10226"
UNION_ROLE = "paired-morgan-union-pilot"
UNION_BITS = 12_858
PUBLISHED_BITS = 10_226
PUBLISHED_SELECTION_FILE_SHA256 = "c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677"
PUBLISHED_SELECTION_VALUES_SHA256 = "4b03cffc9d3c700df13bf6400723e077f2a3998aaf9c26285d84445ce1bcd9f7"
PUBLISHED_CREDIT = {
    "release_card": "https://www.kaggle.com/datasets/dmitriigluzdov/casmi26-fold-safe-fpnet",
    "selection_card": "https://www.kaggle.com/datasets/ahmedberatozer/casmi26-v2-pool",
    "positions_file": "fp_bits.npy",
    "release_author": "Dmitrii Gluzdov",
    "selection_recipe_author": "Ahmed Berat Özer",
    "terms": (
        "Copied positions retain their source terms. Competition-derived material is non-commercial with attribution."
    ),
    "selection_inputs": "CASMI 2026 organizer train.parquet and COCONUT (CC BY 4.0)",
    "coconut_source": "https://coconut.naturalproducts.net/download",
    "positions_file_sha256": PUBLISHED_SELECTION_FILE_SHA256,
}
UNION_SUPERVISION = {"union-morgan4096": "morgan4096", "union-full12858": "union12858"}


def verify_published_positions(positions: np.ndarray) -> None:
    if (
        positions.shape != (PUBLISHED_BITS,)
        or positions.dtype.kind not in "iu"
        or np.any(positions < 0)
        or np.any(positions >= RAW_BITS)
        or hashlib.sha256(positions.astype("<i4").tobytes()).hexdigest() != PUBLISHED_SELECTION_VALUES_SHA256
    ):
        raise ValueError("the fingerprint positions differ from the exact published selection")


def published_indices(positions: np.ndarray, layout: dict) -> np.ndarray:
    """Verify that the union contains all Morgan positions and exactly the pinned published selection."""
    indices = np.asarray(layout["published_indices"])
    if (
        positions.shape != (UNION_BITS,)
        or positions.dtype.kind not in "iu"
        or not np.array_equal(positions[:FIRST_BLOCK_BITS], np.arange(FIRST_BLOCK_BITS))
        or np.any(positions[1:] <= positions[:-1])
        or indices.shape != (PUBLISHED_BITS,)
        or indices.dtype.kind not in "iu"
        or indices.min() < 0
        or indices.max() >= UNION_BITS
        or layout["credit"] != PUBLISHED_CREDIT
    ):
        raise ValueError("the union must contain the complete Morgan block and its attributed published gather")
    values = positions[indices]
    if hashlib.sha256(
        values.astype("<i4").tobytes()
    ).hexdigest() != PUBLISHED_SELECTION_VALUES_SHA256 or not np.array_equal(
        np.union1d(np.arange(FIRST_BLOCK_BITS), values), positions
    ):
        raise ValueError("the union mapping differs from the exact published selection")
    return indices.astype(np.int64)


def union_axes(published: np.ndarray) -> tuple[np.ndarray, dict]:
    """Build the sorted union while retaining the original publication's axis order."""
    if published.shape != (PUBLISHED_BITS,) or published.dtype.kind not in "iu":
        raise ValueError("expected the pinned integer published fingerprint positions")
    positions = np.union1d(np.arange(FIRST_BLOCK_BITS), published)
    layout = {
        "credit": PUBLISHED_CREDIT,
        "published_indices": np.searchsorted(positions, published).tolist(),
    }
    published_indices(positions, layout)
    return positions, layout
