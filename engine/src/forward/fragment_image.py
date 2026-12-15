"""Joint product-ion mass and signed mass residual compared with its independent marginals."""

import numpy as np
import torch
from torch import nn

from src.forward.datamodels import FragmentAlignmentPieces, PeakTargets

BINS = 16
WINDOW = 0.04


def residual_cells(pieces: FragmentAlignmentPieces | None, targets: PeakTargets, mzs: np.ndarray):
    """Measured peak, image row and column, and closest piece in the original residual image."""
    return _mass_cells(None if pieces is None else pieces.masses, targets, mzs)


def _mass_cells(masses, targets, mzs):
    if masses is None or not len(masses) or not len(mzs):
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, empty, empty
    insertion = np.searchsorted(masses, targets.neutrals)
    neighbors = np.stack((insertion - 1, insertion)).clip(0, len(masses) - 1)
    residuals = (targets.neutrals - masses[neighbors]).transpose(1, 0, 2).reshape(len(mzs), -1)
    nearest = np.abs(residuals).argmin(axis=1)
    signed = residuals[np.arange(len(mzs)), nearest]
    keep = np.flatnonzero(np.abs(signed) <= WINDOW)
    rows = np.minimum((mzs[keep] / 50).astype(int), BINS - 1)
    cols = np.clip(np.floor((signed[keep] + WINDOW) * (BINS / (2 * WINDOW))).astype(int), 0, BINS - 1)
    best = neighbors[nearest[keep] % 2, keep, nearest[keep] // 2]
    return keep, rows, cols, best


def residual_image(pieces: FragmentAlignmentPieces | None, targets: PeakTargets, mzs: np.ndarray) -> np.ndarray:
    return mass_residual_image(None if pieces is None else pieces.masses, targets, mzs)


def mass_residual_image(masses, targets, mzs):
    """The original 2D image needs only sorted neutral fragment masses for a candidate."""
    image = np.zeros((BINS, BINS), dtype=np.float32)
    keep, rows, cols, _ = _mass_cells(masses, targets, mzs)
    np.add.at(image, (rows, cols), targets.weights[keep])
    return image


def marginals(images: torch.Tensor) -> torch.Tensor:
    total = images.sum(dim=(-2, -1), keepdim=True)
    return images.sum(dim=-1, keepdim=True) * images.sum(dim=-2, keepdim=True) / total.clamp_min(1e-12)


class ResidualImageRanker(nn.Sequential):
    """Small CPU scorer with the same parameters for both map representations."""

    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(8, 8, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * 8 * 8, 1),
        )
