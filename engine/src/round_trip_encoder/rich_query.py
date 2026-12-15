"""A residual query vector for ranking the existing native RTE structure vectors."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.round_trip_encoder.peak_objective import FRAGMENT_BINS
from src.round_trip_encoder.sparse_peak_record import NATIVE_VALUES, SPARSE_PEAKS, unpack_sparse_peaks


def aligned_sparse64(pairs, precursor):
    """Place measured root intensities in product and neutral-loss bins; preserve the physical bin identities."""
    if pairs.shape != (len(precursor), SPARSE_PEAKS, 2):
        raise ValueError("expected measured sparse64 pairs per physical acquisition")
    if not np.isfinite(precursor).all():
        raise ValueError("invalid measured precursor")
    native_padding = np.zeros((len(pairs), NATIVE_VALUES), dtype=np.float32)
    _, product = unpack_sparse_peaks(np.column_stack((native_padding, pairs.reshape(len(pairs), -1))))
    values = np.column_stack((product, np.zeros_like(product)))
    rows, mass = np.nonzero(product)
    height = product[rows, mass]
    loss = np.floor(precursor[rows] - mass + 0.5).astype(np.intp)
    keep = (loss >= 0) & (loss < FRAGMENT_BINS)
    np.add.at(values, (rows[keep], FRAGMENT_BINS + loss[keep]), height[keep])
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
    return values


class RichQueryNetwork(nn.Module):
    """Correct a unit-length native query vector. Start at the frozen parent exactly up to roundoff."""

    def __init__(self, adducts):
        super().__init__()
        self.context = nn.Embedding(adducts, 16)
        self.spectral = nn.Sequential(nn.Linear(2 * FRAGMENT_BINS, 96), nn.GELU())
        self.fingerprint = nn.Sequential(nn.Linear(128, 96), nn.GELU())
        self.joined = nn.Sequential(
            nn.Linear(256 + 16 + 96 + 96, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, 256)
        )
        nn.init.zeros_(self.joined[-1].weight)
        nn.init.zeros_(self.joined[-1].bias)

    def forward(self, z, fp, peaks, adduct, *, blind=False):
        context_z = torch.zeros_like(z) if blind else z
        if blind:
            fp = torch.zeros_like(fp)
            peaks = torch.zeros_like(peaks)
        x = torch.cat([context_z, self.context(adduct), self.fingerprint(fp), self.spectral(peaks)], dim=-1)
        change = self.joined(x) / 16
        return F.normalize(z + change, dim=-1)
