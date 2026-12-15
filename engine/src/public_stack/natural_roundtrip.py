"""A same-formula dual encoder trained on measured sparse64 pairs and molecular fingerprints."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.public_stack.fragment_intensities import BITS
from src.round_trip_encoder.peak_channel import measured_bins
from src.round_trip_encoder.peak_objective import FRAGMENT_BINS
from src.round_trip_encoder.sparse_peak_record import sparse_peak_pairs
from src.spectra.datamodels import SpectrumPreprocessingConfig
from src.spectra.preprocessing import SpectrumPreprocessor

CLEANER = SpectrumPreprocessor(SpectrumPreprocessingConfig(precursor_margin=2.0, max_peaks=128))


def peak64_targets(spectra):
    """Use the original sparse64 measured channel. Express its retained masses on product and loss axes."""
    n = len(spectra)
    mz = np.zeros((n, 128), np.float32)
    height = np.zeros_like(mz)
    parents = np.empty(n, np.float32)
    for i, raw in enumerate(spectra):
        scan = CLEANER.preprocess(raw)
        size = len(scan.mzs)
        mz[i, :size] = scan.mzs
        height[i, :size] = scan.intensities
        parents[i] = scan.precursor_mz
    pairs = sparse_peak_pairs(measured_bins(mz, height, parents))
    result = np.zeros((n, 2, FRAGMENT_BINS), np.float32)
    for i, values in enumerate(pairs):
        masses = values[:, 0].astype(int)
        amp = values[:, 1]
        valid = amp > 0
        result[i, 0, masses[valid]] = amp[valid]
        loss = np.floor(parents[i] - masses + 0.5).astype(int)
        keep = valid & (loss > 0) & (loss < FRAGMENT_BINS)
        np.add.at(result[i, 1], loss[keep], amp[keep] ** 2)
        np.sqrt(result[i, 1], out=result[i, 1])
    result /= np.maximum(np.linalg.norm(result, axis=2, keepdims=True), 1e-12)
    return result


class NaturalRoundTrip(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectral = nn.Sequential(
            nn.Linear(2 * FRAGMENT_BINS + 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.10), nn.Linear(256, 128)
        )
        self.structural = nn.Sequential(
            nn.Linear(BITS, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.10), nn.Linear(256, 128)
        )
        self.read_bits = nn.Linear(128, BITS)
        self.read_peaks = nn.Linear(128, 2 * FRAGMENT_BINS)

    def spectrum_vector(self, x):
        return F.normalize(self.spectral(x), dim=-1)

    def structure_vector(self, x):
        return F.normalize(self.structural(x), dim=-1)

    def training_loss(self, query, bits, label, valid):
        z = self.spectrum_vector(query)
        mol = self.structure_vector(bits)
        scores = torch.einsum("bd,bkd->bk", z, mol) / 0.07
        ids = torch.arange(len(label), device=label.device)
        rank = F.cross_entropy(scores.masked_fill(~valid, -1.0e4), label, reduction="none")
        bit_prediction = F.binary_cross_entropy_with_logits(
            self.read_bits(z * 10), bits[ids, label], reduction="none"
        ).mean(dim=1)
        peak_prediction = 1 - F.cosine_similarity(
            F.softplus(self.read_peaks(mol[ids, label] * 10)), query[:, :-2], dim=1
        )
        return rank + 0.5 * bit_prediction + 0.5 * peak_prediction
