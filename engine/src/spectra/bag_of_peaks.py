
import torch
from torch import nn
from torch.nn import functional

from src.spectra.base import BaseSpectrumReader
from src.spectra.datamodels import BagOfPeaksConfig

# The precursor m/z is divided by this before it enters the network, to be of the size of the other inputs.
PRECURSOR_SCALE = 1000.0


class BagOfPeaksNetwork(BaseSpectrumReader):
    """One hidden vector for each spectrum, from its peaks, precursor and adduct."""

    def __init__(self, config: BagOfPeaksConfig):
        super().__init__()
        self.config = config
        self.peak_vectors = nn.Parameter(torch.randn(config.bins, config.hidden_size) * 0.02)
        self.loss_vectors = nn.Parameter(torch.randn(config.bins, config.hidden_size) * 0.02)
        self.adduct_vectors = nn.Embedding(len(config.adducts), config.hidden_size)
        self.precursor_layer = nn.Linear(1, config.hidden_size)
        layers: list[nn.Module] = [nn.LayerNorm(config.hidden_size), nn.ReLU()]
        for _ in range(config.hidden_layers):
            layers += [nn.Linear(config.hidden_size, config.hidden_size), nn.ReLU(), nn.Dropout(config.dropout)]
        self.hidden = nn.Sequential(*layers)

    def read(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        added: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One hidden vector for each spectrum."""
        last_bin = self.config.bins - 1
        peak_bins = (mzs / self.config.bin_width).long().clamp(0, last_bin)
        loss_bins = ((precursor_mzs[:, None] - mzs) / self.config.bin_width).long().clamp(0, last_bin)
        inputs = (
            functional.embedding_bag(peak_bins, self.peak_vectors, per_sample_weights=intensities, mode="sum")
            + functional.embedding_bag(loss_bins, self.loss_vectors, per_sample_weights=intensities, mode="sum")
            + self.adduct_vectors(adduct_codes)
            + self.precursor_layer(precursor_mzs[:, None] / PRECURSOR_SCALE)
        )
        if added is not None:
            inputs = inputs + added
        return self.hidden(inputs)
