
import torch
from torch import nn
from torch.nn import functional

from src.spectra.acquisition import CONDITION_FEATURES
from src.spectra.bag_of_peaks import PRECURSOR_SCALE
from src.towers.datamodels import TwoTowerConfig


class ThreeLegSpectrumTower(nn.Module):
    """A spectrum's embedding of length 1 from its fragments, its neutral losses and its conditions."""

    def __init__(self, config: TwoTowerConfig):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        self.peak_vectors = nn.Parameter(torch.randn(config.bins, hidden) * 0.02)
        self.loss_vectors = nn.Parameter(torch.randn(config.bins, hidden) * 0.02)
        self.adduct_vectors = nn.Embedding(len(config.adducts), hidden)
        self.condition_layer = nn.Linear(CONDITION_FEATURES + 1, hidden)
        self.fragment_leg = _leg(hidden)
        self.loss_leg = _leg(hidden)
        self.condition_leg = _leg(hidden)
        layers: list[nn.Module] = [nn.Linear(3 * hidden, hidden), nn.LayerNorm(hidden), nn.ReLU()]
        for _ in range(config.hidden_layers):
            layers += [nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(config.dropout)]
        self.fused = nn.Sequential(*layers)
        self.output = nn.Linear(hidden, config.embedding_size)

    def forward(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        conditions: torch.Tensor,
    ) -> torch.Tensor:
        """One embedding for each spectrum. `mzs` and `intensities` have one row a spectrum, zeros after its last
        peak; `conditions` one row of `condition_features` a spectrum."""
        last_bin = self.config.bins - 1
        peak_bins = (mzs / self.config.bin_width).long().clamp(0, last_bin)
        loss_bins = ((precursor_mzs[:, None] - mzs) / self.config.bin_width).long().clamp(0, last_bin)
        fragments = functional.embedding_bag(peak_bins, self.peak_vectors, per_sample_weights=intensities, mode="sum")
        losses = functional.embedding_bag(loss_bins, self.loss_vectors, per_sample_weights=intensities, mode="sum")
        condition_inputs = torch.cat([conditions, precursor_mzs[:, None] / PRECURSOR_SCALE], dim=1)
        condition = self.adduct_vectors(adduct_codes) + self.condition_layer(condition_inputs)
        legs = torch.cat([self.fragment_leg(fragments), self.loss_leg(losses), self.condition_leg(condition)], dim=1)
        return functional.normalize(self.output(self.fused(legs)), dim=1)


def _leg(hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, hidden))
