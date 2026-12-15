"""A residual spectrum embedding informed by peak and neutral-loss separations."""

import torch
from torch import nn


class PeakPairEncoder(nn.Module):
    """Pool peak tokens after attention with a learned bias for relative locations."""

    def __init__(self, peaks: int, output_size: int, width: int = 24):
        super().__init__()
        self.peaks = peaks
        self.tokens = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, width))
        self.query_key_value = nn.Linear(width, 3 * width)
        self.relative_weights = nn.Parameter(torch.zeros(2))
        self.output = nn.Linear(width, output_size, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, mzs: torch.Tensor, intensities: torch.Tensor, precursor_mzs: torch.Tensor) -> torch.Tensor:
        weights, indices = intensities.topk(min(self.peaks, intensities.shape[1]), dim=1)
        valid = weights > 0
        fragments = mzs.gather(1, indices).masked_fill(~valid, 0.0)
        losses = precursor_mzs[:, None] - fragments
        tokens = self.tokens(torch.stack((fragments / 1000, losses / 1000, weights), dim=-1))
        query, key, value = self.query_key_value(tokens).chunk(3, dim=-1)
        separation = (fragments[:, :, None] - fragments[:, None, :]).abs()
        loss_difference = losses[:, :, None] - losses[:, None, :]
        relative = self.relative_weights[0] * (1 + separation).log().neg() + (
            self.relative_weights[1] * loss_difference.sign() * loss_difference.abs().log1p()
        )
        scores = query @ key.transpose(1, 2) / query.shape[-1] ** 0.5 + relative
        attention = scores.masked_fill(~valid[:, None, :], torch.finfo(scores.dtype).min).softmax(dim=-1)
        pooled = ((attention @ value) * weights[:, :, None]).sum(dim=1)
        return self.output(pooled / weights.sum(dim=1, keepdim=True).clamp_min(1e-8))
