"""Training-only reconstruction of the observed nominal fragment distribution from z."""

import math

import torch
from torch import nn
from torch.nn import functional as F

FRAGMENT_BINS = 1000
PRECURSOR_GAP_DA = 2.0


class PeakReconstructionHead(nn.Sequential):
    """The auxiliary decoder sees only the final spectrum vector."""

    def __init__(self, embedding_size: int):
        super().__init__(nn.Linear(embedding_size, 128), nn.GELU(), nn.Linear(128, FRAGMENT_BINS))


@torch.no_grad()
def fragment_histogram(mzs: torch.Tensor, heights: torch.Tensor, precursor: torch.Tensor) -> torch.Tensor:
    """Square-root intensities after merging positive peaks in nominal m/z bins below the precursor region.

    The training arrays already hold square roots of relative intensities. Square them before combining peaks.
    The output uses m/z bins 0 to 999 and round-half-up, like the paired-scan diagnostic.
    """
    valid = (
        torch.isfinite(mzs)
        & torch.isfinite(heights)
        & torch.isfinite(precursor[:, None])
        & (mzs > 0)
        & (heights > 0)
        & (mzs < precursor[:, None] - PRECURSOR_GAP_DA)
        & (mzs < FRAGMENT_BINS - 0.5)
    )
    bins = torch.where(valid, mzs, 0).add(0.5).floor().long()
    intensities = torch.where(valid, heights.float().square(), 0)
    return intensities.new_zeros((len(mzs), FRAGMENT_BINS)).scatter_add_(1, bins, intensities).sqrt_()


def peak_reconstruction_loss(logits: torch.Tensor, roots: torch.Tensor, loss: str) -> torch.Tensor:
    """Compare predicted and target distributions by cosine distance or normalized cross-entropy.

    Empty targets have weight zero. Normalize the cross-entropy's initial scale by the uniform predictor's loss,
    log(number of bins), so the same weight is a reasonable starting point for both losses.
    """
    total = roots.sum(dim=1)
    kept = total > 0
    logits = logits.float()
    if loss == "cosine":
        per_row = 1 - F.cosine_similarity(logits.softmax(dim=1), roots, dim=1)
    elif loss == "cross-entropy":
        target = roots / total[:, None].clamp_min(torch.finfo(roots.dtype).tiny)
        per_row = -(target * logits.log_softmax(dim=1)).sum(dim=1) / math.log(FRAGMENT_BINS)
    else:
        raise ValueError(f"unknown peak reconstruction loss {loss!r}")
    return per_row.masked_fill(~kept, 0).sum() / kept.sum().clamp_min(1)
