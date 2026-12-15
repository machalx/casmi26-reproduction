"""Continue a mature spectrum reader against its original structure space on audited scan pairs."""

from typing import Literal

import numpy as np
import torch
from torch.nn import functional as F

from src.common.datamodels import FrozenModel


class PairedContinuationConfig(FrozenModel):
    steps: int = 300
    batch_size: int = 64
    learning_rate: float = 1e-5
    decoder_learning_rate: float = 0.003
    temperature: float = 0.05
    anchor_weight: float = 1.0
    reconstruction_weight: float = 0.5
    target: Literal["none", "same", "other"] = "none"
    seed: int = 0


def formula_partners(fit: np.ndarray, formulas: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """A distinct fit structure of the same formula; singletons have no such negative."""
    if len(np.unique(keys[fit])) != len(fit):
        raise ValueError("Repeated fit connectivity")
    groups: dict[str, list[int]] = {}
    for i in fit[np.argsort(keys[fit], kind="stable")]:
        groups.setdefault(str(formulas[i]), []).append(int(i))
    partners = np.full(len(keys), -1, dtype=np.int64)
    for group in groups.values():
        if len(group) > 1:
            partners[group] = np.roll(group, -1)
    return partners


def structure_loss(z, targets, negatives, has_negative, temperature):
    logits = z @ targets.T / temperature
    hard = (z * negatives).sum(dim=1) / temperature
    logits = torch.cat([logits, hard.masked_fill(~has_negative, -torch.inf)[:, None]], dim=1)
    return F.cross_entropy(logits, torch.arange(len(z), device=z.device))
