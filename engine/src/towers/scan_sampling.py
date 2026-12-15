"""Balance acquisition groups within a training structure using the existing scan draw."""

from enum import StrEnum

import numpy as np
import pandas as pd
import torch


class ScanSampling(StrEnum):
    UNIFORM = "uniform"
    SOURCE = "source"
    SOURCE_CONDITION = "source-condition"


CONDITION_COLUMNS = ("instrument_type", "collision_energy_orig_units", "collision_energy_orig")


class ScanSampler:
    """Convert one uniform deviate to a scan, with equal weight per source and optionally per condition."""

    def __init__(self, sources, conditions, by_structure, counts, device):
        blocks = np.repeat(np.arange(len(counts)), counts)
        rows = pd.DataFrame({"structure": blocks, "source": sources[by_structure]})
        group = ["structure", "source"]
        source_count = rows.groupby("structure").source.transform("nunique")
        if conditions is not None:
            rows["condition"] = conditions[by_structure]
            condition_count = rows.groupby(group).condition.transform("nunique")
            group.append("condition")
        else:
            condition_count = 1
        probabilities = 1 / (source_count * condition_count * rows.groupby(group).source.transform("size"))
        cdf = rows.assign(probability=probabilities).groupby("structure").probability.cumsum().to_numpy(copy=True)
        cdf[np.cumsum(counts) - 1] = 1
        self.boundaries = torch.as_tensor(blocks + cdf, device=device)
        self.rows = torch.as_tensor(by_structure, device=device)

    def draw(self, structures: torch.Tensor, chance: torch.Tensor) -> torch.Tensor:
        return self.rows[torch.searchsorted(self.boundaries, structures + chance.double(), right=True)]
