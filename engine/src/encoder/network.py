
import torch
from torch import nn
from torch.nn import functional

from src.encoder.datamodels import SpectrumEncoderConfig
from src.spectra.bag_of_peaks import BagOfPeaksNetwork


class SpectrumEncoderNetwork(BagOfPeaksNetwork):
    """A spectrum's embedding from its peaks, precursor and adduct."""

    def __init__(self, config: SpectrumEncoderConfig):
        super().__init__(config)
        self.output = nn.Linear(config.hidden_size, config.embedding_size)

    def forward(
        self, mzs: torch.Tensor, intensities: torch.Tensor, precursor_mzs: torch.Tensor, adduct_codes: torch.Tensor
    ) -> torch.Tensor:
        """One embedding of length 1 for each spectrum (the inputs of `BagOfPeaksNetwork.read`)."""
        return functional.normalize(self.output(self.read(mzs, intensities, precursor_mzs, adduct_codes)), dim=1)
