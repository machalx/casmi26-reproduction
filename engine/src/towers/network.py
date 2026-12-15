
import torch
from torch import nn
from torch.nn import functional

from src.encoder.datamodels import SpectrumEncoderConfig
from src.encoder.network import SpectrumEncoderNetwork
from src.towers.datamodels import TwoTowerConfig
from src.towers.peak_pair_encoder import PeakPairEncoder
from src.towers.three_leg_tower import ThreeLegSpectrumTower


class StructureTower(nn.Module):
    """A structure's embedding from the bits its fingerprint has set."""

    def __init__(self, config: TwoTowerConfig):
        super().__init__()
        # One more row than bits: the padding that fills a structure's row of bits, which adds nothing.
        self.padding_bit = config.fingerprint_size
        self.bit_vectors = nn.EmbeddingBag(
            config.fingerprint_size + 1, config.structure_hidden_size, mode="sum", padding_idx=self.padding_bit
        )
        layers: list[nn.Module] = [nn.LayerNorm(config.structure_hidden_size), nn.ReLU()]
        for _ in range(config.structure_hidden_layers):
            layers += [
                nn.Linear(config.structure_hidden_size, config.structure_hidden_size),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            ]
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(config.structure_hidden_size, config.embedding_size)

    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        """One embedding of length 1 for each row of `bits`: the positions of a structure's set bits, padded with
        `padding_bit`."""
        return functional.normalize(self.output(self.hidden(self.bit_vectors(bits))), dim=1)


class TwoTowerNetwork(nn.Module):
    """A spectrum tower and a structure tower with embeddings of one length."""

    def __init__(self, config: TwoTowerConfig):
        super().__init__()
        self.config = config
        if config.spectrum_legs and config.pair_peaks:
            raise ValueError("the spectrum tower of three legs has no peak-pair attention")
        self.spectrum_tower = (
            ThreeLegSpectrumTower(config)
            if config.spectrum_legs
            else SpectrumEncoderNetwork(
                SpectrumEncoderConfig(
                    **config.model_dump(include=set(SpectrumEncoderConfig.model_fields) - {"fingerprint_size"})
                )
            )
        )
        self.structure_tower = StructureTower(config)
        self.peak_pairs = PeakPairEncoder(config.pair_peaks, config.hidden_size) if config.pair_peaks else None

    def embed_spectra(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        conditions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One embedding of length 1 a spectrum. `conditions` (`condition_features`, a row a spectrum) is read only by
        the tower of three legs, which needs it."""
        if self.config.spectrum_legs:
            if conditions is None:
                raise ValueError("the spectrum tower of three legs reads the acquisition conditions")
            return self.spectrum_tower(mzs, intensities, precursor_mzs, adduct_codes, conditions)
        if self.peak_pairs is None:
            return self.spectrum_tower(mzs, intensities, precursor_mzs, adduct_codes)
        hidden = self.spectrum_tower.read(mzs, intensities, precursor_mzs, adduct_codes)
        hidden = hidden + self.peak_pairs(mzs, intensities, precursor_mzs)
        return functional.normalize(self.spectrum_tower.output(hidden), dim=1)

    def embed_structures(self, bits: torch.Tensor) -> torch.Tensor:
        return self.structure_tower(bits)
