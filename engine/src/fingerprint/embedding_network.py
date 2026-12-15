
import torch
from torch import nn

from src.fingerprint.datamodels import EmbeddingFingerprintConfig
from src.spectra.acquisition import ENERGY_FEATURES, INSTRUMENT_KINDS


class EmbeddingFingerprintNetwork(nn.Module):
    """Logits of a fingerprint's bits from a spectrum's embedding, adduct and collision energy."""

    def __init__(self, config: EmbeddingFingerprintConfig):
        super().__init__()
        self.config = config
        self.input_layer = nn.Linear(config.embedding_size, config.hidden_size)
        self.adduct_vectors = nn.Embedding(len(config.adducts), config.hidden_size)
        if config.collision_energy:
            self.energy_layer = nn.Linear(ENERGY_FEATURES, config.hidden_size)
        layers: list[nn.Module] = [nn.LayerNorm(config.hidden_size), nn.ReLU()]
        for _ in range(config.hidden_layers):
            layers += [nn.Linear(config.hidden_size, config.hidden_size), nn.ReLU(), nn.Dropout(config.dropout)]
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(config.hidden_size, config.fingerprint_size)

    def forward(
        self, embeddings: torch.Tensor, adduct_codes: torch.Tensor, conditions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """One row of logits for each spectrum: `embeddings` (spectra, `embedding_size`), `adduct_codes` (positions
        in `adducts`), `conditions` (spectra, `CONDITION_FEATURES`; needed with the collision energy)."""
        return self.output(self.features(embeddings, adduct_codes, conditions))

    def features(
        self, embeddings: torch.Tensor, adduct_codes: torch.Tensor, conditions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The spectrum representation before its fingerprint output layer."""
        inputs = self.input_layer(embeddings.to(self.input_layer.weight.dtype)) + self.adduct_vectors(adduct_codes)
        if self.config.collision_energy:
            if conditions is None:
                raise ValueError("a head that reads the collision energy is given each spectrum's condition features")
            inputs = inputs + self.energy_layer(conditions[:, len(INSTRUMENT_KINDS) :].to(inputs.dtype))
        return self.hidden(inputs)
