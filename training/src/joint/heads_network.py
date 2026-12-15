
import math

import torch
from pydantic import ConfigDict
from torch import nn
from torch.nn import functional

from src.common.datamodels import FrozenModel


class JointHeadsConfig(FrozenModel):
    """The shape of the joint encoder's new layers and heads."""

    reader_size: int = 1_024
    width: int = 256
    attention_heads: int = 4
    layers: int = 2
    feedforward_size: int = 1_024
    dropout: float = 0.1
    condition_size: int = 15
    adducts: int = 10
    # The group token's count of spectra is read up to this.
    max_spectra: int = 16
    fingerprint_size: int = 4_096
    bit_head_hidden: int = 1_024
    # The structure side's mass and formula features (`structure_features`).
    structure_feature_size: int = 14
    # The towers' structure tower's hidden width and embedding (the fusing layer starts as its output layer).
    structure_hidden_size: int = 1_024
    selector_scale: float = 0.05


class MeasurementReadingTensors(FrozenModel):
    """A batch of readings: one row a group."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector: torch.Tensor
    bit_logits: torch.Tensor
    bit_gains: torch.Tensor


class JointHeadsNetwork(nn.Module):
    """The measurement side's new layers, the structure side's fusing layer and the three heads."""

    def __init__(self, config: JointHeadsConfig):
        super().__init__()
        self.config = config
        width = config.width
        self.spectrum_layer = nn.Linear(config.reader_size, width)
        self.condition_layer = nn.Linear(config.condition_size, width)
        self.adduct_vectors = nn.Embedding(config.adducts, width)
        self.mass_layer = nn.Linear(1, width)
        self.count_vectors = nn.Embedding(config.max_spectra + 1, width)
        self.group_token = nn.Parameter(torch.randn(width) * 0.02)
        # The flag of a generated query (section 3, the generated leg); unused while the generated leg is off.
        self.generated_flag = nn.Parameter(torch.zeros(width))
        layer = nn.TransformerEncoderLayer(
            width, config.attention_heads, config.feedforward_size, config.dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(width)
        self.vector_head = nn.Linear(width, width)
        self.bit_head = nn.Sequential(
            nn.Linear(width, config.bit_head_hidden),
            nn.GELU(),
            nn.Linear(config.bit_head_hidden, config.fingerprint_size),
        )
        self.gain_head = nn.Linear(width, config.fingerprint_size)
        # Gains start near 1: softplus(0.5413) = 1.
        nn.init.zeros_(self.gain_head.weight)
        nn.init.constant_(self.gain_head.bias, 0.5413)
        self.structure_fuse = nn.Linear(config.structure_hidden_size, width)
        self.structure_features = nn.Linear(config.structure_feature_size, width)
        nn.init.zeros_(self.structure_features.weight)
        nn.init.zeros_(self.structure_features.bias)
        self.log_selector_scale = nn.Parameter(torch.tensor(math.log(config.selector_scale)))

    def start_from_tower_output(self, output: nn.Linear) -> None:
        """Set the fusing layer to the towers' structure output layer, so a structure's first vector is theirs."""
        with torch.no_grad():
            self.structure_fuse.weight.copy_(output.weight)
            self.structure_fuse.bias.copy_(output.bias)

    def read(
        self,
        spectrum_hidden: torch.Tensor,
        conditions: torch.Tensor,
        present: torch.Tensor,
        adducts: torch.Tensor,
        neutral_masses: torch.Tensor,
        generated: torch.Tensor | None = None,
    ) -> MeasurementReadingTensors:
        """The readings of groups: `spectrum_hidden` [groups, k, 1,024], `conditions` [groups, k, 15], `present`
        [groups, k] (False pads), `adducts` [groups] codes and `neutral_masses` [groups] in Da. `generated` [groups]
        marks a group of generated spectra (a structure's generated leg, a generated query): its group token carries
        the flag "generated" (section 3)."""
        tokens = self.spectrum_layer(spectrum_hidden) + self.condition_layer(conditions)
        counts = present.sum(dim=1).clamp(max=self.config.max_spectra)
        group = (
            self.group_token
            + self.adduct_vectors(adducts)
            + self.mass_layer(neutral_masses[:, None] / 1000.0)
            + self.count_vectors(counts)
        )
        if generated is not None:
            group = group + generated[:, None].to(group.dtype) * self.generated_flag
        sequence = torch.cat([group[:, None, :], tokens], dim=1)
        padding = torch.cat([torch.zeros_like(present[:, :1]), ~present], dim=1)
        hidden = self.final_norm(self.encoder(sequence, src_key_padding_mask=padding)[:, 0])
        vector = functional.normalize(self.vector_head(hidden), dim=1)
        return MeasurementReadingTensors(
            vector=vector, bit_logits=self.bit_head(vector), bit_gains=functional.softplus(self.gain_head(hidden))
        )

    def structure_vectors(self, structure_hidden: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Structures' vectors of length 1 from the frozen tower's hidden vectors and the mass and formula."""
        return functional.normalize(self.structure_fuse(structure_hidden) + self.structure_features(features), dim=1)

    def structure_bit_logits(self, structure_vectors: torch.Tensor) -> torch.Tensor:
        """Head 1 on the structure side: the same head rebuilds a structure's bits from its vector."""
        return self.bit_head(structure_vectors)

    @property
    def selector_scale(self) -> torch.Tensor:
        return self.log_selector_scale.exp()

    def selector_scores(
        self, weighted_logits: torch.Tensor, reading_of: torch.Tensor, bits: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        """The Fingerprint Selector's score of candidates, on their set bits: candidate c reads row `reading_of[c]`
        of `weighted_logits` ([readings, 4,096]: gain x logit) at its bits `bits[offsets[c]:offsets[c + 1]]`."""
        size = self.config.fingerprint_size
        lengths = offsets[1:] - offsets[:-1]
        flat = torch.repeat_interleave(reading_of, lengths) * size + bits
        summed = functional.embedding_bag(
            flat, weighted_logits.reshape(-1, 1), offsets[:-1], mode="sum", include_last_offset=False
        )
        return self.selector_scale * summed[:, 0]


def dense_selector_scores(logits: torch.Tensor, gains: torch.Tensor, candidate_bits: torch.Tensor) -> torch.Tensor:
    """The Fingerprint Selector's score over all 4,096 bits, for one reading: `sum gain x (log p if set, else
    log (1 - p))` for each row of `candidate_bits` (0 or 1). Equal to the set-bit score plus the reading's constant
    `sum gain x log sigmoid(-logit)` (acceptance 15)."""
    log_p = functional.logsigmoid(logits)
    log_not_p = functional.logsigmoid(-logits)
    return (candidate_bits * (gains * log_p) + (1 - candidate_bits) * (gains * log_not_p)).sum(dim=1)


def selector_constant(logits: torch.Tensor, gains: torch.Tensor) -> torch.Tensor:
    """The reading's constant of the Fingerprint Selector: `sum over bits of gain x log sigmoid(-logit)`."""
    return (gains * functional.logsigmoid(-logits)).sum(dim=-1)
