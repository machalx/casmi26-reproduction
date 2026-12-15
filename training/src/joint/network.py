
import torch
from pydantic import ConfigDict
from torch import nn
from torch.nn import functional

from src.common.datamodels import FrozenModel
from src.joint.heads_network import JointHeadsConfig, JointHeadsNetwork, MeasurementReadingTensors
from src.towers.datamodels import TwoTowerConfig
from src.towers.network import TwoTowerNetwork


class JointEncoderConfig(FrozenModel):
    """The joint encoder's shape: the towers it starts from (their reader and structure tower) and the new layers."""

    towers: TwoTowerConfig
    heads: JointHeadsConfig


class SpectraTensors(FrozenModel):
    """Spectra as the reader takes them, one row each: peaks (`mzs`, `intensities`, zeros after the last), the
    precursor m/z, the adduct code and the 15 condition features."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: torch.Tensor
    intensities: torch.Tensor
    precursor_mzs: torch.Tensor
    adduct_codes: torch.Tensor
    conditions: torch.Tensor

    def __len__(self) -> int:
        return len(self.precursor_mzs)


class GroupTensors(FrozenModel):
    """Adduct groups over a `SpectraTensors`: `slots` [groups, k] the rows of each group's spectra (-1 pads), each
    group's adduct code and neutral mass, and whether its spectra are generated."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    slots: torch.Tensor
    adducts: torch.Tensor
    neutral_masses: torch.Tensor
    generated: torch.Tensor


class JointEncoderNetwork(nn.Module):
    """The towers' reader and structure tower, the heads' new layers, and the generated leg's fusing map."""

    def __init__(self, config: JointEncoderConfig):
        super().__init__()
        self.config = config
        self.towers = TwoTowerNetwork(config.towers)
        self.heads = JointHeadsNetwork(config.heads)
        width = config.heads.width
        self.generated_fuse = nn.Linear(width, width)
        nn.init.zeros_(self.generated_fuse.weight)
        nn.init.zeros_(self.generated_fuse.bias)
        self.missing_generated = nn.Parameter(torch.zeros(width))

    def start_from_towers(self, towers: TwoTowerNetwork) -> None:
        """Take the towers' weights (reader and structure tower) and start the fusing layer as their structure output
        layer: before any step a structure's vector is theirs."""
        self.towers.load_state_dict(towers.state_dict())
        self.heads.start_from_tower_output(towers.structure_tower.output)

    def tower_parameters(self) -> list[nn.Parameter]:
        """The weights started from the towers (the reader and the structure tower): trained at the lower rate."""
        return list(self.towers.parameters())

    def new_parameters(self) -> list[nn.Parameter]:
        """The new layers and heads: trained at the higher rate."""
        tower_ids = {id(parameter) for parameter in self.towers.parameters()}
        return [parameter for parameter in self.parameters() if id(parameter) not in tower_ids]

    # ---- the measurement side --------------------------------------------------------------------------------------

    def read(self, spectra: SpectraTensors, groups: GroupTensors) -> MeasurementReadingTensors:
        """The readings of `groups` of `spectra`."""
        hidden = self.towers.spectrum_tower.read(
            spectra.mzs, spectra.intensities, spectra.precursor_mzs, spectra.adduct_codes
        )
        present = groups.slots >= 0
        safe = groups.slots.clamp(min=0)
        return self.heads.read(
            hidden[safe],
            spectra.conditions[safe],
            present,
            groups.adducts,
            groups.neutral_masses,
            groups.generated,
        )

    # ---- the structure side ----------------------------------------------------------------------------------------

    def structure_hidden(self, bits: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """The bits leg's hidden vector of 1,024 of each structure: `bits[offsets[s]:offsets[s + 1]]` are structure
        s's set bits (`offsets` has one more entry than structures)."""
        tower = self.towers.structure_tower
        summed = functional.embedding_bag(bits, tower.bit_vectors.weight, offsets[:-1], mode="sum")
        return tower.hidden(summed)

    def structure_parts(self, hidden: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """The bits leg through the fusing layer, with the mass and formula, before its length is set to 1."""
        return self.heads.structure_fuse(hidden) + self.heads.structure_features(features)

    @staticmethod
    def bits_vectors(parts: torch.Tensor) -> torch.Tensor:
        """The bits-only vectors of length 1, from `structure_parts`."""
        return functional.normalize(parts, dim=1)

    def fused_vectors(self, parts: torch.Tensor, generated: torch.Tensor, has_generated: torch.Tensor) -> torch.Tensor:
        """The fused vectors of length 1: the bits leg (`structure_parts`) with each structure's generated vector, or
        the learned vector in its place where `has_generated` is False (its row of `generated` is then not read)."""
        leg = torch.where(has_generated[..., None], generated, self.missing_generated.expand_as(generated))
        return functional.normalize(parts + self.generated_fuse(leg), dim=-1)
