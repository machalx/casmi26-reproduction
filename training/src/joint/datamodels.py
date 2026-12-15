
from enum import StrEnum

from pydantic import Field

from src.common.datamodels import FrozenModel

# A structure's representation as the cache keeps it: the mean of its heavy atoms' states, their largest values and
# the graph vector (the graph token's output), 256 numbers each.
ATOM_STATE_SIZE = 256
REPRESENTATION_SIZE = 3 * ATOM_STATE_SIZE


class GraphArm(StrEnum):
    """What of the frozen encoder's output the projection reads: `pool`, the atom states' mean and largest values
    (512 numbers); `token`, the graph vector (256)."""

    POOL = "pool"
    TOKEN = "token"


# The columns of a cached representation each arm reads.
ARM_COLUMNS: dict[GraphArm, slice] = {
    GraphArm.POOL: slice(0, 2 * ATOM_STATE_SIZE),
    GraphArm.TOKEN: slice(2 * ATOM_STATE_SIZE, REPRESENTATION_SIZE),
}


class GraphLegConfig(FrozenModel):
    """The projection of a structure's frozen graph representation into the measurement's vector space: a layer
    norm, one hidden layer with a GELU, an output of `embedding_size` numbers at length 1."""

    arm: GraphArm
    hidden_size: int = Field(default=512, gt=0)
    embedding_size: int = Field(default=256, gt=0)
    # The width of the encoder's atom states (the graph encoder's `width`).
    atom_state_size: int = Field(default=ATOM_STATE_SIZE, gt=0)

    @property
    def input_size(self) -> int:
        return (2 if self.arm == GraphArm.POOL else 1) * self.atom_state_size


class GraphLegTrainingConfig(FrozenModel):

    # Training structures drawn from those the graph encoder trained on; `held_out_structures` of them are kept out of
    # the training to choose the kept weights by their rival rate.
    structures: int = Field(default=60_000, gt=0)
    held_out_structures: int = Field(default=2_000, ge=1)
    spectra_per_structure: int = Field(default=8, ge=1)
    steps: int = Field(default=20_000, ge=1)
    batch_size: int = Field(default=256, ge=2)
    rivals: int = Field(default=15, ge=0)
    temperature: float = Field(default=0.05, gt=0.0)
    learning_rate: float = Field(default=3e-4, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    gradient_clip: float = Field(default=1.0, gt=0.0)
    # The rate rises over this share of the steps, then falls along a cosine to `final_share` of its peak, where it
    # stays (a run resumed past its planned end goes on at that floor).
    warmup_share: float = Field(default=0.05, ge=0.0, lt=1.0)
    final_share: float = Field(default=0.1, ge=0.0, le=1.0)
    evaluate_every: int = Field(default=2_000, ge=1)
    # A checkpoint is written at every measurement and when this many minutes passed since the last.
    checkpoint_minutes: float = Field(default=20.0, gt=0.0)
    seed: int = 0


class GraphLegMeasurement(FrozenModel):
    """The projection after some steps: the training loss since the last measurement, and the rival rate on the
    held-back training structures (the share of a structure's rivals of its formula that its own cosine beats, a
    tie a half, averaged over the structures with a rival)."""

    step: int
    training_loss: float
    held_out_rival_rate: float
    seconds: float


class RivalSource(StrEnum):

    LIBRARY = "library"
    EDIT = "edit"
    COCONUT = "coconut"
    PUBCHEM = "pubchem"
    HELD = "held"


class RivalChoice(StrEnum):
    """Why a nominee was kept as a close rival: among the most like the true structure by Tanimoto, or among those
    the towers score highest against one of the true structure's spectra."""

    LIKENESS = "likeness"
    TOWER = "tower"


class RivalTableConfig(FrozenModel):

    # Nominees of the true formula drawn at most, the isomer table's kinds first.
    nominees: int = Field(default=512, ge=1)
    likeness: int = Field(default=16, ge=0)
    tower: int = Field(default=16, ge=0)
    # Edit siblings asked for a true structure.
    edits: int = Field(default=64, ge=0)
    # PubChem's and the held table's structures are read within this many ppm of the true mass, then kept by formula.
    mass_tolerance_ppm: float = Field(default=0.5, gt=0.0)
    seed: int = 0


class HeadsArm(StrEnum):

    JE_AE = "je-ae"
    JE_C = "je-c"
    JE_H = "je-h"
    JE_S = "je-s"


class HeadsTrainingConfig(FrozenModel):
    """How the heads are trained on frozen features (stage B0, section 11): the wide softmax, bits only."""

    arm: HeadsArm
    steps: int = Field(default=30_000, ge=1)
    # Adduct groups a step, each of another true structure.
    batch_size: int = Field(default=256, ge=2)
    # Spectra a group at most; a group's count is drawn from 1 to this (the visible test's median is 3).
    max_group_spectra: int = Field(default=4, ge=1)
    mass_rivals: int = Field(default=15, ge=0)
    close_rivals: int = Field(default=16, ge=0)
    temperature: float = Field(default=0.05, gt=0.0)
    learning_rate: float = Field(default=3e-4, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    gradient_clip: float = Field(default=1.0, gt=0.0)
    warmup_share: float = Field(default=0.05, ge=0.0, lt=1.0)
    final_share: float = Field(default=0.1, ge=0.0, le=1.0)
    evaluate_every: int = Field(default=2_000, ge=1)
    checkpoint_minutes: float = Field(default=20.0, gt=0.0)
    # A later measurement replaces the kept weights only when its rival rate is better by more than this.
    keep_margin: float = Field(default=0.002, ge=0.0)
    seed: int = 0

    @property
    def uses_close_rivals(self) -> bool:
        return self.arm in (HeadsArm.JE_H, HeadsArm.JE_S)

    @property
    def uses_embedding_head(self) -> bool:
        return self.arm != HeadsArm.JE_AE

    @property
    def uses_selector(self) -> bool:
        return self.arm == HeadsArm.JE_S


class HeadsMeasurement(FrozenModel):
    """The heads on the tuning structures and their close rivals after some steps: the training loss since the last
    measurement; the rival rate of the fused cosine (the measure that keeps weights) and of the Fingerprint
    Selector's score, over every rival and by cell; the separating-bit rate of the fingerprint head."""

    step: int
    training_loss: float
    rival_rate: float
    selector_rival_rate: float
    separating_bit_rate: float
    rival_rate_by_cell: dict[str, float]
    selector_rival_rate_by_cell: dict[str, float]
    seconds: float
