
from enum import IntEnum, StrEnum

import numpy as np
from pydantic import ConfigDict, Field

from src.chem.adduct import TEST_ADDUCTS
from src.common.datamodels import FrozenModel
from src.graph.datamodels import GraphEncoderConfig
from src.spectra.datamodels import AcquisitionConditions


# 0.64 of a spectrum's intensity. The six others counted reach under a half.
GENERATOR_ADDUCTS = ("[M+H]+", "[M-H]-")


class MatchConfig(FrozenModel):

    tolerance_ppm: float = Field(default=10.0, gt=0.0)
    tolerance_floor: float = Field(default=0.002, ge=0.0)
    # Every peak from this many Da under the precursor's m/z upwards is left out of the comparison, and no channel
    # lies there: every candidate of the formula shares the precursor.
    precursor_margin_below: float = Field(default=1.6, ge=0.0)

    isotope_copies_out: bool = True
    # Optional peak-richness scan-weighting saturation cap (e.g. 5, matching `FULL_WEIGHT_PEAKS`): each voting scan
    # weighs `min(len(measured.mzs), cap)` within its condition, and each condition weighs the mean richness of its
    # scans across conditions. Hard saturation at <=5 protects clean low-CE 1-2 bond scans from 60 eV shattered scans.
    # None keeps the legacy unweighted condition mean (bit-exact S103-S107 parity).
    peak_weight_cap: int | None = Field(default=None, ge=1)
    # Optional relative weight in [0, 1] for non-direct adduct conditions (`adduct not in GENERATOR_ADDUCTS`) ONLY when
    # the molecule also has at least one voting direct-ion condition. Pure non-direct molecules always score at full
    # weight 1.0. Set 0.0 for pure-fallback mode (skip non-direct scans when direct scans vote), (0, 1) to damp
    # non-direct fallback conditions on mixed-adduct molecules, or None for equal condition weight 1.0.
    nondirect_condition_weight: float | None = Field(default=None, ge=0.0, le=1.0)


class NeighbourMatchConfig(FrozenModel):

    neighbours: int = Field(default=3, ge=1)
    floor: float = Field(default=0.5, ge=0.0, le=1.0)
    match: MatchConfig = MatchConfig()


class GeneratedSpectrum(FrozenModel):
    """A candidate's generated spectrum under one condition: distinct ion m/z, sorted, and the share of intensity at
    each. The shares sum to 1."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mzs: np.ndarray
    shares: np.ndarray


class SpectrumCondition(FrozenModel):
    """What a generator reads of a measured spectrum: its adduct and how it was measured. Never its peaks."""

    adduct: str
    acquisition: AcquisitionConditions = AcquisitionConditions()


class FragmentPooling(StrEnum):


    MEAN = "mean"
    # The fragment's atoms weighted by a learned score (GLACIER's attention pooling); the rest stays a mean.
    ATTENTION = "attention"
    # Neither mean: the cut bonds' ends and the fragment's formula alone (an ablation).
    CUT_ONLY = "cut-only"


class ConditionMode(StrEnum):


    STATE = "state"
    # Only the adduct: the instrument and the energy never reach the network (the family's control).
    NONE = "none"
    # The instrument and the energy enter late, as a low-rank product of a map of the fragment state and a map of
    # the condition, added to the channel logits.
    LATE = "late"
    # The instrument and the energy only shift the logits by a learned table over bonds broken and channel, times a
    # small vector function of the condition.
    DEPTH = "depth"
    # The whole condition scales and shifts the fragment state before the head.
    FILM = "film"


class SpectrumLoss(StrEnum):


    COSINE = "cosine"
    # One minus the spectral entropy similarity of the measured shares and the landed shares.
    ENTROPY = "entropy"
    # The square-root cosine with every peak's share weighted by its m/z.
    MASS_WEIGHTED = "mass-weighted"
    # The cross-entropy of the measured shares under the landed shares.
    CROSS_ENTROPY = "cross-entropy"


class FragmentGeneratorConfig(FrozenModel):

    graph: GraphEncoderConfig = GraphEncoderConfig()
    builder_hidden: int = Field(default=512, gt=0)
    head_hidden: tuple[int, ...] = (512, 256)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    # The adducts of the condition's one-hot part, in order; the generator is trained for `GENERATOR_ADDUCTS`.
    adducts: tuple[str, ...] = tuple(TEST_ADDUCTS)
    max_bonds: int = Field(default=2, ge=1, le=3)
    # The control of section 9, connection 12: the generator's losses do not reach the atom states.
    detach_atom_states: bool = False
    # The graph vector added to every fragment's state: what else the molecule is, beside the two sides of the cut.
    graph_context: bool = False
    pooling: FragmentPooling = FragmentPooling.MEAN
    # Attention layers among a candidate's fragments and its graph token, before the softmax (section 9, connection 8).
    interaction_layers: int = Field(default=0, ge=0)
    condition_mode: ConditionMode = ConditionMode.STATE
    # The rank of the late condition's product, and the size of the depth shift's condition vector.
    condition_rank: int = Field(default=8, ge=1)
    # Small neutral losses a fragment may also lose, each a channel slot of its own after the charge carrier's
    # (`src.forward.fragment_channels.NEUTRAL_LOSSES`): a third cut without a third bond. None keeps today's ten
    # channels a fragment, the second slot masked.
    channel_losses: tuple[str, ...] = ()


class WrongStructureQuota(FrozenModel):

    library: int = Field(default=3, ge=0)
    pubchem: int = Field(default=6, ge=0)
    coconut: int = Field(default=3, ge=0)
    edits: int = Field(default=3, ge=0)
    # PubChem's isomers drawn for a group, of which the `pubchem` the network scores highest are kept (no gradient).
    pubchem_drawn: int = Field(default=12, ge=0)

    @property
    def total(self) -> int:
        return self.library + self.pubchem + self.coconut + self.edits


class ForwardTrainingConfig(FrozenModel):

    steps: int = Field(default=20_000, ge=1)
    # Spectra a step; with wrong structures each brings its group.
    batch_size: int = Field(default=64, ge=1)
    learning_rate: float = Field(default=3e-4, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    warmup_steps: int = Field(default=1_000, ge=0)
    evaluate_every: int = Field(default=1_000, ge=1)
    # Structures of the training library set aside to choose the weights by (never the tuning or validation ones).
    # 0 with --everything: nothing is held out, and the last weights are kept.
    held_out_structures: int = Field(default=2_000, ge=0)
    # A training structure's fragment set larger than this is left out of training (at prediction every size runs).
    max_fragments: int = Field(default=768, ge=1)
    seed: int = 0
    wrong_structures: WrongStructureQuota | None = None
    rank_weight: float = Field(default=1.0, ge=0.0)
    rank_temperature: float = Field(default=0.05, gt=0.0)
    rank_margin: float = Field(default=0.4, ge=0.0)
    rank_from_step: int = Field(default=2_000, ge=0)
    # The guard: a measured loss that is not finite or rises over this many times the last one stops the training.
    loss_rise_limit: float = Field(default=1.5, gt=1.0)

    clip_norm: float = Field(default=1.0, gt=0.0)
    spectrum_loss: SpectrumLoss = SpectrumLoss.COSINE


class RecordState(IntEnum):

    OK = 0
    # RDKit cannot read the SMILES.
    UNREADABLE = 1
    # More heavy atoms than the generator reads (96): the record keeps the fingerprint bits.
    TOO_LARGE = 2
    # No bond to break, or no channel that can exist.
    NO_CHANNEL = 3
    # Making it raised an error (caught for that structure, counted and reported).
    FAILED = 4


class Exposure(IntEnum):

    # The record is a prediction for a structure the network never saw.
    UNSEEN = 0
    # The network's weights were chosen on it (its held-out structures).
    SELECTION = 1
    # The network was fitted to measured spectra of it.
    TRAINED = 2
    # A serving shard carries no per-structure training information.
    UNRECORDED = 3


class SyntheticRecord(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    structure_key: str
    smiles: str
    # NaN and empty for a SMILES RDKit cannot read.
    exact_mass: float
    formula: str
    state: RecordState
    exposure: Exposure = Exposure.UNSEEN
    atom_count: int = 0
    fragment_count: int = 0
    bits: np.ndarray = np.zeros(0, dtype=np.uint16)
    # One entry a grid adduct: the ions' m/z by increasing m/z (float32), their stored shares [ions, settings]
    # (uint8) and their channel codes `(bonds broken - 1) x 5 + hydrogens moved + 2` (uint8). Empty unless OK.
    mzs: tuple[np.ndarray, ...] = ()
    shares: tuple[np.ndarray, ...] = ()
    channels: tuple[np.ndarray, ...] = ()

    def spectrum(self, adduct: int, setting: int) -> GeneratedSpectrum | None:
        """The generated spectrum under the grid's adduct and setting: each share read back as `(stored / 255)^2`;
        None when the record holds none."""
        if self.state != RecordState.OK or adduct >= len(self.mzs):
            return None
        return GeneratedSpectrum(
            mzs=self.mzs[adduct].astype(np.float64), shares=(self.shares[adduct][:, setting] / 255.0) ** 2
        )


class SpectrumPeaks(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spectrum_id: str
    condition: SpectrumCondition
    precursor_mz: float
    mzs: np.ndarray
    shares: np.ndarray


class PeakEvidence(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    spectra: tuple[SpectrumPeaks, ...]
    # One array a spectrum: [structures, peaks]. A structure the predictor could not read lands nothing.
    landed: tuple[np.ndarray, ...]
    # Each structure has a generated spectrum (the predictor could read it).
    generated: np.ndarray

    def lost(self, spectrum: int) -> np.ndarray:
        """Each structure's generated share that landed on no peak of the spectrum."""
        return 1.0 - self.landed[spectrum].sum(axis=1)


class LandedSpectrum(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    molecule_id: str
    spectrum_id: str
    condition: SpectrumCondition
    precursor_mz: float
    # The kept peaks, m/z sorted, and each one's share of the spectrum's intensity (after the match's cleaning).
    peak_mzs: np.ndarray
    peak_shares: np.ndarray
    # [candidates, kept peaks], in the kept pool's order.
    landed: np.ndarray
    # Each candidate's match from the peaks not kept one by one, and its share that landed on no peak.
    rest: np.ndarray
    lost: np.ndarray
    # Each candidate has a generated spectrum.
    generated: np.ndarray


class FragmentAlignmentPieces(FrozenModel):
    """Distinct connected atom sets, mass-sorted. The null arm permutes their identities."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    masses: np.ndarray
    membership: list[int]
    shuffled: list[int]
    whole_mask: int = 0  # optional for old single-chain records


class PeakTargets(FrozenModel):
    """Observed product peaks in increasing m/z, with all allowed neutral masses per peak."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    neutrals: np.ndarray
    weights: np.ndarray
