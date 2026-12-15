import re
from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Literal, Self

import numpy as np
import torch
from pydantic import ConfigDict, Field, field_validator, model_validator
from rdkit import Chem, rdBase

from src.chem.adduct import ELECTRON, TEST_ADDUCTS
from src.chem.formula import FORMULA_ELEMENTS, HYDROGEN
from src.common.datamodels import FrozenModel
from src.decoder.structure_tokens import BUDGET_ELEMENTS, OTHER_ELEMENT
from src.spectra.datamodels import BagOfPeaksConfig, SpectrumPreprocessingConfig

# A formula as RDKit writes it: element symbols with their counts, then its charge (`+`, `-`, `+2`).
_FORMULA_ATOM = re.compile(r"([A-Z][a-z]?)(\d*)")
_FORMULA_TEXT = re.compile(r"((?:[A-Z][a-z]?\d*)+)(?:([+-])(\d*))?")


class DecoderPrecision(StrEnum):

    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"
    FLOAT16 = "float16"
    AUTO_FP16 = "auto_fp16"

    def autocast_dtype(self, device: torch.device | str) -> torch.dtype | None:
        """Return the CUDA autocast dtype (`torch.float16` or `torch.bfloat16`), or `None` when autocast is off."""
        dev = torch.device(device) if isinstance(device, str) else device
        if dev.type != "cuda" or self == DecoderPrecision.FLOAT32:
            return None
        if self == DecoderPrecision.BFLOAT16:
            return torch.bfloat16
        if self == DecoderPrecision.FLOAT16:
            return torch.float16
        major, _ = torch.cuda.get_device_capability(dev)
        return torch.float16 if major < 8 else torch.bfloat16

    def resolved_dtype(self, device: torch.device | str) -> torch.dtype:
        """Effective compute dtype on `device`: `torch.float16`, `torch.bfloat16`, or `torch.float32`."""
        return self.autocast_dtype(device) or torch.float32

    def autocast_on(self, device_type: str) -> bool:
        """Whether the decoder runs under reduced-precision autocast on a device of this type (`cuda`, `cpu`)."""
        return self != DecoderPrecision.FLOAT32 and device_type == "cuda"

    def autocast(self, device: torch.device | str) -> torch.autocast:
        """Return a configured `torch.autocast` context manager for `device`."""
        dev = torch.device(device) if isinstance(device, str) else device
        dtype = self.autocast_dtype(dev)
        return torch.autocast(dev.type, dtype=dtype or torch.bfloat16, enabled=dtype is not None)


class AnalogJudgeMode(StrEnum):
    """How an analog-conditioned `DecoderStructureJudge` uses its analog memory stream (audit `#876`, Blocker 2)."""

    DEFAULT = "default"
    OFF = "off"
    SELF_MASK = "self-mask"


class MemoryStreamConfig(FrozenModel):

    name: str
    # The tokens the stream adds to a spectrum's memory, and the numbers each one is made from.
    tokens: int
    features: int


class BitStreamConfig(FrozenModel):

    # The places of the stream: 20 of the 237 far true structures have more than 64 set bits, the largest 117.
    tokens: int = 128
    # The fingerprint the bits are of: Morgan, radius 2, 4,096 bits (`bins-0.01`'s).
    bits: int = 4096
    radius: int = 2

    # starts at zero (`StreamApartAttention`), so the stream added to a trained decoder leaves it writing as it did;
    # the memory then always ends with the stream's `tokens` places. False: the stream shares the layer's
    # cross-attention with the peaks (`g2-bits`, `j1-fp`).
    apart: bool = False


class AnalogStreamConfig(FrozenModel):

    top_k: int = Field(default=4, ge=1, le=32)
    catalog_top_k: int = Field(default=0, ge=0, le=32)
    fingerprint_bits: int = Field(default=4096, ge=0)
    fingerprint_radius: int = Field(default=2, ge=1)
    graph_dim: int = Field(default=0, ge=0)
    min_similarity: float = 0.0
    catalog_min_similarity: float = 0.0
    mass_round_da: float = Field(default=0.1, gt=0.0)
    formula_deltas: bool = False

    @model_validator(mode="after")
    def _has_structure_features(self) -> Self:
        if self.fingerprint_bits == 0 and self.graph_dim == 0:
            raise ValueError("analog_stream requires Morgan fingerprint bits, graph features, or both")
        return self

    @property
    def feature_dim(self) -> int:
        return self.fingerprint_bits + self.graph_dim

    @property
    def total_tokens(self) -> int:
        return self.top_k + self.catalog_top_k


class CortexConfig(FrozenModel):

    workspace_tokens: int = Field(default=8, ge=1, le=32)
    core_layers: int = Field(default=2, ge=1, le=6)
    train_steps: int = Field(default=4, ge=1, le=8)
    eval_steps: int = Field(default=4, ge=1, le=12)
    exit_threshold: float | None = Field(default=None, gt=0.0, le=1.0)
    dropout: float = Field(default=0.1, ge=0.0, le=0.5)
    coda_mode: Literal["refine_semantic", "append"] = "refine_semantic"


class AnalogBatch(FrozenModel):
    """Retrieved analogs for a batch of query spectra `(rows, total_tokens, ...)` ready for `read`."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vectors: torch.Tensor
    similarities: torch.Tensor
    masses: torch.Tensor
    mass_deltas: torch.Tensor
    present: torch.Tensor
    heavy_atoms: torch.Tensor | None = None
    hydrogens: torch.Tensor | None = None
    sources: torch.Tensor | None = None
    # Per-slot tautomer-canonicalized connectivity keys `(rows, total_tokens)`, `""` for absent/padded slots;
    # populated only when requested (`include_connectivity_keys=True`) to avoid GPU->CPU syncs during training.
    connectivity_keys: tuple[tuple[str, ...], ...] | None = None

    def slice_rows(self, indices: torch.Tensor) -> "AnalogBatch":
        row_positions = [int(i) for i in indices.tolist()] if self.connectivity_keys is not None else None
        fields: dict = {}
        for field in type(self).model_fields:
            value = getattr(self, field)
            if value is None:
                fields[field] = None
            elif field == "connectivity_keys":
                assert row_positions is not None
                fields[field] = tuple(value[row] for row in row_positions)
            else:
                fields[field] = value[indices]
        return AnalogBatch(**fields)

    def with_first_repeated(self) -> "AnalogBatch":
        fields: dict = {}
        for field in type(self).model_fields:
            value = getattr(self, field)
            if value is None:
                fields[field] = None
            elif field == "connectivity_keys":
                fields[field] = (*value, *value[:1])
            else:
                fields[field] = torch.cat([value, value[:1]])
        return AnalogBatch(**fields)

    def masked(self, keep: torch.Tensor) -> "AnalogBatch":
        """Return a copy keeping only slots where `keep` `(rows, total_tokens)` is True, zeroing masked features."""
        keep_mask = keep.to(device=self.present.device, dtype=torch.bool)
        if keep_mask.shape != self.present.shape:
            raise ValueError(
                f"keep mask shape {tuple(keep_mask.shape)} does not match present {tuple(self.present.shape)}"
            )
        new_present = self.present.bool() & keep_mask
        keys = self.connectivity_keys
        if keys is not None:
            keys = tuple(
                tuple(key if ok else "" for key, ok in zip(row_keys, row_ok, strict=True))
                for row_keys, row_ok in zip(keys, new_present.tolist(), strict=True)
            )
        return AnalogBatch(
            vectors=torch.where(new_present[..., None], self.vectors, torch.zeros_like(self.vectors)),
            similarities=torch.where(new_present, self.similarities, torch.zeros_like(self.similarities)),
            masses=torch.where(new_present, self.masses, torch.zeros_like(self.masses)),
            mass_deltas=torch.where(new_present, self.mass_deltas, torch.zeros_like(self.mass_deltas)),
            present=new_present,
            heavy_atoms=(
                None
                if self.heavy_atoms is None
                else torch.where(new_present[..., None], self.heavy_atoms, torch.zeros_like(self.heavy_atoms))
            ),
            hydrogens=(
                None
                if self.hydrogens is None
                else torch.where(new_present, self.hydrogens, torch.zeros_like(self.hydrogens))
            ),
            sources=self.sources,
            connectivity_keys=keys,
        )


class CatalogAnalogOverride(FrozenModel):
    """Pre-encoded runtime catalog candidates overriding Path-2 (`source_id=1`) analog slots per molecule.

    Built in `src.pipeline` from B's mass-window catalog (`Catalog-Before-Writer`) and passed down into
    `src.decoder` so `src.decoder` remains strictly below `src.forward`, `src.joint`, and `src.pipeline`.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    smiles: tuple[str, ...]
    connectivity_keys: tuple[str, ...]
    structure_keys: tuple[str, ...] = ()
    # L2-normalized (or raw) RTE structure embeddings `E_c` of shape `(M, D_rte)` for exact per-reading `E_s·E_c`.
    structure_vectors: np.ndarray | None = None
    # Packed Morgan bits `(M, ceil(fingerprint_bits / 8))` uint8 matching `AnalogBankData.catalog_morgan_packed`.
    morgan_packed: np.ndarray | None = None
    # Precomputed graph vectors `(M, graph_dim)` float16/float32 matching `AnalogBankData.catalog_graph_vectors`.
    graph_vectors: np.ndarray | None = None
    # Exact neutral masses `(M,)` float64.
    exact_masses: np.ndarray
    # Discrete formula counts `(M, len(BUDGET_ELEMENTS)+1)` int16 and `(M,)` int16 when `formula_deltas` is enabled.
    heavy_atoms: np.ndarray | None = None
    hydrogens: np.ndarray | None = None
    # Fill remaining Path-2 slots (< catalog_top_k) from the bank's Path-2 catalog (deduplicated by connectivity key).
    fallback_to_bank: bool = True


class StructureDecoderConfig(FrozenModel):

    preprocessing: SpectrumPreprocessingConfig = SpectrumPreprocessingConfig()
    # The adducts the decoder knows, in the order of its adduct embedding.
    adducts: tuple[str, ...] = tuple(TEST_ADDUCTS)
    # The tokens it writes, the special ones first (`StructureVocabulary`). The trainer fills it in from the
    # structures it trains on.
    vocabulary: tuple[str, ...] = ()
    # A structure of more tokens is not read: 61 of the 269,520 training structures at 200.
    max_tokens: int = 200
    # The width of every layer, the attention heads, and the layers over the peaks and over the structure.
    size: int = 384
    heads: int = 6
    peak_layers: int = 4
    structure_layers: int = 6
    dropout: float = 0.1
    # The streams beside the peaks, in the order of their tokens in the memory. None: the peaks alone.
    streams: tuple[MemoryStreamConfig, ...] = ()
    # Numbers about how the spectrum was measured (its collision energy, its instrument), added to the token that
    # holds the precursor and the adduct: stream F. 0: none.
    acquisition_features: int = 0
    # Every token of the memory is brought to one size before the decoder attends to it. Without it nothing bounds
    # the size of the peaks' tokens; a decoder trained from the start with a stream's tokens beside them collapsed

    memory_norm: bool = False

    # the group's `group_peaks` most intense peaks. 1: one spectrum a reading, as every decoder before `g2`.
    spectra_per_reading: int = 1
    group_peaks: int = 256
    # Numbers added to each peak's token through a layer that starts at zero: its own spectrum's condition features
    # (15, `condition_features`) and its name under the formula written for (30, `src.decoder.peak_names`). 0: none.
    peak_condition_features: int = 0
    name_features: int = 0

    reads_origin: bool = False
    # The bits of the fingerprint the reader learns to predict from the group's token, at training only; 0: none.
    fingerprint_bits: int = 0
    fingerprint_hidden: int = 1024
    # With the peaks off, the memory is the one learned token itself, without the layers over the peaks: the memory

    # memory passes through the layers.
    prior_skips_reader: bool = False
    # The writer's self-attention normalises each head's queries and keys (`QueryKeyNormAttention`): without it a

    query_key_norm: bool = False
    # Each of the writer's cross-attention blocks multiplies its output by a learned gate that starts at 0

    # before it.
    cross_attention_gate: bool = False

    # `g2-bits`, whose memory and scores are then what they were.
    bit_stream: BitStreamConfig | None = None
    # A mass is given as a sine and a cosine at this many wavelengths, from the shortest to the longest, in Da.
    mass_wavelengths: int = 48
    shortest_wavelength: float = 0.02
    longest_wavelength: float = 2000.0

    # decoder before it builds, loads and resumes as it did (a checkpoint's identity holds no such key).
    # Each peak's distance to the ion of the formula written for (its exact mass under the adduct), added to the
    # peak's token through a layer that starts at zero. The measured precursor, whose mass error must not be read,
    # does not enter it. Example: under C15H10O7 and `[M+H]+` the ion is 303.0499, and a peak at 153.0182 is 150.0317
    # from it whatever the precursor was measured at.
    formula_ion_loss: bool | None = None
    # The reader's own width and heads, its tokens brought to `size` by one linear layer after its layers; the
    # writer's shape is the prior's. None: `size` and `heads`.
    reader_size: int | None = None
    reader_heads: int | None = None
    # The heads of the writer's cross-attention, which phase B trains from its start. None: `heads`.
    cross_attention_heads: int | None = None

    analog_stream: AnalogStreamConfig | None = None

    # (`network.neutral_loss_features`), added through a layer that starts at zero. The flags say whether the ion of
    # the formula written for, less the peak, is one of `NEUTRAL_LOSSES`, and whether another peak of the spectrum
    # lies one such loss above or below it. Example: a peak 162.0528 under the ion is flagged a hexose's loss.
    neutral_loss_flags: bool | None = None
    # The conditioning streams' mean token (the encoder's z, the fingerprint) added to the writer's start token through
    # a layer that starts at zero, so the writer holds the summary from its first token, not only through the
    # cross-attention.
    stream_start_token: bool | None = None

    # (`Linear -> LayerNorm -> GELU -> Linear`) instead of a bare `nn.Linear`. Off at None/False to preserve bit-exact
    # weight draw order and checkpoint identity for existing decoders.
    stream_mlp: bool | None = None

    # weight draw order, checkpoint identity, and settings fingerprints untouched.
    cortex: CortexConfig | None = None

    @property
    def reads_formula_ion(self) -> bool:
        """Whether the reader is handed the ion of the formula written for: for the peaks' distance to it
        (`formula_ion_loss`) or their neutral-loss flags (`neutral_loss_flags`)."""
        return bool(self.formula_ion_loss or self.neutral_loss_flags)

    @property
    def peak_reading(self) -> BagOfPeaksConfig:
        """How the spectra become the arrays the decoder reads: the bag-of-peaks networks' cleaning and adducts."""
        return BagOfPeaksConfig(preprocessing=self.preprocessing, adducts=self.adducts)


class DecoderTrainingConfig(FrozenModel):

    steps: int = 30_000
    # Structures a step.
    batch_size: int = 256
    # The share of a step's structures drawn from the structures without spectra, shown with the peaks switched off.
    structure_only_share: float = 0.0
    # The share of the structures drawn with a spectrum whose peaks are switched off all the same, so that one network
    # also gives the probability of a structure from its formula alone.
    hidden_share: float = 0.1
    # The chance that a peak is left out of a spectrum in a training step.
    peak_dropout: float = 0.1
    learning_rate: float = 4e-4
    warmup_steps: int = 1000
    weight_decay: float = 0.01

    tuning_share: float = 0.02
    evaluate_every: int = 2500
    seed: int = 0


class PriorTrainingConfig(FrozenModel):

    steps: int = 100_000
    batch_size: int = 512
    learning_rate: float = 4e-4
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    # The share of a step's structures drawn from each of the corpus' groups, in the corpus' order (measured, natural
    # products, PubChem's part): a natural product is drawn about 40 times a run, a structure of PubChem's part 4.
    group_shares: tuple[float, ...] = (0.20, 0.35, 0.45)
    evaluate_every: int = 2500
    seed: int = 0
    # Adam's second-moment decay. 0.999 is torch's default and every decoder before `g2`'s.
    adam_beta2: float = 0.999


class BitStreamTrainingConfig(FrozenModel):

    steps: int = 100_000
    batch_size: int = 512
    learning_rate: float = 2e-4
    warmup_steps: int = 1000

    # section 12).
    final_share: float = 0.1
    weight_decay: float = 0.01
    adam_beta2: float = 0.999
    group_shares: tuple[float, ...] = (0.20, 0.35, 0.45)
    # The share of each kind of corruption (`BitCorruption`'s order: random, formula, family).
    kind_shares: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    # The found share r of `random` and `formula` is drawn evenly in this range; `family`'s kept share q in [0, 1].
    found_range: tuple[float, float] = (0.3, 1.0)
    # The share of the examples cut to `cut_tokens` bits, the rest given every bit the stream holds.
    cut_share: float = 0.5
    cut_tokens: int = 64
    # The share of the examples with the stream hidden: the memory is then the prior's.
    hidden_share: float = 0.1
    # Same-formula structures drawn for each example: the source of `formula`'s wrong bits, the first `family`'s.
    partners: int = 2
    # Steps between two measurements on the far tuning structures, between two checkpoints, and the minutes after
    # which a checkpoint is written all the same.
    evaluate_every: int = 5000
    checkpoint_every: int = 2000
    checkpoint_minutes: float = 20.0
    # Steps between two lines of the training loss in the log.
    log_every: int = 1000
    seed: int = 0


class ConditioningConfig(FrozenModel):

    stream: str
    dropout: float = 0.0
    measured: Literal["read", "hidden", "calibrated"] = "read"


class ReaderTrainingConfig(FrozenModel):

    steps: int = 100_000
    batch_size: int = 256
    # The share of a step's structures drawn from the corpus, shown with the peaks off; the rest are measured pairs.
    structure_share: float = 0.25
    # The chances that a measured pair is read with 1, 2, 3 or 4 of its group's spectra: the visible test's counts of a
    # molecule's spectra of one adduct (73, 114, 113 and 100 of 400). A decoder that reads one spectrum reads one.
    group_size_chances: tuple[float, ...] = (0.18, 0.29, 0.28, 0.25)
    hidden_share: float = 0.1
    peak_dropout: float = 0.1
    learning_rate: float = 4e-4
    warmup_steps: int = 2000
    weight_decay: float = 0.01
    # The weight of the fingerprint head's loss beside the loss a token (a decoder with a head only).
    fingerprint_weight: float = 0.3
    # The shares of the corpus' groups in the structures alone, as in phase A.
    corpus_shares: tuple[float, ...] = (0.20, 0.35, 0.45)
    # Steps between two measurements of the isomer rank, and between two snapshots kept for the writer's reach.
    evaluate_every: int = 5000
    snapshot_every: int = 20_000
    seed: int = 0
    # Adam's second-moment decay, as in phase A.
    adam_beta2: float = 0.999
    # Each cross-attention block's output projection starts at zero (and trains), so the pretrained writer is not

    cross_attention_zero_start: bool = False
    # The largest learning rate of the parameters phase A trained (`pretrained_writer_parameter`); None: the same as
    # every other parameter's. The same warm-up and cosine for both.
    writer_learning_rate: float | None = None
    # Stop after this many steps, the schedule still that of `steps`: a probe of a run's first part. None: run them all.
    stop_after: int | None = None


    simulated_share: float = 0.0

    # step then the measured pairs and the structures alone of a step without the stream.
    measured_final_steps: int = 2000

    # stream's worth is read on the same weights.
    stream_hidden_share: float = 0.1
    # Steps between two checkpoints of a run in chunks, and the minutes after which one is written all the same

    checkpoint_every: int = 2000
    checkpoint_minutes: float = 20.0

    # is spelled piece-first, when the piece-first table holds its structure; its loss then counts the rest's
    # tokens and the end, not the piece's. None: no row, every decoder before `cw-1`, and a checkpoint written
    # before the field existed resumes as it was.
    piece_first_share: float | None = None

    # existed resumes as it was and the recipe trains as before. Their random draws come from a generator of their
    # own (`AUGMENT_SEED_OFFSET`), so that a step's pairs, structures and records are drawn as without them.
    # The loss a token is smoothed over the other tokens by this share.
    label_smoothing: float | None = None
    # The parameters phase A trained (`pretrained_writer_parameter`) keep their weights for this many first steps:
    # the reader and the cross-attention learn first.
    frozen_writer_steps: int | None = None
    # The natural products' share of the simulated records drawn, PubChem's part the rest (`corpus_shares` give
    # 0.4375 today).
    simulated_natural_share: float | None = None
    # The measured pairs' structures drawn by chemistry domain at these shares, evenly within a domain, in
    # `MEASURED_DOMAINS`' order (natural product, organizer, other public). None: every structure evenly.
    measured_domain_shares: tuple[float, float, float] | None = None
    # Each read peak's intensity multiplied by exp(s x a normal draw), the spectrum brought back to length 1.
    intensity_jitter: float | None = None
    # A simulated spectrum gets this many noise peaks (m/z evenly between a third of the precursor and the
    # precursor, a height between `NOISE_HEIGHTS` of its largest peak) and its ions' m/z moved by this many ppm
    # times a normal draw: generated spectra made to look measured. Measured spectra are never changed by them.
    simulated_noise_peaks: int | None = None
    simulated_mass_jitter_ppm: float | None = None
    # The conditioning streams (`ConditioningConfig`), each a stream of the decoder's memory filled with a frozen
    # network's reading of the spectrum read.
    conditioning: tuple[ConditioningConfig, ...] | None = None

    analog_dropout: float | None = Field(default=None, ge=0.0, le=1.0)
    analog_slot_dropout: float | None = Field(default=None, ge=0.0, le=1.0)
    analog_min_similarity: float | None = None
    analog_calibrate: bool = False

    # preserve exact identity dicts.
    cortex_aux_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    cortex_gate_weight: float | None = Field(default=None, ge=0.0)
    cortex_learning_rate: float | None = Field(default=None, gt=0.0)
    cortex_frozen_backbone_steps: int | None = Field(default=None, ge=0)
    cortex_step_dropout: float | None = Field(default=None, ge=0.0, le=1.0)


    simulated_adduct_chances: tuple[float, ...] | None = None
    measured_adduct_shares: tuple[float, ...] | None = None
    backbone_learning_rate: float | None = Field(default=None, ge=0.0)
    fp_stream_learning_rate: float | None = Field(default=None, ge=0.0)
    frozen_backbone_steps: int | None = Field(default=None, ge=0)
    unfreeze_warmup_steps: int | None = Field(default=None, ge=1)

    @field_validator("simulated_adduct_chances", "measured_adduct_shares")
    @classmethod
    def _validate_adduct_weights(cls, values: tuple[float, ...] | None) -> tuple[float, ...] | None:
        if values is None:
            return None
        if not values or any((not np.isfinite(value) or value < 0.0) for value in values) or sum(values) <= 0.0:
            raise ValueError("adduct sampling weights must be non-empty, finite, non-negative, and sum > 0")
        return values


class StructureArrays(FrozenModel):
    """Structures as the prior's trainer draws them: one row a structure."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The start, the token numbers, the end, then padding (0).
    tokens: np.ndarray
    # The heavy atoms by budget element, `other` last; and the hydrogens.
    heavy_atoms: np.ndarray
    hydrogens: np.ndarray
    # Each structure's group, as its place in the corpus' groups.
    groups: np.ndarray


class CorpusBits(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # The set bits in ascending order, -1 after the last, at most the stream's places (the highest dropped beyond).
    bits: np.ndarray
    # How many bits each structure has in all, those beyond the places included.
    counts: np.ndarray
    # Each structure's formula (RDKit's, the charge included) as its place in `formulas`; -1 for one RDKit can't read.
    formula_codes: np.ndarray
    formulas: tuple[str, ...]
    radius: int
    size: int


class DecoderMeasurement(FrozenModel):
    """The decoder on the tuning structures after some training steps."""

    step: int
    training_loss: float
    # Minus the log-probability of a tuning structure's true token, averaged over the tokens of the tuning spectra
    # measured: with the peaks, and with the peaks switched off. The difference is what the spectrum is worth. None
    # when no structure was set aside (`decoder train --everything`): there is nothing to measure.
    tuning_loss: float | None
    tuning_loss_formula_alone: float | None

    isomer_rank: float | None = None

    isomer_rank_stream_off: float | None = None
    # The standard error of the isomer rank over its questions (review B3); None in a record written before.
    isomer_rank_standard_error: float | None = None


class StructureLogProbabilities(FrozenModel):

    # Given a spectrum, averaged over the molecule's spectra.
    given_spectra: tuple[float | None, ...]
    # Given the structure's formula alone: the peaks switched off.
    given_formula: tuple[float | None, ...]


class FormulaHypothesis(FrozenModel):

    # The heavy atoms by element symbol, in alphabetical order and none with no atom, so that two hypotheses of one
    # formula are equal. A mapping is read too: `{"C": 2, "O": 1}`.
    elements: tuple[tuple[str, int], ...]
    hydrogens: int
    # The sum of the atoms' formal charges.
    charge: int = 0

    @field_validator("elements", mode="before")
    @classmethod
    def _in_alphabetical_order(cls, elements: Mapping[str, int] | Iterable[tuple[str, int]]) -> tuple:
        pairs = elements.items() if isinstance(elements, Mapping) else elements
        return tuple(sorted((symbol, count) for symbol, count in pairs if count))

    @classmethod
    def of_structure(cls, smiles: str) -> "FormulaHypothesis | None":
        """The formula of the structure `smiles`, or None when RDKit can't read it.

        Example: `CC(=O)[O-]` gives C2H3O2 with a charge of -1."""
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        elements: dict[str, int] = {}
        hydrogens = charge = 0
        for atom in molecule.GetAtoms():
            charge += atom.GetFormalCharge()
            symbol = atom.GetSymbol()
            if symbol == "H":
                hydrogens += 1
                continue
            elements[symbol] = elements.get(symbol, 0) + 1
            hydrogens += atom.GetTotalNumHs()
        return cls(elements=elements, hydrogens=hydrogens, charge=charge)

    @classmethod
    def of_text(cls, formula: str) -> "FormulaHypothesis | None":
        """The hypothesis of a formula written as RDKit writes one (`C15H10O7`; a charge at its end, `C4H12N+` or
        `C2H3O2-`), or None for a text that is no such formula.

        Example: `C10H10BrClN4O` gives 10 carbons, a bromine, a chlorine, 4 nitrogens, an oxygen and 10 hydrogens."""
        match = _FORMULA_TEXT.fullmatch(formula.strip())
        if match is None or not match.group(1):
            return None
        elements: dict[str, int] = {}
        for symbol, count in _FORMULA_ATOM.findall(match.group(1)):
            elements[symbol] = elements.get(symbol, 0) + int(count or 1)
        sign, size = match.group(2), match.group(3)
        charge = 0 if not sign else (1 if sign == "+" else -1) * int(size or 1)
        hydrogens = elements.pop("H", 0)
        return cls(elements=elements, hydrogens=hydrogens, charge=charge)

    @classmethod
    def of_formula_vector(cls, vector: np.ndarray) -> "FormulaHypothesis":
        """A neutral formula vector (`src.chem.formula`, one count a `FORMULA_ELEMENTS`) as a hypothesis: quercetin's
        `[15, 10, 0, 7, 0, ...]` is C15H10O7."""
        elements = {
            symbol: int(count)
            for index, (symbol, count) in enumerate(zip(FORMULA_ELEMENTS, vector, strict=True))
            if index != HYDROGEN and count
        }
        return cls(elements=elements, hydrogens=int(vector[HYDROGEN]))

    @property
    def element_counts(self) -> dict[str, int]:
        """The heavy atoms by element symbol: `{"C": 2, "O": 1}` for ethanol."""
        return dict(self.elements)

    @property
    def exact_mass(self) -> float:
        """The monoisotopic mass of the formula's atoms (RDKit's most common isotopes, as `exact_mass` weighs a
        structure), less an electron for each positive charge: C15H10O7 302.0427; C4H12N+ 74.0964."""
        table = Chem.GetPeriodicTable()
        counts = {**self.element_counts, "H": self.hydrogens}
        atoms = sum(table.GetMostCommonIsotopeMass(symbol) * count for symbol, count in counts.items())
        return float(atoms - self.charge * ELECTRON)

    @property
    def heavy_atoms(self) -> tuple[int, ...]:
        """The heavy atoms as the decoder's budget counts them: by element in the order of `BUDGET_ELEMENTS`, every
        other element in the last place, as `StructureDescription.heavy_atoms`. Example: selenomethionine's
        C5H11NO2Se gives 5 carbons, 1 nitrogen, 2 oxygens and 1 other."""
        heavy_atoms = [0] * (len(BUDGET_ELEMENTS) + 1)
        for symbol, count in self.elements:
            heavy_atoms[BUDGET_ELEMENTS.index(symbol) if symbol in BUDGET_ELEMENTS else OTHER_ELEMENT] += count
        return tuple(heavy_atoms)


class WrittenStructure(FrozenModel):

    # Its canonical SMILES without stereo, as `structure_description` gives it.
    smiles: str
    # The natural log of the probability of writing it under the action limiter: at each step the log-probability
    # of the token, averaged over the molecule's spectra and renormalised over the tokens the limiter allows; summed
    # over its tokens and its end.
    log_probability: float


class WrittenSequence(WrittenStructure):
    """The beam's best spelling of a finished drawing, without BOS or EOS."""

    tokens: tuple[str, ...]


class EnsemblePooling(StrEnum):
    """How an ensemble of writers pools finished beam structures across members.

    - `mixture`: raw probability mixture `log(mean_m(exp(lp_m)))` (default when unset).
    - `normalized`: per-member temperature-scaled log-softmax before mixture (cancels constant sharpness gaps).
    - `rank`: reciprocal rank fusion `log(mean_m(1 / (k + rank_m)))` (completely invariant to log-prob scale).
    - `union`: round-robin union-before-cut (`-min_rank - 1e-4 * mean_rank`) guaranteeing equal member representation.
    """

    MIXTURE = "mixture"
    NORMALIZED = "normalized"
    RANK = "rank"
    UNION = "union"


class StructureWriterConfig(FrozenModel):

    # The partial structures kept after each step.
    beam_width: int = 40
    # The search stops once this many sequences a place of the beam have ended: 160 for a beam of 40. Each one that
    # ends frees its place for a partial structure that scored lower.
    finished_per_beam_place: int = 4


    # otherwise and about 1 molecule in 25 ranks its true structure differently. None (off) is today's writer and
    # leaves a profile's settings fingerprint as it was before the field existed.
    state_cache: bool | None = None
    # Opt-in zero-retrain inference knobs (all default None so existing profiles' settings_fingerprint stay unchanged).
    # True: pool fp probabilities (mean) and rte/nat embeddings (L2-normalized mean) across all readings of a molecule.
    pool_conditioning: bool | None = None
    # Temperature T > 0 applied to fp stream logits (`sigmoid(logit(p) / T)`) to soften overconfident bit predictions.
    fp_temperature: float | None = Field(default=None, gt=0.0)
    # Sharpness-safe pooling mode for `EnsembleStructureWriter` (None = exact existing `mixture`).
    ensemble_pooling: EnsemblePooling | None = None
    # Temperature T > 0 for `EnsemblePooling.NORMALIZED` (None = 1.0).
    ensemble_temperature: float | None = Field(default=None, gt=0.0)
    # RRF constant k > 0 for `EnsemblePooling.RANK` (None = 10.0).
    ensemble_rrf_k: float | None = Field(default=None, gt=0.0)
