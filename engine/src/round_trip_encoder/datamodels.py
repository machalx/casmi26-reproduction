
from enum import StrEnum
from typing import Literal

import numpy as np
import pandas as pd
import torch
from pydantic import ConfigDict, Field, model_serializer, model_validator

from src.common.datamodels import FrozenModel
from src.fingerprint.datamodels import FingerprintNetworkConfig, SpectrumReader
from src.spectra.datamodels import PeakTransformerConfig


def _peak_transformer_reader() -> FingerprintNetworkConfig:
    return FingerprintNetworkConfig(reader=SpectrumReader.PEAK_TRANSFORMER, peak_transformer=PeakTransformerConfig())


class RoundTripEncoderConfig(FrozenModel):
    """The network's shape (section 1): E_s, E_c, D_fp, D_f and the critic."""

    # E_s: the reader of `pt-fp`, its weights loaded at the start of a training (section 1.1).
    reader: FingerprintNetworkConfig = _peak_transformer_reader()

    # two output projections at zero), so that at step 0 the reader is `pt-fp`'s and a deeper reader can be read from
    # `pt-fp`'s weights. They learn at the new weights' rate.
    reader_extra_layers: int = 0
    # Add a learned token residual from adjacent measured mass gaps and relative peak heights. Omit the disabled
    # setting from the saved architecture so older checkpoints keep their exact resume identity.
    reader_peak_context: bool = Field(default=False, exclude_if=lambda enabled: not enabled)
    # z and z': the length of the shared vector.
    embedding_size: int = 256
    # E_c's bits leg (a learned vector a bit) and formula leg, then the joined layer.
    bits_width: int = 512
    formula_width: int = 512
    joined_width: int = 1024
    # D_fp: z to this width, then a logit a bit.
    fingerprint_head_width: int = 1024
    # The critic's hidden widths (section 1.5).
    critic_widths: tuple[int, ...] = (512, 128)
    # D_f's temperature at the start (learned) and the identity loss's (fixed, the towers').
    formula_temperature: float = 0.1
    identity_temperature: float = 0.05
    # E_c's joined part (section 12.4): two layers with a ReLU (part 1), or one linear layer and a layer norm
    # (`rte-1b-lin`), so that z' is linear in the bits before its norm.
    structure_side: Literal["layers", "linear"] = "layers"
    # The fragment leg (section 12.5): a candidate's one-bond fragment ions matched to the spectrum's peaks, its two
    # shares added to the cosine's logit.
    fragment_leg: bool = False
    # A fragment ion gains or loses up to this many hydrogens; a peak matches an ion within the larger of the two.
    fragment_hydrogens: int = 2
    fragment_tolerance_ppm: float = 10.0
    fragment_tolerance_floor: float = 0.005
    # The ion weight's hidden width and the adduct's vector; its logits start at `fragment_ion_bias` (0.98 an ion).
    fragment_ion_width: int = 64
    fragment_adduct_width: int = 8
    fragment_ion_bias: float = 4.0
    # b1 and b2 at the start: the explained share weighs 4, the found share 0.
    fragment_explained_weight: float = 4.0
    fragment_found_weight: float = 0.0

    # two, each fragment carries its bond count and a two-bond fragment's ion weights come from a head of their own on
    # the ion weight's hidden layers, its logits starting at `fragment_two_bond_bias` (sigmoid(-2) = 0.12 an ion), so
    # that at its start the leg is the one-bond leg plus a small two-bond term.
    fragment_bonds: Literal[1, 2] = 1
    fragment_two_bond_bias: float = -2.0

    # structure's one-bond fragment set as a third leg beside its bits and its formula, into the one z'. Each fragment's
    # neutral mass m and the rest of the structure M - m are read as Fourier features of the reader's wavelengths, with
    # m / M, through two layers; the fragments' vectors are summed over the square root of their count, as the bits'.
    fragment_input: bool = False
    fragment_input_hidden: int = 128
    fragment_input_width: int = 512

    @model_validator(mode="after")
    def _a_peak_transformer(self) -> "RoundTripEncoderConfig":
        if self.reader.reader != SpectrumReader.PEAK_TRANSFORMER or self.reader.separation_head:
            raise ValueError("E_s is pt-fp's peak transformer, without a separation head")
        if self.reader.formula_input or self.reader.collision_energy or self.reader.synthetic_marker:
            raise ValueError("E_s reads no formula, no collision energy and no synthetic marker (section 1.1)")
        if self.fragment_bonds == 2 and (not self.fragment_leg or self.fragment_input):
            raise ValueError("two-bond fragments are read by the fragment leg alone: the leg, no joint embedding")
        if self.reader_extra_layers < 0:
            raise ValueError("the reader's added layers are 0 or more")
        return self

    @property
    def fingerprint_size(self) -> int:
        return self.reader.fingerprint_size


class RoundTripTrainingConfig(FrozenModel):
    """How the network is trained (section 9)."""

    steps: int = 30_000
    # True structures a step, each with one of its spectra.
    batch_size: int = 512
    # Each true structure's wrong structures (section 3): its nearest real near isomers, real structures of its
    # formula drawn at random, and database structures of its mass with another formula.
    near_wrong: int = 16
    formula_wrong: int = 8
    mass_wrong: int = 8
    # Structure-only examples a step, through the structure round trip alone (section 4.3).
    structure_only: int = 1024
    # The critic's group: a spectrum's true structure, its wrong structures and this many of the step's other true
    # structures (section 1.5; the identity loss reads all of the step's).
    critic_others: int = 31
    learning_rate_reader: float = 1e-4
    learning_rate_new: float = 3e-4
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    warmup_share: float = 0.05
    # The rate falls along a cosine to this share of its peak, and stays there past the planned end.
    learning_rate_floor: float = 0.1
    # The losses' weights (section 2).
    identity_weight: float = 1.0
    fingerprint_weight: float = 1.0
    formula_weight: float = 1.0
    round_trip_weight: float = 0.5
    cycle_weight: float = 0.5
    critic_weight: float = 1.0
    # ALPHA of D_fp's telling weight `1 + ALPHA * |y - f|` (section 1.3); 0 is the plain loss.
    telling_weight: float = 0.0
    formula_bit_shares: str | None = None
    # The readings and the kept weights (section 9).
    evaluate_every: int = 2_000
    tuning_rival_spectra: int = 5_000
    kept_margin: float = 0.002
    # The checkpoints: every this many steps or minutes, and when a chunk ends.
    checkpoint_every: int = 2_000
    checkpoint_minutes: float = 20.0
    seed: int = 0
    # The peaks' height jitter of `pt-fp-aug` (0: off, as `pt-fp` trained).
    height_jitter: float = 0.0
    # The run's network (section 12.3): the weights of its last step (part 1b on), or of its best tuning step (part
    # 1's rule). `kept.pt` holds the best either way, for the log.
    keep: Literal["last", "best"] = "last"
    # E_c, D_fp and D_f start from another network's and get no gradient (`rte-1b-fixed`, section 12.4); the
    # structure round trip's weight is then 0.
    fixed_structure_side: bool = False
    # Part 2 (section 6.9): the derivative rows as wrong structures, drawn level by band with the real ones (up to
    # `row_formula_wrong` of the formula and `row_mass_wrong` of the mass), and `structure_only_row_share` of the
    # structure-only examples rows; the real lists then shrink to 8 near isomers, 4 of the formula, 4 of the mass.
    with_rows: bool = False
    row_formula_wrong: int = 12
    row_mass_wrong: int = 4
    structure_only_row_share: float = 0.5
    # The mask of identical inputs (section 6.9): a wrong or another true structure whose formula, bits (and fragments,
    # for a network that reads them) equal the true structure's is left out of its group.
    mask_identical_inputs: bool = False
    # Training-only nominal fragment reconstruction from z.
    peak_reconstruction_weight: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    peak_reconstruction_loss: Literal["cosine", "cross-entropy"] = "cosine"

    # step's examples each chemistry domain holds (`natural-product`, `organizer`, `other-public`), its structures
    # drawn evenly within it; None is part 1's draw, every true structure evenly. `source_shares`: a share of the
    # examples drawn from the spectra of a named source alone, before the rest is drawn as above (the Kaggle refit's
    # weight on the 250 examples' timsTOF scans). Left out of the saved settings when None, so that every earlier
    # run keeps its identity.
    domain_shares: dict[str, float] | None = None
    source_shares: dict[str, float] | None = None

    # spectra a fragment generator simulated for catalogue structures nobody measured, the others measured as above.
    # `fixed_fragment_leg`: the leg's weights get no gradient (a fine-tune of the spectrum side alone). Both are left
    # out of the saved settings when off, so that every earlier run keeps its identity.
    simulated_share: float = Field(default=0.0, ge=0, lt=1, allow_inf_nan=False)
    fixed_fragment_leg: bool = False

    @model_serializer(mode="wrap")
    def _keep_disabled_settings_out_of_identity(self, handler):
        settings = handler(self)
        if self.peak_reconstruction_weight == 0:
            settings.pop("peak_reconstruction_weight", None)
            settings.pop("peak_reconstruction_loss", None)
        for name in ("domain_shares", "source_shares"):
            if getattr(self, name) is None:
                settings.pop(name, None)
        for name in ("simulated_share", "fixed_fragment_leg"):
            if not getattr(self, name):
                settings.pop(name, None)
        return settings

    @property
    def simulated_examples(self) -> int:
        """The simulated examples of a step: `simulated_share` of the batch, rounded."""
        return round(self.batch_size * self.simulated_share)

    @property
    def balanced_draw(self) -> bool:
        """Whether a step's spectra are drawn by shares and not evenly over the true structures."""
        return self.domain_shares is not None or self.source_shares is not None

    @property
    def wrong_structures(self) -> int:
        rows = self.row_formula_wrong + self.row_mass_wrong if self.with_rows else 0
        return self.near_wrong + self.formula_wrong + self.mass_wrong + rows

    @model_validator(mode="after")
    def _shares_with_a_weight(self) -> "RoundTripTrainingConfig":
        if self.telling_weight > 0 and not self.formula_bit_shares:
            raise ValueError("the telling weight reads formula bit shares: name them (vt0-train2)")
        if self.fixed_structure_side and self.round_trip_weight != 0:
            raise ValueError("a fixed structure side learns no structure round trip: its weight is 0")
        if self.learning_rate_reader < 0:
            raise ValueError("the reader's learning rate is 0 or more")
        if self.simulated_share > 0 and not 0 < self.simulated_examples < self.batch_size:
            raise ValueError("a simulated share leaves a step both simulated and measured examples")
        if self.simulated_share > 0 and (self.with_rows or self.peak_reconstruction_weight > 0):
            raise ValueError("simulated examples are drawn without part 2's rows and without peak reconstruction")
        if not 0.0 <= self.structure_only_row_share <= 1.0:
            raise ValueError("the rows' share of the structure-only examples is from 0 to 1")
        for name in ("domain_shares", "source_shares"):
            shares = getattr(self, name)
            if shares is not None and (not shares or min(shares.values()) < 0):
                raise ValueError(f"{name} names at least one share, each 0 or more")
        if self.domain_shares is not None and abs(sum(self.domain_shares.values()) - 1.0) > 1e-6:
            raise ValueError("the domains' shares of a step's examples sum to 1")
        if self.source_shares is not None and sum(self.source_shares.values()) >= 1.0:
            raise ValueError("the sources' shares of a step's examples sum to under 1")
        return self


class StructureTrainingConfig(FrozenModel):
    """Stage S of `rte-1b-fixed` (section 12.4): E_c, D_fp and D_f learn the structure round trip alone, no spectrum
    read. A step draws `batch_size` catalogue structures evenly from `roles`; each is read with each set bit left out
    with the chance `bit_dropout` and decoded to every bit and its formula."""

    steps: int = 20_000
    batch_size: int = 8_192
    bit_dropout: float = 0.1
    roles: tuple[str, ...] = ("training", "near", "database", "corpus")
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    warmup_share: float = 0.05
    learning_rate_floor: float = 0.1
    evaluate_every: int = 2_000
    checkpoint_every: int = 2_000
    checkpoint_minutes: float = 20.0
    seed: int = 0

    @model_validator(mode="after")
    def _never_a_held_role(self) -> "StructureTrainingConfig":
        if set(self.roles) - {"training", "near", "database", "corpus"}:
            raise ValueError(
                "stage S reads only the roles training, near, database and corpus: never a tuning or a panel structure"
            )
        if not 0.0 <= self.bit_dropout < 1.0:
            raise ValueError("the bit dropout is a chance under 1")
        return self


class HeldRowsManifest(FrozenModel):
    """What `round-trip-encoder held-rows` found (section 4.2): the held set, the table's rows read, the rows of held
    formulas keyed and their cost, and the held rows by kind."""

    name: str
    table: str
    rows_read: int
    table_rows: int
    held_structures: int
    held_structure_keys: int
    held_connectivity_keys: int
    held_formulas: int
    held_product_keys: int
    rows_of_held_formulas: int
    keyed_rows: int
    # The ms a key on the rows read, and over a sample of held-formula rows drawn over the whole table.
    milliseconds_a_key: float
    milliseconds_a_key_over_the_table: float | None = None
    held_by_structure_key: int
    held_by_connectivity_key: int
    held_as_products: int
    held_rows: int
    projected_key_core_hours: float
    held_set_by_kind: dict[str, int]
    seconds: float
    code: str


class TrainingRowsManifest(FrozenModel):
    """What `round-trip-encoder rows` built (section 10): the counts of every part, and the hashes of its inputs."""

    name: str
    held_rows: str
    catalogue_structures: int
    by_role: dict[str, int]
    true_structures: int
    true_structures_left_out_as_held: int
    tuning_structures: int
    formulas: int
    structures_with_real_near: int
    structures_with_formula_wrong: int
    structures_with_mass_wrong: int
    candidate_formulas_median: float
    true_formula_among_candidates: float
    panel_structures: int
    panel_products: int
    held_in_catalogue_as_wrong: int
    inputs: dict[str, str]
    seconds: float
    code: str

    # a true structure, the validation and tuning structures among them. Only `train --everything` reads such rows.
    everything: bool = False


class HeldSet(FrozenModel):
    """The held set of section 4.2: no structure of it, its tautomer twins or its one-move products may be a training
    positive, a wrong structure or a structure-only example. `structures` has a row a held structure (`inchikey14`,
    `smiles`, `connectivity_key`, `formula`, `kind`); `product_keys` the `inchikey14` of every one-move product of them
    by the 45 moves and the 15."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")

    structures: pd.DataFrame
    product_keys: np.ndarray

    def structure_keys(self) -> set[str]:
        return set(self.structures["inchikey14"].astype(str))

    def connectivity_keys(self) -> set[str]:
        return {str(key) for key in self.structures["connectivity_key"] if key}

    def formulas(self) -> set[str]:
        return {str(formula) for formula in self.structures["formula"] if formula}


class TrainingRows(FrozenModel):
    """What `round-trip-encoder rows` built for part 1 (section 10), one catalogue of structures and the lists that     point into it."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")

    catalogue: pd.DataFrame
    bit_starts: np.ndarray
    bit_indices: np.ndarray
    formula_texts: np.ndarray
    formula_counts: np.ndarray
    formula_masses: np.ndarray
    formula_candidates: np.ndarray
    true_ids: np.ndarray
    near_wrong: np.ndarray
    formula_wrong: np.ndarray
    mass_wrong: np.ndarray
    tuning_ids: np.ndarray
    tuning_rivals: np.ndarray
    structure_only_ids: np.ndarray
    panel_ids: np.ndarray
    panel_starts: np.ndarray
    panel_products: np.ndarray
    manifest: dict
    fragment_starts: np.ndarray | None = None
    fragment_masses: np.ndarray | None = None
    tuning_rivals_without_spectra: np.ndarray | None = None

    # `two_bond_starts` (structures + 1) into `two_bond_masses` (uint32, 0.00001 Da, increasing within a structure),
    # each catalogue structure's fragment masses that two broken bonds cut out and one does not (`structure_fragments(
    # smiles, 2)` at cost 2); its one-bond masses stay in `fragment_masses`.
    two_bond_starts: np.ndarray | None = None
    two_bond_masses: np.ndarray | None = None
    # Part 2's rows joined (`derivative_rows.joined_rows`), each list a true structure's: the rows of its formula (its
    # sibling rows for a product positive) and of its mass with another formula, as catalogue places with each one's
    # band against it; the bands of its real lists (`near_wrong`, `formula_wrong`, `mass_wrong`); the rows drawn as
    # structure-only examples.
    formula_rows: np.ndarray | None = None
    formula_row_bands: np.ndarray | None = None
    mass_rows: np.ndarray | None = None
    mass_row_bands: np.ndarray | None = None
    near_bands: np.ndarray | None = None
    formula_bands: np.ndarray | None = None
    mass_bands: np.ndarray | None = None
    structure_only_rows: np.ndarray | None = None

    @property
    def with_rows(self) -> bool:
        return self.formula_rows is not None


class TrainingRowsExtension(FrozenModel):
    """What `round-trip-encoder rows-extend` added to a copy of training rows (section 12.10): the rows it extends,
    the counts of the arrays it added, and how they were made."""

    extends: str
    structures: int
    structures_without_fragments: int
    fragments: int
    fragments_median: float
    fragments_99th_percentile: float
    fragments_largest: int
    tuning_structures: int
    tuning_structures_with_rival_without_spectra: int
    rivals_without_spectra_median: float
    rival_width: int
    seed: int
    seconds: float
    code: str


class TrainingRowsTwoBonds(FrozenModel):

    extends: str
    fragments: str | None
    structures: int
    structures_from_store: int
    structures_cut: int
    structures_store_disagrees: int
    # Structures taken from the store and cut again from the catalogue's SMILES, and those whose two-bond masses differ.
    structures_checked: int
    structures_checked_differ: int
    structures_without_two_bond_fragments: int
    two_bond_fragments: int
    two_bond_median: float
    two_bond_99th_percentile: float
    two_bond_largest: int
    seconds: float
    code: str


class DerivativeRows(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True, extra="forbid")

    table: pd.DataFrame
    bit_starts: np.ndarray
    bit_indices: np.ndarray
    fragment_starts: np.ndarray
    fragment_masses: np.ndarray
    formula_ids: np.ndarray
    added_formula_texts: np.ndarray
    added_formula_counts: np.ndarray
    added_formula_masses: np.ndarray
    added_formula_candidates: np.ndarray
    formula_rows: np.ndarray
    formula_row_bands: np.ndarray
    mass_rows: np.ndarray
    mass_row_bands: np.ndarray
    near_bands: np.ndarray
    formula_bands: np.ndarray
    mass_bands: np.ndarray
    structure_only_rows: np.ndarray
    product_positive: np.ndarray


class SpectrumAggregation(StrEnum):

    MEAN = "mean"
    MEAN_VECTOR = "mean-vector"
    PEAK_WEIGHTED = "peak-weighted"
    PEAK_COUNT = "peak-count"
    MAX = "max"
    UNION_LEG = "union-leg"
    UNION_FOUND = "union-found"
    UNION_FOUND_ALL = "union-found-all"
    MEAN_VECTOR_UNION_LEG = "mean-vector-union-leg"


class SpectrumParts(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    cosines: torch.Tensor
    temperature: float
    mean_vector_length: float
    fragment_peaks: tuple[int, ...]
    explained: torch.Tensor | None = None
    found: torch.Tensor | None = None
    merged_explained: torch.Tensor | None = None
    merged_found: torch.Tensor | None = None
    union_found_all: torch.Tensor | None = None
    adduct_groups: tuple[int, ...] = ()
    explained_weight: torch.Tensor | None = None
    found_weight: torch.Tensor | None = None

    @property
    def has_leg(self) -> bool:
        return self.explained is not None
