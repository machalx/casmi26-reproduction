from pydantic import Field

from src.common.datamodels import FrozenModel
from src.spectra.datamodels import BagOfPeaksConfig
from src.towers.scan_sampling import ScanSampling


class TwoTowerConfig(BagOfPeaksConfig):

    embedding_size: int = 256
    # The fingerprint the structure tower reads: Morgan, as `StructureFingerprinter`.
    fingerprint_radius: int = 2
    fingerprint_size: int = 4096
    # The structure tower's hidden layers, after the layer that sums the fingerprint's bits.
    structure_hidden_size: int = 1024
    structure_hidden_layers: int = 1
    # Add peak-pair attention over this many intense peaks. Zero keeps the original spectrum tower.
    pair_peaks: int = Field(default=0, ge=0)
    # The spectrum tower of three legs (section 9): fragments, neutral losses and conditions read apart, fused.
    spectrum_legs: bool = False


class TowerTrainingConfig(FrozenModel):

    steps: int = 20_000
    # Spectra a step, each of another structure drawn evenly.
    batch_size: int = 512
    # Wrong structures of the spectrum's own mass shown beside its true one, drawn from the structure database.
    isomers: int = 15

    mass_tolerance_ppm: float = 10.0
    # With a number above `isomers`: that many wrong structures of the mass are drawn, and the `isomers` the towers
    # currently score highest for the spectrum are the ones shown. 0: the wrong structures are shown as drawn.
    mined_from: int = 0
    # How many times as often a structure with public spectra is drawn as one only the organizer measured. The
    # organizer's structures are two thirds of all and drug-like; the test is natural products.
    public_weight: float = 1.0
    # The smaller, the more only the wrong structures closest to the spectrum count.
    temperature: float = 0.05
    learning_rate: float = 1e-3
    warmup_share: float = 0.05
    weight_decay: float = 0.0
    # The chance that a peak is left out of a spectrum in a training step.
    peak_dropout: float = 0.0

    tuning_share: float = 0.02
    evaluate_every: int = 1_000
    seed: int = 0
    # Use the same early-stopping spectra across optimization seeds. None preserves the legacy split and draw.
    tuning_seed: int | None = None
    # Reserve this many of the existing mass-negative slots for distinct wrong structures of the same formula.
    formula_negatives: int = Field(default=0, ge=0)
    # Draw this many of the mass slots, the last ones, from the added catalog's structures of the mass (section 8).
    added_negatives: int = Field(default=0, ge=0)
    scan_sampling: ScanSampling = ScanSampling.UNIFORM


class TowerMeasurement(FrozenModel):
    """The towers on the tuning structures after some training steps."""

    step: int
    training_loss: float
    # For a tuning spectrum, 1 / the rank of its own structure among the database's structures of its mass (0 beyond
    # 25), averaged over the tuning spectra measured: the towers do the pool's job on structures they never saw.

    # holds 0.0 there, which was never a measurement (review C3).
    tuning_reciprocal_rank: float | None = None
    # The share of those spectra whose own structure is first; None when not measured.
    tuning_first: float | None = None
    # The reciprocal rank over the tuning spectra of structures with public spectra, and over those of structures only
    # the organizer measured. None when the trainer wasn't told which structures are which.
    tuning_reciprocal_rank_public: float | None = None
    tuning_reciprocal_rank_organizer: float | None = None
    # Review B3: how many tuning spectra were measured, each reading's standard error over structures, and the
    # seconds the measurement took. None in a record written before.
    tuning_spectra: int | None = None
    tuning_standard_error: float | None = None
    tuning_standard_error_public: float | None = None
    tuning_standard_error_organizer: float | None = None
    measured_in_seconds: float | None = None
