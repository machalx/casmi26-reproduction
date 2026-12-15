
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import Field

from src.common.datamodels import FrozenModel
from src.decoder.datamodels import ConditioningConfig, MemoryStreamConfig, ReaderTrainingConfig, StructureDecoderConfig
from src.spectra.acquisition import CONDITION_FEATURES


# steps, against underfit; the rungs read the prefix of the same cosine).
SWEEP_STEPS, SWEEP_WARMUP = 120_000, 500
RECIPE_STEPS, RECIPE_WARMUP = 120_000, 2_000
RUNGS = (2_000, 8_000)
READ_EVERY = 500
# The control's seeds (weights and batches), the contenders that go on from rung 1, and the long runs.
CONTROL_SEEDS = (0, 1, 2)
CONTROL = "c-s0"

PROMOTED = 4
# A contender is level with the control on a cell within this many deviations of the control seeds.
BAND_DEVIATIONS = 2.0
# The stores: W1's (the control's simulated stream) and r4-50's.
STORE, OLD_STORE = "fg-r1-np__test-v1__wr1", "fg-s1-a__test-v1"
PRIOR = "g2-prior-2"
# The cells: the chemistry domains of the held tuning structures (`ChemistryDomain`), all of them, and the 250's
# development folds (reported, never ranking).
NATURAL, ORGANIZER, OTHER = "natural-product", "organizer", "other-public"
DOMAINS = (NATURAL, ORGANIZER, OTHER)
ALL, EXAMPLES = "all", "the-250"
# The frozen networks a conditioning stream reads, and their widths.
CONDITIONING_NETWORKS = {"rte": ("rte-1b-all", 256), "fp": ("pt-fp-sep", 4096), "nat": ("rtr-s1b-sim", 256)}
# What every contender's recipe is: `r4-50`'s command (batch 512: 192 measured pairs, 64 structures alone, 256
# simulated pairs; the zero start; 2e-4).
RECIPE = {
    "batch_size": 512,
    "structure_share": 0.125,
    "simulated_share": 0.5,
    "learning_rate": 2e-4,
    "cross_attention_zero_start": True,
}
# Training settings that change which pairs, structures or records a step draws: a contender with one has batches of
# its own.
DRAWING = ("simulated_share", "structure_share", "batch_size", "simulated_natural_share", "measured_domain_shares")


class Conditioning(FrozenModel):
    """A conditioning stream of a contender: the frozen network's vector (`CONDITIONING_NETWORKS`) in `tokens`
    places, hidden for `dropout` of the readings, shown on measured pairs as `measured` says (`ConditioningConfig`)."""

    stream: str
    tokens: int = 4
    dropout: float = 0.0
    measured: str = "read"


class Contender(FrozenModel):
    """One recipe of the sweep: the control with `network` and `training` changed as named."""

    name: str
    family: str
    change: str
    reason: str
    # What it costs on Kaggle at run time, and whether the network's shape changes.
    kaggle: str
    shape: bool = False
    network: dict[str, Any] = Field(default_factory=dict)
    training: dict[str, Any] = Field(default_factory=dict)
    conditioning: tuple[Conditioning, ...] = ()
    store: str = STORE
    seed: int = 0

    @property
    def control(self) -> bool:
        return self.family == CONTROLS

    def network_config(self, base: StructureDecoderConfig) -> StructureDecoderConfig:
        """The decoder's shape: `base` (the prior's, set to phase B's reading of one spectrum with its origin) with the
        contender's changes and a stream a conditioning."""
        changes = dict(self.network)
        if "max_peaks" in changes:
            changes["preprocessing"] = base.preprocessing.model_copy(update={"max_peaks": changes.pop("max_peaks")})
        streams = tuple(
            MemoryStreamConfig(name=found.stream, tokens=found.tokens, features=CONDITIONING_NETWORKS[found.stream][1])
            for found in self.conditioning
        )
        return base.model_copy(update={**changes, **({"streams": streams} if streams else {})})

    def training_config(
        self, steps: int = SWEEP_STEPS, warmup_steps: int = SWEEP_WARMUP, evaluate_every: int = READ_EVERY
    ) -> ReaderTrainingConfig:
        """The contender's training under a schedule: the sweep's by default, the recipe's for a long run."""
        conditioning = tuple(
            ConditioningConfig(stream=found.stream, dropout=found.dropout, measured=found.measured)
            for found in self.conditioning
        )
        return ReaderTrainingConfig(
            steps=steps,
            warmup_steps=warmup_steps,
            evaluate_every=evaluate_every,
            # Snapshots are the sweep's own checkpoints, never the trainer's.
            snapshot_every=10**9,
            seed=self.seed,
            **{**RECIPE, **self.training},
            **({"conditioning": conditioning} if conditioning else {}),
        )

    @property
    def max_peaks(self) -> int | None:
        return self.network.get("max_peaks")

    @property
    def stream_key(self) -> str:
        """What names a contender's batches: two contenders of one key read the same batch at every step. `shared`
        is the control's: seed 0, the `wr1` store, the reader's 128 peaks and the recipe's draw."""
        parts = []
        if self.seed != 0:
            parts.append(f"seed{self.seed}")
        if self.store != STORE:
            parts.append("store-" + self.store)
        if self.max_peaks is not None:
            parts.append(f"peaks{self.max_peaks}")
        parts += [f"{name}-{self.training[name]}" for name in DRAWING if name in self.training]
        return "_".join(parts) or "shared"

    @property
    def data_key(self) -> tuple[int | None, str]:
        """What a contender's data is read with: the reader's peaks and the store (one load each)."""
        return self.max_peaks, self.store


CONTROLS, CONDITIONING, READER_INPUTS, CAPACITY = "Control", "Conditioning", "Reader inputs", "Reader capacity"
TARGET = "Reader target"
OPTIMISER, DATA, JOINED = "Optimiser", "Data mix", "Combination"
SAME = "none at run time; the same shape"
RTE_COST = (
    "the encoder's spectrum vector is already computed at run time (rte-1b-all-everything reads every test "
    "spectrum); the writer is handed it; {tokens} more memory places"
)
FP_COST = (
    "the fingerprint is already computed at run time (B's judge pt-fp-sep-everything); the writer is handed it; "
    "{tokens} more memory places"
)


def _rte(tokens: int, dropout: float = 0.0, measured: str = "read") -> Conditioning:
    return Conditioning(stream="rte", tokens=tokens, dropout=dropout, measured=measured)


def _fp(tokens: int, dropout: float = 0.0) -> Conditioning:
    return Conditioning(stream="fp", tokens=tokens, dropout=dropout)


def _nat(tokens: int, dropout: float = 0.0) -> Conditioning:
    return Conditioning(stream="nat", tokens=tokens, dropout=dropout)


def _rte_contender(name: str, change: str, reason: str, *streams: Conditioning, **extra) -> "Contender":
    tokens = sum(found.tokens for found in streams)
    cost = extra.pop("kaggle", None) or (
        FP_COST if any(found.stream == "fp" for found in streams) else RTE_COST
    ).format(tokens=tokens)
    return Contender(
        name=name,
        family=extra.pop("family", CONDITIONING),
        change=change,
        reason=reason,
        kaggle=cost,
        shape=True,
        conditioning=streams,
        **extra,
    )




FINGERPRINT_BITS, FINGERPRINT_WEIGHT = 4096, 0.3
PCOND = {"peak_condition_features": CONDITION_FEATURES}
NLF = {"neutral_loss_flags": True}
NLF_COST = (
    "the flags are computed for each formula written for from its ion and the peaks' differences (no network); one "
    "zero-start layer"
)
NOT_LOOK_MEASURED = "generated spectra hold about 32 clean ions; measured ones hold noise and mass error"

CONTENDERS: tuple[Contender, ...] = (
    *(
        Contender(
            name=f"c-s{seed}",
            family=CONTROLS,
            change="none" if seed == 0 else f"none, seed {seed} (weights and batches)",
            reason="the control: W1's recipe on the wr1 store" if seed == 0 else "the noise at each rung",
            kaggle=SAME,
            seed=seed,
        )
        for seed in CONTROL_SEEDS
    ),
    Contender(
        name="c-old",
        family=CONTROLS,
        change="the old store fg-s1-a__test-v1 (r4-50's)",
        reason="what the store alone does at a short horizon",
        kaggle=SAME,
        store=OLD_STORE,
    ),

    _rte_contender("rte1", "the encoder's z of the spectrum read, 1 memory token", "the owner's question", _rte(1)),
    _rte_contender(
        "rte1-cd15", "rte1, the token hidden for 15% of readings", "the writer still reads the peaks", _rte(1, 0.15)
    ),
    _rte_contender("rte1-cd30", "rte1, the token hidden for 30% of readings", "more of the same", _rte(1, 0.3)),
    _rte_contender(
        "rte4", "the encoder's z, 4 memory tokens (4 layers of the 256 numbers)", "more places to attend to", _rte(4)
    ),
    _rte_contender("rte4-cd15", "rte4, hidden for 15% of readings", "the writer still reads the peaks", _rte(4, 0.15)),
    _rte_contender("rte4-cd30", "rte4, hidden for 30% of readings", "more of the same", _rte(4, 0.3)),
    _rte_contender(
        "rte4-cal",
        "rte4 with measured pairs' z moved by noise to the held-out cosine to the true structure's z'",
        "the in-sample vector is better than the test's; calibrated noise shows the test's quality",
        _rte(4, measured="calibrated"),
    ),
    _rte_contender(
        "fp4-cd30",
        "pt-fp-sep's 4,096 bit probabilities, 4 tokens, hidden for 30%",
        "the fingerprint as one vector, not as bit tokens (stream G failed three times)",
        _fp(4, 0.3),
    ),
    _rte_contender(
        "fp4-rte4-cd30",
        "fp4-cd30 and rte4, each hidden for 30% (a combination)",
        "the two summaries together",
        _fp(4, 0.3),
        _rte(4, 0.3),
    ),
    # The reader's inputs.
    Contender(
        name="peaks256",
        family=READER_INPUTS,
        change="256 peaks a spectrum read, not 128",
        reason="the organizer's spectra hold a median of 128 peaks: half are cut",
        kaggle="memory of up to 257 places, not 129: the writer's cross-attention costs up to twice on such spectra",
        network={"max_peaks": 256},
    ),
    Contender(
        name="pdrop20",
        family=READER_INPUTS,
        change="a fifth of the peaks dropped, not a tenth",
        reason="reading more from fewer peaks",
        kaggle=SAME,
        training={"peak_dropout": 0.2},
    ),
    Contender(
        name="jitter15",
        family=READER_INPUTS,
        change="each peak's height times exp(0.15 x a normal draw)",
        reason="instruments disagree on heights",
        kaggle=SAME,
        training={"intensity_jitter": 0.15},
    ),
    Contender(
        name="sim-noise",
        family=READER_INPUTS,
        change="16 noise peaks added to each simulated spectrum",
        reason=NOT_LOOK_MEASURED,
        kaggle=SAME,
        training={"simulated_noise_peaks": 16},
    ),
    Contender(
        name="sim-ppm",
        family=READER_INPUTS,
        change="simulated ions' m/z moved by 5 ppm times a normal draw",
        reason=NOT_LOOK_MEASURED,
        kaggle=SAME,
        training={"simulated_mass_jitter_ppm": 5.0},
    ),
    # The optimiser.
    *(
        Contender(
            name=f"lr{rate:g}",
            family=OPTIMISER,
            change=f"learning rate {rate:g}",
            reason="2e-4 was chosen by three probes on r0",
            kaggle=SAME,
            training={"learning_rate": rate},
        )
        for rate in (1e-4, 4e-4)
    ),
    Contender(
        name="rlr3",
        family=OPTIMISER,
        change="the reader and the cross-attention at 6e-4, the prior's writer at 2e-4",
        reason="spec 0049: the prior starves the reader",
        kaggle=SAME,
        training={"learning_rate": 6e-4, "writer_learning_rate": 2e-4},
    ),
    Contender(
        name="frz2k",
        family=OPTIMISER,
        change="the prior's writer kept as it is for the first 2,000 steps",
        reason="the reader learns first; at rung 1 the whole run is frozen",
        kaggle=SAME,
        training={"frozen_writer_steps": 2_000},
    ),
    Contender(
        name="ls05",
        family=OPTIMISER,
        change="label smoothing 0.05",
        reason="a softer target may keep rivals' probability",
        kaggle=SAME,
        training={"label_smoothing": 0.05},
    ),
    # The data mix (each draws batches of its own).
    *(
        Contender(
            name=f"sim{round(share * 100):03d}",
            family=DATA,
            change=f"simulated pairs {share:g} of the 512, measured pairs the rest after the 64 structures alone",
            reason="the dose of the stream at the same step's size",
            kaggle=SAME,
            training={"simulated_share": share},
        )
        for share in (0.35, 0.65)
    ),
    *(
        Contender(
            name=f"np{round(share * 10):02d}",
            family=DATA,
            change=f"natural products {share:g} of the simulated draws, not 0.44",
            reason="the hidden test is natural products",
            kaggle=SAME,
            training={"simulated_natural_share": share},
        )
        for share in (0.6, 0.8)
    ),
    Contender(
        name="mbal",
        family=DATA,
        change="measured structures drawn a third from each chemistry domain",
        reason="two thirds of the measured structures are the organizer's library",
        kaggle=SAME,
        training={"measured_domain_shares": (1 / 3, 1 / 3, 1 / 3)},
    ),

    # stream and schedule, right after rung 1. A contender not built, tested and through a dry run on real data by
    # 13:30 UTC is dropped by that registration (`BATCH_B`).
    Contender(
        name="fph",
        family=TARGET,
        change=f"the reader's fingerprint head on: {FINGERPRINT_BITS:,} Morgan bits of the true structure from the "
        f"group's token, 1 - cosine at weight {FINGERPRINT_WEIGHT:g}, on the measured pairs",
        reason="spec 0049: the prior starves the reader; a second target teaches it the structure",
        kaggle="none at run time: the head is read in training only (4.6 million weights loaded, never run)",
        shape=True,
        network={"fingerprint_bits": FINGERPRINT_BITS},
        training={"fingerprint_weight": FINGERPRINT_WEIGHT},
    ),
    Contender(
        name="pcond",
        family=READER_INPUTS,
        change="each peak tagged with its spectrum's collision energy and instrument (`peak_condition_features`)",
        reason="a fragment's presence depends on the energy; simulated spectra carry their settings, measured their "
        "metadata",
        kaggle="each test spectrum's energy and instrument, already in its metadata; one zero-start layer",
        shape=True,
        network=PCOND,
    ),
    Contender(
        name="nlf",
        family=READER_INPUTS,
        change="each peak's neutral-loss flags (the formula's ion less the peak, and the peaks one loss above and "
        "below, for 10 losses) and its mass defect",
        reason="the generator's sweep found its largest gain in neutral-loss channels (EXP-fg-retrain)",
        kaggle=NLF_COST,
        shape=True,
        network=NLF,
    ),
    _rte_contender(
        "gtok",
        "rte4-cal with the streams' mean token added to the writer's start token through a layer at zero",
        "the writer holds the summary from its first token, not only through the zero-start cross-attention",
        _rte(4, measured="calibrated"),
        network={"stream_start_token": True},
    ),
    # Combinations of batch B, named before any reading.
    _rte_contender(
        "np06-rte4-cal-fph",
        "np06, rte4-cal and fph",
        "the calibrated summary with a reader taught the structure, aimed at natural products",
        _rte(4, measured="calibrated"),
        family=JOINED,
        network={"fingerprint_bits": FINGERPRINT_BITS},
        training={"simulated_natural_share": 0.6, "fingerprint_weight": FINGERPRINT_WEIGHT},
    ),
    Contender(
        name="np06-pcond-nlf-fph",
        family=JOINED,
        change="np06, pcond, nlf and fph",
        reason="the reader's new inputs and target together, aimed at natural products",
        kaggle=NLF_COST + "; each test spectrum's energy and instrument",
        shape=True,
        network={**PCOND, **NLF, "fingerprint_bits": FINGERPRINT_BITS},
        training={"simulated_natural_share": 0.6, "fingerprint_weight": FINGERPRINT_WEIGHT},
    ),
    _rte_contender(
        "np06-rte4-cal-pcond-nlf-fph",
        "np06, rte4-cal, pcond, nlf and fph",
        "everything of batch B that one reader can hold, aimed at natural products",
        _rte(4, measured="calibrated"),
        family=JOINED,
        network={**PCOND, **NLF, "fingerprint_bits": FINGERPRINT_BITS},
        training={"simulated_natural_share": 0.6, "fingerprint_weight": FINGERPRINT_WEIGHT},
    ),

    # at 12:55: the leader with a second round-trip encoder, the natural-product one, so the writer ensembles the
    # two internally. Built on the leading contender, so the pick may favour it for that reason.
    _rte_contender(
        "fp4-rte4-nat4-cd30",
        "fp4-rte4-cd30 and the natural-product encoder rtr-s1b-sim's z as 4 more tokens, hidden for 30%",
        "two encoders, the present and the natural-product one, ensembled inside the writer (the owner's)",
        _fp(4, 0.3),
        _rte(4, 0.3),
        _nat(4, 0.3),
        family=JOINED,
        kaggle=FP_COST.format(tokens=12)
        + "; and rtr-s1b-sim's spectrum side reads every test spectrum (one more encoder, about 49 MB, held out: "
        "no refit on everything exists)",
    ),

    # combining nonlinear `stream_mlp` conditioning (`fp4` + calibrated `rte4`) with `gtok`, `nlf`, `fph` and `frz2k`.
    _rte_contender(
        "v2-gen",
        "fp4 (cd30) + rte4-cal (cd30) with stream_mlp, memory_norm, gtok, nlf, fph and frz2k (general champion)",
        "combines nonlinear conditioning MLP with the complementary batch-B/optimiser signals, fully refittable on "
        "everything",
        _fp(4, 0.3),
        _rte(4, 0.3, measured="calibrated"),
        family=JOINED,
        kaggle=FP_COST.format(tokens=8)
        + "; stream_mlp (< 0.1 ms/mol), neutral-loss flags, start-token summary; fph costs 0 at inference",
        network={
            "stream_mlp": True,
            "memory_norm": True,
            "stream_start_token": True,
            **NLF,
            "fingerprint_bits": FINGERPRINT_BITS,
        },
        training={
            "fingerprint_weight": FINGERPRINT_WEIGHT,
            "frozen_writer_steps": 2_000,
        },
    ),
    _rte_contender(
        "v2-np",
        "v2-gen with domain-balanced measured draws (mbal) and 60% simulated natural products (np06)",
        "dedicated natural-product ensemble specialist with the upgraded v2 architecture",
        _fp(4, 0.3),
        _rte(4, 0.3, measured="calibrated"),
        family=JOINED,
        kaggle=FP_COST.format(tokens=8)
        + "; stream_mlp (< 0.1 ms/mol), neutral-loss flags, start-token summary; fph costs 0 at inference",
        network={
            "stream_mlp": True,
            "memory_norm": True,
            "stream_start_token": True,
            **NLF,
            "fingerprint_bits": FINGERPRINT_BITS,
        },
        training={
            "fingerprint_weight": FINGERPRINT_WEIGHT,
            "frozen_writer_steps": 2_000,
            "measured_domain_shares": (1 / 3, 1 / 3, 1 / 3),
            "simulated_natural_share": 0.6,
        },
    ),
)
# Batch B's contenders, run as rung 1b after rung 1 (batch A, every other contender).
BATCH_B = (
    "fph",
    "pcond",
    "nlf",
    "gtok",
    "np06-rte4-cal-fph",
    "np06-pcond-nlf-fph",
    "np06-rte4-cal-pcond-nlf-fph",
    "fp4-rte4-nat4-cd30",
)

# against the code; and batch B's contenders not built by its deadline.
DROPPED = {
    "ion": "read() already feeds every peak fourier(precursor - mz); the formula's ion differs from the precursor only "
    "by the mass error (0.001 to 0.003 Da), under the shortest wavelength (0.02 Da), and equals it on simulated rows",
    "ion-rd6": "built on ion",
    "rte4-cd15-ion": "built on ion",
    "np06-ion-rte4-cd15": "built on ion",
    "rd6": "depth did not matter for the generator; 4 all-to-all layers over 128 peaks already mix them",
    "rd8": "as rd6",
    "rw512": "reader_out brings the reader back to 384, so the memory the writer reads does not grow",
    "ca12": "12 heads at the width of 384 halve the head size (64 to 32)",
    "rte4-oos": "it never shows the vector on a measured spectrum, yet at the test every measured spectrum comes with "
    "it; rte4-cal is the clean form",
    "rlr3-rd6": "without rd6 it is rlr3, already a contender",
}


def contender(name: str, contenders: Sequence[Contender] = CONTENDERS) -> Contender:
    for found in contenders:
        if found.name == name:
            return found
    raise KeyError(f"no contender {name!r}: one of {', '.join(c.name for c in contenders)}")


class CellReading(FrozenModel):
    """A cell's held-out curve at one step: the mean nats a structure with the peaks and from the formula alone, the
    worth (alone less with the peaks), the standard error of the first over structures, and how many structures."""

    with_peaks: float
    alone: float
    worth: float
    error: float
    structures: int


class SweepReading(FrozenModel):
    """One contender's reading at one step: its cells, the training loss of the steps since the last reading, and the
    digest of every step's draws so far (two contenders of one stream key share it)."""

    step: int
    training_loss: float
    cells: dict[str, CellReading]
    draws: str
    seconds: float


class ContenderResult(FrozenModel):
    """What the sweep keeps of a contender: its curve and what it costs."""

    name: str
    step: int
    parameters: int
    seconds_a_step: float
    peak_memory_gb: float
    readings: tuple[SweepReading, ...]

    def at(self, step: int) -> SweepReading | None:
        return next((reading for reading in self.readings if reading.step == step), None)


class ControlBand(FrozenModel):
    """The control seeds' mean and standard deviation (ddof 1) of the nats with the peaks at one step, by cell."""

    step: int
    mean: dict[str, float]
    deviation: dict[str, float]
    seeds: int


def control_band(results: Sequence[ContenderResult], step: int, seeds: Sequence[int] = CONTROL_SEEDS) -> ControlBand:
    """The band of the control seeds at `step`; a seed without a reading there is left out, one seed has no spread."""
    names = {f"c-s{seed}" for seed in seeds}
    readings = [reading for r in results if r.name in names and (reading := r.at(step)) is not None]
    if not readings:
        raise ValueError(f"no control seed has a reading at step {step}")
    cells = sorted(set.intersection(*(set(reading.cells) for reading in readings)))
    values = {cell: np.array([reading.cells[cell].with_peaks for reading in readings]) for cell in cells}
    return ControlBand(
        step=step,
        mean={cell: float(found.mean()) for cell, found in values.items()},
        deviation={cell: float(found.std(ddof=1)) if len(found) > 1 else 0.0 for cell, found in values.items()},
        seeds=len(readings),
    )


def difference(reading: SweepReading, reference: dict[str, float], cell: str) -> float:
    """The reading's nats with the peaks on `cell` less the reference's: negative is better (more probable)."""
    return reading.cells[cell].with_peaks - reference[cell]


def _contending(results: Sequence[ContenderResult], step: int, contenders: Sequence[Contender]):
    by_name = {found.name: found for found in contenders}
    return [
        (result, reading)
        for result in results
        if (reading := result.at(step)) is not None and result.name in by_name and not by_name[result.name].control
    ]


def rung_two(
    results: Sequence[ContenderResult],
    contenders: Sequence[Contender] = CONTENDERS,
    seats: int = PROMOTED,
    step: int = RUNGS[0],
) -> list[tuple[str, float]]:
    band = control_band(results, step)
    bound = BAND_DEVIATIONS * band.deviation[ORGANIZER]
    kept = [
        (result.name, difference(reading, band.mean, NATURAL))
        for result, reading in _contending(results, step, contenders)
        if difference(reading, band.mean, ORGANIZER) <= bound
    ]
    return sorted(kept, key=lambda found: (found[1], found[0]))[:seats]


def long_runs(
    results: Sequence[ContenderResult],
    contenders: Sequence[Contender] = CONTENDERS,
    step: int = RUNGS[1],
    floor_step: int = RUNGS[0],
) -> tuple[str | None, str | None]:
    control = next((r.at(step) for r in results if r.name == CONTROL), None)
    if control is None:
        raise ValueError(f"the control {CONTROL} has no reading at step {step}")
    reference = {cell: found.with_peaks for cell, found in control.cells.items()}
    floor = control_band(results, floor_step)
    read = _contending(results, step, contenders)
    general = [
        (difference(reading, reference, ALL), result.name)
        for result, reading in read
        if all(difference(reading, reference, cell) <= BAND_DEVIATIONS * floor.deviation[cell] for cell in DOMAINS)
    ]
    natural = [(difference(reading, reference, NATURAL), result.name) for result, reading in read]
    return (min(general)[1] if general else None, min(natural)[1] if natural else None)


def long_run(
    results: Sequence[ContenderResult],
    contenders: Sequence[Contender] = CONTENDERS,
    step: int = RUNGS[1],
    floor_step: int = RUNGS[0],
) -> str:
    general, _ = long_runs(results, contenders, step, floor_step)
    if general is None:
        return CONTROL
    found = {r.name: r.at(step) for r in results if r.name in (general, CONTROL)}
    return general if difference(found[general], {ALL: found[CONTROL].cells[ALL].with_peaks}, ALL) < 0 else CONTROL


def long_pair(
    results: Sequence[ContenderResult],
    contenders: Sequence[Contender] = CONTENDERS,
    step: int = RUNGS[1],
    floor_step: int = RUNGS[0],
) -> tuple[str, str | None]:
    first = long_run(results, contenders, step, floor_step)
    _, natural = long_runs(results, contenders, step, floor_step)
    if natural is None or natural != first:
        return first, natural
    control = next(r.at(step) for r in results if r.name == CONTROL)
    reference = {cell: found.with_peaks for cell, found in control.cells.items()}
    bound = BAND_DEVIATIONS * control_band(results, floor_step).deviation[ORGANIZER]
    others = sorted(
        (difference(reading, reference, NATURAL), result.name)
        for result, reading in _contending(results, step, contenders)
        if result.name != first and difference(reading, reference, ORGANIZER) <= bound
    )
    return first, others[0][1] if others else None


def needs_run_time_path(found: Contender) -> bool:
    return bool(found.conditioning) or bool(
        found.network.get("formula_ion_loss") or found.network.get("neutral_loss_flags")
    )


# Set when `decoder reach` and the judge hand a writer its conditioning streams and the formula's ion.
RUN_TIME_PATH_BUILT = True
