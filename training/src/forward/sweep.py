
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from src.common.datamodels import FrozenModel
from src.forward.datamodels import ForwardTrainingConfig, FragmentGeneratorConfig, WrongStructureQuota
from src.graph.datamodels import GraphEncoderConfig

# One schedule for every rung (the default warmup of 1,000 steps would make rung 1 all warmup).
SWEEP_STEPS = 25_000
SWEEP_WARMUP = 200
RUNGS = (1_000, 5_000, 25_000)
CONTROL_SEEDS = (17, 29, 43)
# The stream every network-only contender reads, and the control's batch.
SHARED_SEED = 17
CONTROL_BATCH = 128
# The readouts: the seed-17 held-out structures overall, their natural products, and the 250's scans. The wide
# natural-product readout adds `WIDE_NATURAL` natural products set aside from every contender's training, drawn by
# `WIDE_SEED`: the seed-17 draw holds only 171, too few to rank on. A promotion score averages `SCORED`.
OVERALL, NATURAL, EXAMPLES = "overall", "natural-product", "np250"
NATURAL_WIDE = "natural-product-wide"
WIDE_NATURAL, WIDE_SEED = 1_000, 20261207
SCORED = (OVERALL, NATURAL_WIDE, EXAMPLES)

# `natural_pick`): the chemistry groups on which the general one may not sit below the control band, and the two
# natural-product readouts whose differences from the control choose the other.
CHEMISTRY_GROUPS = ("organizer", "other-public", NATURAL_WIDE)
NATURAL_READOUTS = (NATURAL_WIDE, EXAMPLES)
# A refit on everything (`fg_sweep run --everything`): the mark in its checkpoint, and the end of its name.
EVERYTHING = "everything"
# Where a sweep keeps its contenders, under the data folder: `forward/sweeps/<sweep>/<contender>/`.
SWEEPS_DIR = Path("forward") / "sweeps"
# The table of the structures no contender trains on (`python -m cli.fg_ladder structures`), under the data folder:
# one row a structure key, with which draw holds it (`HELD_AS`: `SEED_17` or `NATURAL_WIDE`), its place among the
# generator's structures (`POSITION`: what a contender's kept scores name it by), its chemistry domain, and whether
# a trained structure has its scorer key under another key (`TRAINED_TWIN`: a tautomer, left out of a readout).
HELD_STRUCTURES = Path("validation") / "fg-retrain-v1" / "ladder" / "held-structures.parquet"
HELD_AS, SEED_17 = "held_as", "seed-17"
POSITION, TRAINED_TWIN = "position", "trained_twin"
# A contender this many times the control's cost at prediction is not promoted, and a deep or wide one is one with
# at least this many graph layers or this width.
COST_LIMIT = 8.0
DEEP_LAYERS, WIDE_WIDTH = 8, 384
DEEP_SEATS = 3
# The sweep's rank arms: the true structure and four rivals of the isomer table, COCONUT's the largest kind.
RANK_QUOTA = WrongStructureQuota(library=1, pubchem=1, coconut=2, edits=0, pubchem_drawn=2)
ALL_LOSSES = ("water", "ammonia", "carbon-monoxide", "carbon-dioxide", "methanol")


class StreamChange(FrozenModel):
    """How a contender's training stream differs from the uniform draw over structures."""

    # The share of a batch each chemistry domain gets, structures uniform inside a domain; None is the uniform draw.
    domain_shares: dict[str, float] | None = None
    # Structures drawn in proportion to their spectra: uniform over spectra.
    by_spectrum: bool = False
    # A structure's timsTOF and Q-TOF spectra are drawn this many times as often as its others.
    tof_weight: float = Field(default=1.0, gt=0.0)
    # A structure measured both by the organizer and in a public library is drawn this many times as often.
    dual_weight: float = Field(default=1.0, gt=0.0)
    # The spectra of every other adduct with a charge carrier are trained on too.
    other_adducts: bool = False
    # Add enveda-zenodo timsTOF spectra strictly for allowed training structures (adds no new structure).
    zenodo_known_only: bool = False

    @property
    def changed(self) -> bool:
        return self != StreamChange()


class Contender(FrozenModel):
    """One recipe of the sweep: the control with `network`, `graph`, `training` and `stream` changed as named."""

    name: str
    family: str
    change: str
    reason: str
    graph: dict[str, Any] = Field(default_factory=dict)
    network: dict[str, Any] = Field(default_factory=dict)
    training: dict[str, Any] = Field(default_factory=dict)
    stream: StreamChange = StreamChange()
    batch_size: int = CONTROL_BATCH
    # `L_rank` from the first step at this weight against `RANK_QUOTA`'s rivals; None trains on `L_spec` alone.
    rank_weight: float | None = None
    # The seed of the weights and of the dropout, and the seed of the stream.
    seed: int = SHARED_SEED
    stream_seed: int = SHARED_SEED

    def generator_config(self) -> FragmentGeneratorConfig:
        return FragmentGeneratorConfig(graph=GraphEncoderConfig(**self.graph), **self.network)

    def training_config(self, steps: int = SWEEP_STEPS, warmup_steps: int = SWEEP_WARMUP) -> ForwardTrainingConfig:
        """The contender's training under a schedule of `warmup_steps` and a cosine over `steps`: the sweep's by
        default, a long run's when it is trained on alone."""
        ranked = (
            {"wrong_structures": RANK_QUOTA, "rank_weight": self.rank_weight, "rank_from_step": 0}
            if self.rank_weight is not None
            else {}
        )
        return ForwardTrainingConfig(
            steps=steps,
            warmup_steps=warmup_steps,
            batch_size=self.batch_size,
            seed=self.seed,
            **{**ranked, **self.training},
        )

    @property
    def control(self) -> bool:
        return self.family == "Control"

    @property
    def deep(self) -> bool:
        config = self.generator_config().graph
        return config.layers >= DEEP_LAYERS or config.width >= WIDE_WIDTH

    @property
    def stream_key(self) -> str:
        """What names a contender's batches: two contenders of one key read the same batch at every step. `shared`
        is stream 17 under the control's draw, vocabulary and batch, which is replayed from disk in rung 1."""
        parts = []
        if self.stream_seed != SHARED_SEED:
            parts.append(f"seed{self.stream_seed}")
        if self.batch_size != CONTROL_BATCH:
            parts.append(f"batch{self.batch_size}")
        losses = self.generator_config().channel_losses
        if losses:
            parts.append("losses-" + "+".join(losses))
        if self.rank_weight is not None:
            parts.append("rank")
        if self.stream.changed:
            parts.append("stream-" + self.name)
        return "_".join(parts) or "shared"


def _sized(width: int, layers: int) -> dict[str, Any]:
    """A graph encoder of `layers` at `width`, heads at width over 32; the builder and the head scale with it as the
    control's do (twice the width, then the width)."""
    return {
        "graph": {"width": width, "layers": layers, "heads": width // 32},
        "network": {"builder_hidden": 2 * width, "head_hidden": (2 * width, width)},
    }


def _joined(*parts: dict[str, Any]) -> dict[str, Any]:
    """Several contenders' changes as one: the `graph`, `network` and `training` dictionaries merged."""
    found: dict[str, Any] = {}
    for part in parts:
        for key, value in part.items():
            found[key] = {**found.get(key, {}), **value} if isinstance(value, dict) else value
    return found


BALANCED = StreamChange(domain_shares={NATURAL: 0.5, "organizer": 0.25, "other-public": 0.25})
INTERACTION_2 = {"network": {"interaction_layers": 2}}
WATER = {"network": {"channel_losses": ("water",)}}
SIZE, GRAPH, FRAGMENT, CONDITIONS = "Size", "Graph attention", "Fragment", "Conditions"
VOCABULARY, OPTIMISATION, LOSS, DATA, JOINED = "Vocabulary", "Optimisation", "Loss", "Data", "Joined"
JOINED_LATER = "Joined after rung 1"
FIVE_SLOTS = {"network": {"channel_losses": ALL_LOSSES}}

CONTENDERS: tuple[Contender, ...] = (
    *(
        Contender(
            name=f"c-s{seed}",
            family="Control",
            change=f"none, seed {seed}",
            reason="the noise at each rung",
            seed=seed,
            stream_seed=seed,
        )
        for seed in CONTROL_SEEDS
    ),
    Contender(
        name="c-i29",
        family="Control",
        change="seed 29's weights on stream 17",
        reason="how much of the noise is the weights",
        seed=29,
    ),
    *(
        Contender(
            name=f"d{layers}",
            family=SIZE,
            change=f"{layers} graph layers",
            reason="whether atom states need more than six rounds; four is FraGNNet's depth",
            graph={"layers": layers},
        )
        for layers in (4, 8, 12)
    ),
    *(
        Contender(
            name=f"w{width}",
            family=SIZE,
            change=f"width {width}, {width // 32} heads, builder and head scaled",
            reason="the control's training loss sits above its held-out loss: it may lack capacity",
            **_sized(width, 6),
        )
        for width in (192, 384, 512)
    ),
    *(
        Contender(
            name=f"d{layers}w384",
            family=SIZE,
            change=f"{layers} layers at width 384",
            reason="spec 0044's size was never searched together",
            **_sized(384, layers),
        )
        for layers in (8, 12)
    ),
    *(
        Contender(
            name=f"wb{bonds}",
            family=GRAPH,
            change=f"attention limited to atoms within {bonds} bonds",
            reason="a local view may transfer to unseen chemistry (spec 0044's locality assumption, never read)",
            graph={"within_bonds": bonds},
        )
        for bonds in (2, 4, 6)
    ),
    Contender(
        name="gctx",
        family=FRAGMENT,
        change="the graph vector added to every fragment's state",
        reason="a fragment's share depends on what else the molecule can lose; the vector is thrown away today",
        network={"graph_context": True},
    ),
    Contender(
        name="apool",
        family=FRAGMENT,
        change="attention pooling of a fragment's atoms in place of their mean",
        reason="GLACIER's; a mean blurs the one atom that carries the charge",
        network={"pooling": "attention"},
    ),
    Contender(
        name="cutonly",
        family=FRAGMENT,
        change="the two means removed, the cut ends and the formula kept",
        reason="whether the pooled sides matter at all (an ablation)",
        network={"pooling": "cut-only"},
    ),
    *(
        Contender(
            name=f"fx{layers}",
            family=FRAGMENT,
            change=f"{layers} attention layer(s) among a candidate's fragments and its graph token",
            reason="fragments compete for intensity; spec 0044's section 9 designed it and step 1 left it out",
            network={"interaction_layers": layers},
        )
        for layers in (1, 2)
    ),
    Contender(
        name="head3",
        family=FRAGMENT,
        change="a head of three hidden layers, twice as wide",
        reason="hydrogen state, cut and energy interact in the head alone",
        network={"head_hidden": (1024, 512, 256)},
    ),
    Contender(
        name="cnone",
        family=CONDITIONS,
        change="only the adduct reaches the network",
        reason="spec 0044's step 1 found the energies barely used; the control for the family",
        network={"condition_mode": "none"},
    ),
    Contender(
        name="clate",
        family=CONDITIONS,
        change="instrument and energy enter as a rank-8 product added to the logits",
        reason="a low-rank effect composes across chemistry and instrument",
        network={"condition_mode": "late"},
    ),
    Contender(
        name="cdepth",
        family=CONDITIONS,
        change="instrument and energy only shift the logits by bonds broken and channel",
        reason="the simplest physical form: energy moves intensity from shallow to deep fragments",
        network={"condition_mode": "depth"},
    ),
    Contender(
        name="cfilm",
        family=CONDITIONS,
        change="the condition scales and shifts the fragment state",
        reason="a multiplicative interaction, between the free and the low-rank forms",
        network={"condition_mode": "film"},
    ),
    Contender(
        name="nl-h2o",
        family=VOCABULARY,
        change="the second channel slot carries the fragment less water",
        reason="a third cut without a third bond; natural products are rich in hydroxyls",
        **WATER,
    ),
    Contender(
        name="nl-5",
        family=VOCABULARY,
        change="water, ammonia, carbon monoxide, carbon dioxide and methanol as five more slots",
        reason="the common small losses; 30 channels a fragment",
        network={"channel_losses": ALL_LOSSES},
    ),
    *(
        Contender(
            name=f"lr{rate:g}",
            family=OPTIMISATION,
            change=f"learning rate {rate:g}",
            reason="never searched",
            training={"learning_rate": rate},
        )
        for rate in (1e-4, 6e-4, 1e-3)
    ),
    *(
        Contender(
            name=f"bs{size}",
            family=OPTIMISATION,
            change=f"{size} spectra a step",
            reason="noise against passes; a step of 256 reads twice the data",
            batch_size=size,
        )
        for size in (64, 256)
    ),
    Contender(
        name="wd0.1",
        family=OPTIMISATION,
        change="weight decay 0.1",
        reason="never searched",
        training={"weight_decay": 0.1},
    ),
    *(
        Contender(
            name=f"do{rate:g}",
            family=OPTIMISATION,
            change=f"dropout {rate:g}",
            reason="the control is underfit, so less regularisation may help; more is the other side",
            graph={"dropout": rate},
            network={"dropout": rate},
        )
        for rate in (0.0, 0.2)
    ),
    Contender(
        name="noclip",
        family=OPTIMISATION,
        change="gradient clip at 10",
        reason="a clip at 1 may bound every step",
        training={"clip_norm": 10.0},
    ),
    Contender(
        name="l-entropy",
        family=LOSS,
        change="one minus the spectral entropy similarity",
        reason="weighs small peaks more than the square-root cosine",
        training={"spectrum_loss": "entropy"},
    ),
    Contender(
        name="l-mass",
        family=LOSS,
        change="the square-root cosine with peaks weighted by m/z",
        reason="large fragments tell isomers apart; small ones are shared",
        training={"spectrum_loss": "mass-weighted"},
    ),
    Contender(
        name="l-xent",
        family=LOSS,
        change="cross-entropy of the measured shares under the landed shares",
        reason="punishes a missed peak harder than the cosine",
        training={"spectrum_loss": "cross-entropy"},
    ),
    *(
        Contender(
            name=f"rank{weight:g}",
            family=LOSS,
            change=f"L_rank from the first step at weight {weight:g}, four rivals of iso-v1",
            reason="the rank loss was read only late and at weight 1; database isomers are the test's rivals",
            rank_weight=weight,
        )
        for weight in (0.1, 0.3)
    ),
    Contender(
        name="balanced",
        family=DATA,
        change="half natural products, a quarter organizer, a quarter other public",
        reason="natural products are a tenth of the structures drawn today",
        stream=BALANCED,
    ),
    Contender(
        name="by-spectrum",
        family=DATA,
        change="uniform over spectra",
        reason="the opposite of today's draw; well-measured structures count more",
        stream=StreamChange(by_spectrum=True),
    ),
    Contender(
        name="tof-up",
        family=DATA,
        change="a structure's timsTOF and Q-TOF spectra drawn three times as often as its others",
        reason="the test's instrument is a Q-TOF by its collision cell",
        stream=StreamChange(tof_weight=3.0),
    ),
    Contender(
        name="dual-up",
        family=DATA,
        change="structures measured by the organizer and in a public library drawn five times as often",
        reason="they tie the instruments together inside one chemistry",
        stream=StreamChange(dual_weight=5.0),
    ),
    Contender(
        name="balanced-tof",
        family=DATA,
        change="balanced, with timsTOF and Q-TOF spectra drawn three times as often",
        reason="natural products on Q-TOF are the nearest public stand-in for the test",
        stream=BALANCED.model_copy(update={"tof_weight": 3.0}),
    ),
    Contender(
        name="adducts-all",
        family=DATA,
        change="the spectra of every other adduct with a charge carrier trained on too",
        reason="29% of the 250's scans are not direct ions and cannot vote today",
        stream=StreamChange(other_adducts=True),
    ),
    Contender(
        name="d8w384-fx2-gctx",
        family=JOINED,
        change="8 layers at width 384, two interaction layers, graph context",
        reason="spec 0044's whole section 9 shape",
        **_joined(_sized(384, 8), INTERACTION_2, {"network": {"graph_context": True}}),
    ),
    Contender(
        name="fx2-nl-h2o",
        family=JOINED,
        change="two interaction layers with the water slot",
        reason="more channels need more competition",
        **_joined(INTERACTION_2, WATER),
    ),
    Contender(
        name="balanced-fx2-nl-h2o",
        family=JOINED,
        change="balanced, two interaction layers, the water slot",
        reason="the leading guesses of data, network and vocabulary: whether they add",
        stream=BALANCED,
        **_joined(INTERACTION_2, WATER),
    ),
    Contender(
        name="d8-fx1-clate",
        family=JOINED,
        change="8 layers, one interaction layer, late conditions",
        reason="a transfer-minded shape",
        graph={"layers": 8},
        network={"interaction_layers": 1, "condition_mode": "late"},
    ),
    Contender(
        name="balanced-d8w384",
        family=JOINED,
        change="balanced, 8 layers at width 384",
        reason="natural products may need the capacity the organizer's do not",
        stream=BALANCED,
        **_sized(384, 8),
    ),
    # Joined after rung 1 from its winning families (vocabulary, width, the balanced draw, local attention), each
    # registered in the entry before it ran; they start at step 0 and meet the promoted dozen at step 5,000.
    Contender(
        name="w384-nl-5",
        family=JOINED_LATER,
        change="width 384 with the five loss slots",
        reason="rung 1's two network winners: whether vocabulary and width add",
        **_joined(_sized(384, 6), FIVE_SLOTS),
    ),
    Contender(
        name="wb2-nl-5",
        family=JOINED_LATER,
        change="attention within 2 bonds with the five loss slots",
        reason="the two cheapest winners of rung 1, at the control's cost",
        graph={"within_bonds": 2},
        **FIVE_SLOTS,
    ),
    Contender(
        name="balanced-w384-nl-5",
        family=JOINED_LATER,
        change="balanced, width 384, the five loss slots",
        reason="the three winning families at once",
        stream=BALANCED,
        **_joined(_sized(384, 6), FIVE_SLOTS),
    ),
    Contender(
        name="mild-w384-nl-5",
        family=JOINED_LATER,
        change="natural products 0.3, organizer 0.45, other public 0.25; width 384; the five loss slots",
        reason="`balanced` gained on natural products and lost on the organizer's: a milder draw may keep both",
        stream=StreamChange(domain_shares={NATURAL: 0.3, "organizer": 0.45, "other-public": 0.25}),
        **_joined(_sized(384, 6), FIVE_SLOTS),
    ),
    Contender(
        name="balanced-w384-nl-5-all-adducts",
        family=JOINED_LATER,
        change="balanced, width 384, five loss slots, all 10 adducts + known-structure enveda-zenodo timsTOF",
        reason="EXP-fg-all-adducts: unlock the 29% non-direct-ion scans without adding any unseen structure",
        stream=BALANCED.model_copy(update={"other_adducts": True, "zenodo_known_only": True}),
        **_joined(_sized(384, 6), FIVE_SLOTS),
    ),
)
# The contenders of the first rung, as registered before any curve was read.
FIRST_RUNG = tuple(found for found in CONTENDERS if found.family != JOINED_LATER)


def contender(name: str, contenders: Sequence[Contender] = CONTENDERS) -> Contender:
    for found in contenders:
        if found.name == name:
            return found
    raise KeyError(f"no contender {name!r}: one of {', '.join(c.name for c in contenders)}")


class SweepReading(FrozenModel):
    """One contender's held-out reading at one step: the mean match of the true structures by readout (`overall`,
    each chemistry domain, `np250`, `np250-other`), how many structures each is over, and the training loss of the
    steps since the last reading, in the loss's own unit."""

    step: int
    training_loss: float
    training_rank_loss: float | None = None
    match: dict[str, float]
    structures: dict[str, int]
    seconds: float


class ContenderResult(FrozenModel):
    """What the sweep keeps of a contender: its curve and what it costs."""

    name: str
    step: int
    parameters: int
    # Seconds a training step on the card (the forward and backward pass and the optimizer, the batch on the card).
    seconds_a_step: float
    peak_memory_gb: float
    # Milliseconds a candidate row in the held-out pass, as prediction runs it a batch of 32.
    prediction_ms: float
    readings: tuple[SweepReading, ...]

    def at(self, step: int) -> SweepReading | None:
        return next((reading for reading in self.readings if reading.step == step), None)


class ControlBand(FrozenModel):
    """The control seeds' mean and standard deviation (ddof 1) at one step, by readout."""

    step: int
    mean: dict[str, float]
    deviation: dict[str, float]
    seeds: int


def control_band(results: Sequence[ContenderResult], step: int, seeds: Sequence[int] = CONTROL_SEEDS) -> ControlBand:
    """The band of the control's seeds (`c-s17`, `c-s29`, `c-s43`) at `step`; a seed without a reading there is left
    out, and with one seed the deviation is 0."""
    names = {f"c-s{seed}" for seed in seeds}
    readings = [r.at(step) for r in results if r.name in names]
    readings = [reading for reading in readings if reading is not None]
    if not readings:
        raise ValueError(f"no control seed has a reading at step {step}")
    readouts = sorted(set.intersection(*(set(reading.match) for reading in readings)))
    values = {readout: np.array([reading.match[readout] for reading in readings]) for readout in readouts}
    return ControlBand(
        step=step,
        mean={readout: float(found.mean()) for readout, found in values.items()},
        deviation={readout: float(found.std(ddof=1)) if len(found) > 1 else 0.0 for readout, found in values.items()},
        seeds=len(readings),
    )


def promotion_score(reading: SweepReading, band: ControlBand) -> float:
    """The mean of the reading's differences from the control seeds' mean on `SCORED`: two thirds of it are
    natural-product readouts."""
    return float(np.mean([reading.match[readout] - band.mean[readout] for readout in SCORED]))


def level(reading: SweepReading, band: ControlBand, readout: str, deviations: float = 2.0) -> int:
    """-1, 0 or 1: the reading under, within or over `deviations` standard deviations of the control seeds."""
    difference = reading.match[readout] - band.mean[readout]
    bound = deviations * band.deviation[readout]
    return 0 if abs(difference) <= bound else int(np.sign(difference))


def _contending(
    results: Sequence[ContenderResult], step: int, contenders: Sequence[Contender]
) -> list[tuple[ContenderResult, SweepReading]]:
    """The contenders read at `step` that may go on: no control, and none over `COST_LIMIT` times the first
    control's cost at prediction."""
    by_name = {found.name: found for found in contenders}
    control_cost = next(r.prediction_ms for r in results if r.name == f"c-s{CONTROL_SEEDS[0]}")
    return [
        (result, reading)
        for result in results
        if (reading := result.at(step)) is not None
        and not by_name[result.name].control
        and result.prediction_ms <= COST_LIMIT * control_cost
    ]


def general_ranking(
    results: Sequence[ContenderResult], step: int, contenders: Sequence[Contender] = CONTENDERS
) -> list[tuple[str, float]]:
    """The candidates for the general network of the two trained in full, the best first, each with its overall
    held-out match at `step`: the contenders not below the control band (two standard deviations of the control
    seeds under their mean) on any of `CHEMISTRY_GROUPS`.

    Example: a balanced draw at 0.675 overall with the organizer's 0.02 under a band of 0.004 is passed over for a
    uniform draw at 0.672 that is level or above on the three groups."""
    band = control_band(results, step)
    kept = [
        (result.name, reading.match[OVERALL])
        for result, reading in _contending(results, step, contenders)
        if all(level(reading, band, group) >= 0 for group in CHEMISTRY_GROUPS)
    ]
    return sorted(kept, key=lambda found: (-found[1], found[0]))


def _natural_measure(reading: SweepReading, band: ControlBand) -> float:
    return float(np.mean([reading.match[readout] - band.mean[readout] for readout in NATURAL_READOUTS]))


def natural_ranking(
    results: Sequence[ContenderResult], step: int, contenders: Sequence[Contender] = CONTENDERS
) -> list[tuple[str, float]]:
    """The candidates for the natural-product network of the two trained in full, the best first, each with the
    mean of its two differences from the control seeds' mean on `NATURAL_READOUTS` at `step`, whatever it reads
    elsewhere."""
    band = control_band(results, step)
    scored = [
        (result.name, _natural_measure(reading, band)) for result, reading in _contending(results, step, contenders)
    ]
    return sorted(scored, key=lambda found: (-found[1], found[0]))


def natural_spread(results: Sequence[ContenderResult], step: int, seeds: Sequence[int] = CONTROL_SEEDS) -> float:
    """The control seeds' standard deviation (ddof 1) of `natural_ranking`'s measure at `step`: what a lead on it
    is held against. 0 with one seed."""
    band = control_band(results, step, seeds)
    names = {f"c-s{seed}" for seed in seeds}
    found = [_natural_measure(reading, band) for r in results if r.name in names and (reading := r.at(step))]
    return float(np.std(found, ddof=1)) if len(found) > 1 else 0.0


def general_pick(
    results: Sequence[ContenderResult], step: int, contenders: Sequence[Contender] = CONTENDERS
) -> str | None:
    """The general network: the first of `general_ranking`, None when every contender is below the band somewhere."""
    ranking = general_ranking(results, step, contenders)
    return ranking[0][0] if ranking else None


def natural_pick(
    results: Sequence[ContenderResult], step: int, contenders: Sequence[Contender] = CONTENDERS
) -> str | None:
    """The natural-product network: the first of `natural_ranking`."""
    ranking = natural_ranking(results, step, contenders)
    return ranking[0][0] if ranking else None


def promoted(
    results: Sequence[ContenderResult],
    step: int,
    seats: int,
    contenders: Sequence[Contender] = CONTENDERS,
    deep_seats: int = DEEP_SEATS,
) -> list[str]:
    """The contenders that go on from `step`: the best `seats` by promotion score among those read there, no control
    and none over `COST_LIMIT` times the first control's cost at prediction; at least `deep_seats` of the seats are
    the best deep or wide contenders, whatever their rank. Best first.

    Example: with 12 seats and 3 deep seats, when the best twelve hold one deep contender, the two next-best deep
    ones take seats 11 and 12."""
    band = control_band(results, step)
    by_name = {found.name: found for found in contenders}
    control_cost = next(r.prediction_ms for r in results if r.name == f"c-s{CONTROL_SEEDS[0]}")
    scored = sorted(
        (
            (promotion_score(reading, band), result.name)
            for result in results
            if (reading := result.at(step)) is not None
            and not by_name[result.name].control
            and result.prediction_ms <= COST_LIMIT * control_cost
        ),
        reverse=True,
    )
    order = [name for _, name in scored]
    chosen = order[:seats]
    deep = [name for name in order if by_name[name].deep]
    missing = [name for name in deep[:deep_seats] if name not in chosen]
    if missing:
        shallow = [name for name in chosen if name not in deep[:deep_seats]]
        chosen = [name for name in chosen if name not in shallow[len(shallow) - len(missing) :]] + missing
    return sorted(chosen, key=order.index)
