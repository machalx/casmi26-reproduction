
import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch
from pydantic import ConfigDict

from src.common.datamodels import FrozenModel
from src.forward.datamodels import ForwardTrainingConfig, FragmentGeneratorConfig
from src.forward.network import FragmentGeneratorNetwork
from src.forward.record_batch import STRUCTURE_KEY
from src.forward.sweep import (
    EVERYTHING,
    HELD_AS,
    NATURAL_WIDE,
    OVERALL,
    POSITION,
    SEED_17,
    SWEEP_STEPS,
    SWEEP_WARMUP,
    WIDE_NATURAL,
    Contender,
    SweepReading,
)
from src.forward.trainer import ForwardMeasurement, with_later_defaults
from src.graph.network import GraphEncoderNetwork


class SnapshotError(ValueError):
    """A checkpoint that cannot be stored as a generator: its parts do not belong together."""


class GeneratorSnapshot(FrozenModel):
    """A checkpoint's generator: its settings, the weights of one step, and what the run measured."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    network: FragmentGeneratorConfig
    training: ForwardTrainingConfig
    step: int
    state: dict[str, torch.Tensor]
    measurements: tuple[ForwardMeasurement, ...]
    # What the checkpoint says of its own making, written into the description as it is: the code's commit; for a
    # sweep contender its record, schedule, machine and readings by readout; for a run its inputs with their hashes.
    made: dict[str, Any]
    # A run's hash of its held-out structure keys, in their order among its structures; None for a sweep contender,
    # whose checkpoint keeps none.
    held_out_hash: str | None = None
    # A sweep's generators also leave the wide readout's natural products out of training.
    wide_held_out: bool = False
    # True for a contender trained across all 10 `CHARGE_CARRIER` adducts (`StreamChange.other_adducts`).
    other_adducts: bool = False

    @property
    def everything(self) -> bool:
        """Trained with nothing held out (`forward train --everything`): for Kaggle only, never scored locally."""
        return self.training.held_out_structures == 0


def keys_hash(keys: Iterable[Any]) -> str:
    """The SHA-256 of a list of structure keys, in its order."""
    return hashlib.sha256("\n".join(str(key) for key in keys).encode("utf-8")).hexdigest()


def sweep_snapshot(checkpoint: Mapping[str, Any]) -> GeneratorSnapshot:
    """A sweep contender's checkpoint as a generator at its step."""
    found = Contender.model_validate(checkpoint["contender"])
    schedule = dict(checkpoint.get("schedule") or {"steps": SWEEP_STEPS, "warmup_steps": SWEEP_WARMUP})
    readings = [SweepReading.model_validate(reading) for reading in checkpoint["readings"]]
    everything = bool(checkpoint.get(EVERYTHING))
    training = found.training_config(**schedule)
    return GeneratorSnapshot(
        network=found.generator_config(),
        training=training.model_copy(update={"held_out_structures": 0}) if everything else training,
        step=int(checkpoint["step"]),
        state=checkpoint["network_state"],
        measurements=tuple(
            ForwardMeasurement(
                step=reading.step,
                training_spec_loss=reading.training_loss,
                training_rank_loss=reading.training_rank_loss,
                held_out_match=reading.match[OVERALL],
                held_out_rank_loss=None,
                held_out_pairwise=None,
                held_out_loss=1.0 - reading.match[OVERALL],
                seconds=reading.seconds,
            )
            for reading in readings
            if OVERALL in reading.match
        ),
        made={
            "contender": found.model_dump(mode="json"),
            "schedule": schedule,
            "code": str(checkpoint.get("code", "")),
            "machine": str(checkpoint.get("machine", "")),
            "readings": [reading.model_dump(mode="json") for reading in readings],
        },
        wide_held_out=not everything,
        other_adducts=bool(found.stream.other_adducts),
    )


def training_snapshot(checkpoint: Mapping[str, Any], kept: Mapping[str, Any] | None = None) -> GeneratorSnapshot:
    """A `forward train` checkpoint as a generator at the checkpoint's step, or with `kept` (the run's kept-best
    weights) at the kept step. The kept weights carry no settings, so they are taken only when the checkpoint
    measured their step at their held-out loss: they are then weights of this run."""
    identity = with_later_defaults(dict(checkpoint["identity"]))
    measurements = tuple(ForwardMeasurement.model_validate(found) for found in checkpoint["measurements"])
    step, state = int(checkpoint["step"]), checkpoint["network_state"]
    if kept is not None:
        measured = {found.step: found.held_out_loss for found in measurements}
        step = int(kept["step"])
        if step not in measured or not math.isclose(measured[step], float(kept["held_out_loss"]), rel_tol=1e-6):
            raise SnapshotError(
                f"the kept weights of step {step} at a held-out loss of {float(kept['held_out_loss']):.6f} are not "
                f"this checkpoint's run's: it measured {measured.get(step, 'nothing')} there"
            )
        state = kept["state"]
    inputs = dict(identity.get("inputs") or {})
    return GeneratorSnapshot(
        network=FragmentGeneratorConfig.model_validate(identity["network"]),
        training=ForwardTrainingConfig.model_validate(identity["settings"]),
        step=step,
        state=state,
        measurements=measurements,
        made={"code": str(checkpoint.get("code", "")), "inputs": inputs},
        held_out_hash=inputs.get("held_out_structures"),
    )


def snapshot_network(snapshot: GeneratorSnapshot) -> FragmentGeneratorNetwork:
    """The network of the snapshot's settings holding its weights; refused when the weights are another network's."""
    network = FragmentGeneratorNetwork(GraphEncoderNetwork(snapshot.network.graph), snapshot.network)
    try:
        network.load_state_dict(snapshot.state)
    except RuntimeError as error:
        raise SnapshotError(f"the checkpoint's weights are not a network of its settings: {error}") from error
    return network.eval()


def held_out_lists(
    snapshot: GeneratorSnapshot, held: pd.DataFrame, read: Mapping[str, np.ndarray] | None = None
) -> tuple[list[str], list[str]]:
    if snapshot.everything:
        return [], []
    seed_17 = held[held[HELD_AS] == SEED_17]
    wide = held[held[HELD_AS] == NATURAL_WIDE]
    if len(seed_17) != snapshot.training.held_out_structures:
        raise SnapshotError(
            f"the table holds {len(seed_17)} structures of seed 17 where the checkpoint's run held out "
            f"{snapshot.training.held_out_structures}"
        )
    if not snapshot.wide_held_out:
        if keys_hash(seed_17[STRUCTURE_KEY]) != snapshot.held_out_hash:
            raise SnapshotError("the table's seed-17 structures are not the ones the checkpoint's run held out")
        return seed_17[STRUCTURE_KEY].astype(str).tolist(), []
    if len(wide) != WIDE_NATURAL:
        raise SnapshotError(f"the table holds {len(wide)} natural products of the wide readout, not {WIDE_NATURAL}")
    if POSITION not in held.columns:
        raise SnapshotError("the table has no `position`: write it again with `python -m cli.fg_ladder structures`")
    for kind, part in ((SEED_17, seed_17), (NATURAL_WIDE, wide)):
        positions = np.asarray((read or {}).get(kind, ()), dtype=np.int64)
        if not len(positions) or not np.isin(positions, part[POSITION].to_numpy()).all():
            raise SnapshotError(
                f"the contender was read on {len(positions)} structures of {kind}, and not all are the table's: "
                "the table is of another draw or another training file"
            )
    return seed_17[STRUCTURE_KEY].astype(str).tolist(), wide[STRUCTURE_KEY].astype(str).tolist()


def carried_provenance(snapshot: GeneratorSnapshot) -> dict[str, Any]:
    """What a run's checkpoint says it read, as `forward train` would have written it into the description: the
    generator it started from, its isomer table, its fold and its supplements. A sweep contender's checkpoint names
    none of them."""
    inputs = snapshot.made.get("inputs") or {}
    found: dict[str, Any] = {
        "initialized_from": str(inputs.get("initialized_from") or "").partition(":")[0] or None,
        "wrong_structures": inputs.get("wrong_structures") or None,
    }
    for key in ("folds", "supplements"):
        if inputs.get(key):
            found[key] = json.loads(inputs[key])
    return found
