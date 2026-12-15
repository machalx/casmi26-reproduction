
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from src.chem.structure_fragments import CHARGE_CARRIER
from src.common.content_hash import WEIGHTS_HASH_KEY, describe_hash, described_hash, file_sha256
from src.common.training_provenance import TRAINING_REVIEW_KEY
from src.forward.datamodels import GENERATOR_ADDUCTS, ForwardTrainingConfig, FragmentGeneratorConfig
from src.forward.network import FragmentGeneratorNetwork
from src.forward.trainer import ForwardMeasurement
from src.graph.network import GraphEncoderNetwork

MODELS_DIRECTORY = Path("models") / "forward"
WEIGHTS_FILE = "weights.pt"
DESCRIPTION_FILE = "model.json"
# A network trained on every structure, validation and tuning ones included: for Kaggle only, never scored locally.
EVERYTHING_KEY = "trained_on_everything"

FOLDS_KEY = "folds"

TRAINING_DIRECTORY = "training"
# The structures set aside from training by the draw of seed 17 (2,000), which the weights or the recipe were chosen

HELD_OUT_KEY = "held_out_structures"
WIDE_HELD_OUT_KEY = "held_out_wide_structures"
# A generator stored from a checkpoint (`forward snapshot`): the checkpoint it is of, its step, and what the
# checkpoint says of its own making. The first two names are the round-trip encoder's for its snapshots.
SNAPSHOT_OF_KEY = "snapshot_of"
KEPT_STEP_KEY = "kept_step"
CHECKPOINT_KEY = "checkpoint"
SUPPORTED_ADDUCTS_KEY = "supported_adducts"


def supported_adducts_of(description: Mapping) -> tuple[str, ...]:
    """The adducts a saved fragment generator was trained to predict.

    Honor explicit `supported_adducts` metadata when stored; otherwise detect models trained with
    top-level `other_adducts=True` (`cli/forward.py` snapshot/train metadata) or sweep checkpoints trained with
    `checkpoint.contender.stream.other_adducts=True` (all 10 `CHARGE_CARRIER` adducts); default to
    `GENERATOR_ADDUCTS` (`[M+H]+`, `[M-H]-`) so all legacy models (`fg-s1-a`, `fg-r1-np`, `fg-r1-general`) keep
    exact historical behavior.
    """
    explicit = description.get(SUPPORTED_ADDUCTS_KEY)
    if explicit:
        return tuple(str(adduct) for adduct in explicit)
    if description.get("other_adducts"):
        adducts = description.get("adducts")
        return tuple(str(adduct) for adduct in adducts) if adducts else tuple(CHARGE_CARRIER)
    checkpoint = description.get(CHECKPOINT_KEY)
    if isinstance(checkpoint, Mapping):
        contender = checkpoint.get("contender")
        if isinstance(contender, Mapping):
            stream = contender.get("stream")
            if isinstance(stream, Mapping) and stream.get("other_adducts"):
                return tuple(CHARGE_CARRIER)
    return GENERATOR_ADDUCTS


def selection_keys(description: Mapping) -> set[str]:
    """The structures a generator never trained on and was read on while its weights or its recipe were chosen: both
    held-out lists of its description. A record store marks them as chosen on, not as trained on.

    Example: `fg-s1-a` gives seed 17's 2,000; a snapshot of a sweep contender gives 3,000."""
    return {str(key) for name in (HELD_OUT_KEY, WIDE_HELD_OUT_KEY) for key in description.get(name) or ()}


class FragmentGeneratorRepository:
    """Saves and loads fragment generators by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / MODELS_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / WEIGHTS_FILE).exists()

    def checkpoint_directory(self, name: str) -> Path:
        """Where the training of `name` keeps its checkpoints."""
        return self.directory / name / TRAINING_DIRECTORY

    def save(
        self,
        name: str,
        network: FragmentGeneratorNetwork,
        training_config: ForwardTrainingConfig,
        measurements: Sequence[ForwardMeasurement],
        provenance: dict | None = None,
    ) -> Path:
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(network.state_dict(), directory / WEIGHTS_FILE)
        description = {
            "network": network.config.model_dump(mode="json"),
            "training": training_config.model_dump(mode="json"),
            "measurements": [measurement.model_dump(mode="json") for measurement in measurements],
            **(provenance or {}),
            WEIGHTS_HASH_KEY: file_sha256(directory / WEIGHTS_FILE),
        }
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        return directory

    def description(self, name: str) -> dict:
        if not self.exists(name):
            raise FileNotFoundError(f"no fragment generator {name!r} in {self.directory}: run forward train first")
        return json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))

    def kept_measurement(self, name: str) -> dict | None:
        """The measurement of the step whose weights `name` holds: a snapshot's step or a `--keep-step` training's,
        else the step of the lowest held-out loss. None when that step was not measured (a checkpoint written
        between two readings, a training on everything)."""
        description = self.description(name)
        measurements = description.get("measurements") or []
        step = description.get(KEPT_STEP_KEY) or (description.get(TRAINING_REVIEW_KEY) or {}).get("keep_step")
        if step is not None:
            return next((found for found in measurements if found["step"] == step), None)
        return min(measurements, key=lambda found: found["held_out_loss"], default=None)

    def left_wide_out(self, name: str) -> bool:
        """Whether `name` says it left the wide readout's natural products out of training (a sweep's generator):
        only then may they be read on it."""
        return bool(self.description(name).get(WIDE_HELD_OUT_KEY))

    def weights_path(self, name: str) -> Path:
        return self.directory / name / WEIGHTS_FILE

    def weights_hash(self, name: str) -> str | None:
        return described_hash(self.directory / name / DESCRIPTION_FILE)

    def store_weights_hash(self, name: str) -> str:
        """Compute the hash of the weights of the generator `name` and store it in its description. Returns it."""
        return describe_hash(self.directory / name / DESCRIPTION_FILE, self.weights_path(name))

    def trained_on_everything(self, name: str) -> bool:
        """Whether the generator `name` was trained on every structure, the validation and tuning ones included
        (`forward train --everything`): a local score of it means nothing."""
        description = self.directory / name / DESCRIPTION_FILE
        return description.is_file() and bool(json.loads(description.read_text(encoding="utf-8")).get(EVERYTHING_KEY))

    def supported_adducts(self, name: str) -> tuple[str, ...]:
        """The adducts generator `name` was trained to predict, from its `model.json` metadata."""
        return supported_adducts_of(self.description(name))

    def load(self, name: str, device: torch.device, local_scoring: bool = True) -> FragmentGeneratorNetwork:
        """The network `name` on `device`, ready to predict. With `local_scoring` a network trained on everything is
        refused: it has seen the validation and tuning structures."""
        description = self.description(name)
        if local_scoring and description.get(EVERYTHING_KEY):
            raise ValueError(f"{name!r} was trained on everything: it is for Kaggle only, never scored locally")
        config = FragmentGeneratorConfig.model_validate(description["network"])
        network = FragmentGeneratorNetwork(GraphEncoderNetwork(config.graph), config)
        network.load_state_dict(
            torch.load(self.directory / name / WEIGHTS_FILE, map_location=device, weights_only=True)
        )
        return network.to(device).eval()
