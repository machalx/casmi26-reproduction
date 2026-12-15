
import json
from pathlib import Path

import torch

from src.common.content_hash import WEIGHTS_HASH_KEY, describe_hash, described_hash, file_sha256
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.round_trip_encoder.datamodels import RoundTripEncoderConfig, RoundTripTrainingConfig, StructureTrainingConfig
from src.round_trip_encoder.network import RoundTripEncoderNetwork
from src.round_trip_encoder.paired_continuation import PairedContinuationConfig

MODELS_DIRECTORY = Path("models") / "round_trip_encoder"
WEIGHTS_FILE = "weights.pt"
DESCRIPTION_FILE = "model.json"
CHECKPOINTS_DIRECTORY = "checkpoints"
EVERYTHING_KEY = "trained_on_everything"
# The description's mark of a network of stage S.
STAGE_KEY = "stage"
STRUCTURE_STAGE = "structures"


class RoundTripEncoderRepository:
    """Saves and loads round-trip encoders by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / MODELS_DIRECTORY

    def checkpoints(self, name: str) -> TrainingCheckpointRepository:
        return TrainingCheckpointRepository(self.directory / name / CHECKPOINTS_DIRECTORY)

    def exists(self, name: str) -> bool:
        return (self.directory / name / WEIGHTS_FILE).exists()

    def save(
        self,
        name: str,
        network: RoundTripEncoderNetwork,
        training_config: RoundTripTrainingConfig | StructureTrainingConfig | PairedContinuationConfig,
        measurements: list[dict],
        about: dict,
        trained_on_everything: bool = False,
    ) -> Path:
        """Write the network `name`, replacing one of that name. `about`: the kept step, the inputs' hashes and the
        code's commit."""
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(network.state_dict(), directory / WEIGHTS_FILE)
        description = {
            "network": network.config.model_dump(mode="json"),
            "training": training_config.model_dump(mode="json"),
            "measurements": measurements,
            WEIGHTS_HASH_KEY: file_sha256(directory / WEIGHTS_FILE),
            EVERYTHING_KEY: trained_on_everything,
            **about,
        }
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        return directory

    def save_snapshot(self, name: str, new_name: str, step: int | None = None) -> int:
        if self.exists(new_name) or (self.directory / new_name / DESCRIPTION_FILE).exists():
            raise ValueError(f"round-trip encoder {new_name!r} exists: a snapshot is written once")
        checkpoints = self.checkpoints(name)
        checkpoint = checkpoints.latest() if step is None else checkpoints.at_step(step)
        if checkpoint is None:
            raise FileNotFoundError(f"no checkpoint{'' if step is None else f' of step {step}'} of {name!r} on disk")
        # A run still in training has no description yet: its checkpoint's identity holds its shape and settings.
        if (self.directory / name / DESCRIPTION_FILE).exists():
            described = self.description(name)
        else:
            identity = checkpoint["identity"]
            described = {
                "network": identity["network"],
                "training": identity["training"],
                "measurements": checkpoint.get("measurements", []),
                EVERYTHING_KEY: False,
                "identity": identity,
            }
        directory = self.directory / new_name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint["network_state"], directory / WEIGHTS_FILE)
        description = {
            **described,
            WEIGHTS_HASH_KEY: file_sha256(directory / WEIGHTS_FILE),
            "snapshot_of": name,
            "kept_step": int(checkpoint["step"]),

            "measurements": checkpoint.get("measurements", described.get("measurements", [])),
            **({"loss_curve": checkpoint["loss_curve"]} if checkpoint.get("loss_curve") else {}),
        }
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        return int(checkpoint["step"])

    def weights_path(self, name: str) -> Path:
        return self.directory / name / WEIGHTS_FILE

    def weights_hash(self, name: str) -> str | None:
        return described_hash(self.directory / name / DESCRIPTION_FILE)

    def store_weights_hash(self, name: str) -> str:
        """Compute the hash of the weights of the network `name` and store it in its description. Returns it."""
        return describe_hash(self.directory / name / DESCRIPTION_FILE, self.weights_path(name))

    def description(self, name: str) -> dict:
        path = self.directory / name / DESCRIPTION_FILE
        if not path.exists():
            raise FileNotFoundError(f"no round-trip encoder {name!r} in {self.directory}: train it first")
        return json.loads(path.read_text(encoding="utf-8"))

    def trained_on_everything(self, name: str) -> bool:
        return bool(self.description(name).get(EVERYTHING_KEY))

    def load(
        self, name: str, device: torch.device, local_scoring: bool = True, structure_part: bool = False
    ) -> RoundTripEncoderNetwork:
        """The network `name` on `device`, ready to read."""
        description = self.description(name)
        if local_scoring and description.get(EVERYTHING_KEY):
            raise ValueError(
                f"round-trip encoder {name!r} was trained on everything (--everything): it is for Kaggle only, never "
                "read or scored locally"
            )
        if description.get(STAGE_KEY) == STRUCTURE_STAGE and not structure_part:
            raise ValueError(
                f"round-trip encoder {name!r} is stage S's structure side, its E_s never trained: it is read only by "
                "train --structure-side-from"
            )
        network = RoundTripEncoderNetwork(RoundTripEncoderConfig.model_validate(description["network"]))
        network.load_state_dict(
            torch.load(self.directory / name / WEIGHTS_FILE, map_location=device, weights_only=True)
        )
        return network.to(device).eval()
