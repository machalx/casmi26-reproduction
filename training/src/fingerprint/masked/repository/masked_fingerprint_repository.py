
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from src.common.content_hash import WEIGHTS_HASH_KEY, described_hash, file_sha256
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.fingerprint.masked.datamodels import MaskedFingerprintConfig, MaskedMeasurement, MaskedTrainingConfig
from src.fingerprint.masked.network import MaskedFingerprintNetwork
from src.fingerprint.repository.fingerprint_model_repository import (
    CHECKPOINTS_DIRECTORY,
    DESCRIPTION_FILE,
    MASKED_KEY,
    MODELS_DIRECTORY,
    WEIGHTS_FILE,
)


class MaskedFingerprintRepository:
    """Saves and loads masked fingerprint networks by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / MODELS_DIRECTORY

    def checkpoints(self, name: str) -> TrainingCheckpointRepository:
        """The checkpoints of the run in chunks that trains `name`."""
        return TrainingCheckpointRepository(self.directory / name / CHECKPOINTS_DIRECTORY)

    def is_masked(self, name: str) -> bool:
        """Whether `name` is a trained masked network; False for another network or none."""
        description = self.directory / name / DESCRIPTION_FILE
        return description.is_file() and MASKED_KEY in json.loads(description.read_text(encoding="utf-8"))

    def save(
        self,
        name: str,
        network: MaskedFingerprintNetwork,
        training_config: MaskedTrainingConfig,
        measurements: Sequence[MaskedMeasurement],
        about: dict,
    ) -> Path:
        """Write the network `name`, replacing one of that name; `about` holds what else its description keeps (the
        network it started from, the structures without a spectrum). Returns its directory."""
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(network.state_dict(), directory / WEIGHTS_FILE)
        description = {
            MASKED_KEY: network.config.model_dump(mode="json"),
            "training": training_config.model_dump(mode="json"),
            "measurements": [measurement.model_dump(mode="json") for measurement in measurements],
            **about,
            WEIGHTS_HASH_KEY: file_sha256(directory / WEIGHTS_FILE),
        }
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        return directory

    def load(self, name: str, device: torch.device) -> MaskedFingerprintNetwork:
        """The masked network `name`, on `device`, ready to read. Raises FileNotFoundError when it wasn't trained."""
        if not self.is_masked(name):
            raise FileNotFoundError(f"no masked fingerprint network {name!r} in {self.directory}")
        directory = self.directory / name
        description = json.loads((directory / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        network = MaskedFingerprintNetwork(MaskedFingerprintConfig.model_validate(description[MASKED_KEY]))
        network.load_state_dict(torch.load(directory / WEIGHTS_FILE, map_location=device, weights_only=True))
        return network.to(device).eval()

    def measurements(self, name: str) -> list[MaskedMeasurement]:
        description = json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        return [MaskedMeasurement.model_validate(measurement) for measurement in description["measurements"]]

    def weights_hash(self, name: str) -> str | None:
        """The SHA-256 of the weights of `name`, as stored when they were written."""
        return described_hash(self.directory / name / DESCRIPTION_FILE)
