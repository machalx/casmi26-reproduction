
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from src.common.content_hash import WEIGHTS_HASH_KEY, describe_hash, described_hash, file_sha256
from src.common.repository.training_checkpoint_repository import TrainingCheckpointRepository
from src.fingerprint.datamodels import (
    EmbeddingFingerprintConfig,
    FingerprintNetworkConfig,
    FingerprintTrainingConfig,
    TrainingMeasurement,
)
from src.fingerprint.embedding_network import EmbeddingFingerprintNetwork
from src.fingerprint.factory import AnyFingerprintNetwork, fingerprint_network

MODELS_DIRECTORY = Path("models") / "fingerprint"
WEIGHTS_FILE = "weights.pt"
DESCRIPTION_FILE = "model.json"

CHECKPOINTS_DIRECTORY = "checkpoints"

HEAD_KEY = "embedding_head"

# place of "network".
MASKED_KEY = "masked_network"
# The description key of a network trained on every structure, the validation and tuning ones included (`fingerprint
# train --everything`): for a Kaggle submission only, never scored locally. The towers' and the decoder's key.
EVERYTHING_KEY = "trained_on_everything"


class FingerprintModelRepository:
    """Saves and loads fingerprint networks by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / MODELS_DIRECTORY

    def checkpoints(self, name: str) -> TrainingCheckpointRepository:
        """The checkpoints of the run in chunks that trains `name`."""
        return TrainingCheckpointRepository(self.directory / name / CHECKPOINTS_DIRECTORY)

    def exists(self, name: str) -> bool:
        return (self.directory / name / WEIGHTS_FILE).exists()

    def save(
        self,
        name: str,
        network: AnyFingerprintNetwork,
        training_config: FingerprintTrainingConfig,
        measurements: Sequence[TrainingMeasurement],
        fold: dict | None = None,
        initialized_from: dict | None = None,
        trained_on_everything: bool = False,
        about: dict | None = None,
    ) -> Path:
        """Write the network `name`, replacing one of that name."""
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(network.state_dict(), directory / WEIGHTS_FILE)
        description = {
            "network": network.config.model_dump(mode="json"),
            "training": training_config.model_dump(mode="json"),
            "measurements": [measurement.model_dump(mode="json") for measurement in measurements],

            WEIGHTS_HASH_KEY: file_sha256(directory / WEIGHTS_FILE),
        }
        if fold is not None:
            description["fold"] = fold
        if initialized_from is not None:
            description["initialized_from"] = initialized_from
        if trained_on_everything:
            description[EVERYTHING_KEY] = True
        description.update(about or {})
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        return directory

    def save_head(
        self,
        name: str,
        head: EmbeddingFingerprintNetwork,
        training_config: FingerprintTrainingConfig,
        measurements: Sequence[TrainingMeasurement],
        about: dict,
    ) -> Path:
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(head.state_dict(), directory / WEIGHTS_FILE)
        description = {
            HEAD_KEY: head.config.model_dump(mode="json"),
            "training": training_config.model_dump(mode="json"),
            "measurements": [measurement.model_dump(mode="json") for measurement in measurements],
            "embeddings": about,
            WEIGHTS_HASH_KEY: file_sha256(directory / WEIGHTS_FILE),
        }
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        return directory

    def reads_embeddings(self, name: str) -> bool:
        """Whether `name` is a head on frozen embeddings (`save_head`) rather than a `FingerprintNetwork`."""
        description = json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        return HEAD_KEY in description

    def load_head(self, name: str, device: torch.device) -> EmbeddingFingerprintNetwork:
        """The head on frozen embeddings `name`, on `device`, ready to predict."""
        description = json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        head = EmbeddingFingerprintNetwork(EmbeddingFingerprintConfig.model_validate(description[HEAD_KEY]))
        head.load_state_dict(torch.load(self.directory / name / WEIGHTS_FILE, map_location=device, weights_only=True))
        return head.to(device).eval()

    def load(self, name: str, device: torch.device, local_scoring: bool = True) -> AnyFingerprintNetwork:
        """The network `name`, on `device`, ready to predict. Raises FileNotFoundError when it wasn't trained. With
        `local_scoring` (every reading command) a network trained on everything is refused: it has seen the
        validation and tuning structures. A submission's pipeline and a training that starts from it load it with
        `local_scoring` False."""
        directory = self.directory / name
        if not self.exists(name):
            raise FileNotFoundError(f"no fingerprint network {name!r} in {self.directory}: run fingerprint train first")
        description = json.loads((directory / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        if HEAD_KEY in description:
            raise ValueError(f"{name!r} is a head on frozen embeddings: load it with load_head")
        if MASKED_KEY in description:
            raise ValueError(f"{name!r} is a masked fingerprint network: load it with MaskedFingerprintRepository")
        if local_scoring and description.get(EVERYTHING_KEY):
            raise ValueError(
                f"fingerprint network {name!r} was trained on everything (fingerprint train --everything): it is for "
                "Kaggle only, never read or scored locally"
            )
        network = fingerprint_network(FingerprintNetworkConfig.model_validate(description["network"]))
        network.load_state_dict(torch.load(directory / WEIGHTS_FILE, map_location=device, weights_only=True))
        return network.to(device).eval()

    def trained_on_everything(self, name: str) -> bool:
        """Whether the network `name` was trained on every structure, the validation and tuning ones included
        (`fingerprint train --everything`, or a training that started from such a network): a local reading of it
        means nothing. False for a network that does not exist."""
        description = self.directory / name / DESCRIPTION_FILE
        return description.is_file() and bool(json.loads(description.read_text(encoding="utf-8")).get(EVERYTHING_KEY))

    def weights_path(self, name: str) -> Path:
        return self.directory / name / WEIGHTS_FILE

    def weights_hash(self, name: str) -> str | None:
        return described_hash(self.directory / name / DESCRIPTION_FILE)

    def store_weights_hash(self, name: str) -> str:
        """Compute the hash of the weights of the network `name` and store it in its description. Returns it."""
        return describe_hash(self.directory / name / DESCRIPTION_FILE, self.weights_path(name))

    def fold(self, name: str) -> dict | None:
        """The fold a fold network was trained without (`save`'s `fold`); None for a network trained on every fold."""
        description = json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        return description.get("fold")

    def training(self, name: str) -> FingerprintTrainingConfig:
        """How the network `name` was trained: its steps, and the share and seed its tuning structures were drawn by."""
        description = json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        return FingerprintTrainingConfig.model_validate(description["training"])

    def measurements(self, name: str) -> list[TrainingMeasurement]:
        description = json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        return [TrainingMeasurement.model_validate(measurement) for measurement in description["measurements"]]
