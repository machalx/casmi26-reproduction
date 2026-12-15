
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from src.common.content_hash import WEIGHTS_HASH_KEY, describe_hash, described_hash, file_sha256
from src.encoder.datamodels import EncoderMeasurement, EncoderTrainingConfig, SpectrumEncoderConfig
from src.encoder.network import SpectrumEncoderNetwork

MODELS_DIRECTORY = Path("models") / "encoder"
WEIGHTS_FILE = "weights.pt"
DESCRIPTION_FILE = "model.json"


class SpectrumEncoderRepository:
    """Saves and loads spectrum encoders by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / MODELS_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / WEIGHTS_FILE).exists()

    def save(
        self,
        name: str,
        network: SpectrumEncoderNetwork,
        training_config: EncoderTrainingConfig,
        measurements: Sequence[EncoderMeasurement],
        initialized_from: str | None = None,
    ) -> Path:
        """Write the encoder `name`, replacing one of that name. Returns its directory."""
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(network.state_dict(), directory / WEIGHTS_FILE)
        description = {
            "network": network.config.model_dump(mode="json"),
            "training": training_config.model_dump(mode="json"),
            "initialized_from": initialized_from,
            "measurements": [measurement.model_dump(mode="json") for measurement in measurements],

            WEIGHTS_HASH_KEY: file_sha256(directory / WEIGHTS_FILE),
        }
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        return directory

    def load(self, name: str, device: torch.device) -> SpectrumEncoderNetwork:
        """The encoder `name`, on `device`, ready to embed. Raises FileNotFoundError when it wasn't trained."""
        directory = self.directory / name
        if not self.exists(name):
            raise FileNotFoundError(f"no spectrum encoder {name!r} in {self.directory}: run encoder train first")
        description = json.loads((directory / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        network = SpectrumEncoderNetwork(SpectrumEncoderConfig.model_validate(description["network"]))
        network.load_state_dict(torch.load(directory / WEIGHTS_FILE, map_location=device, weights_only=True))
        return network.to(device).eval()

    def weights_path(self, name: str) -> Path:
        return self.directory / name / WEIGHTS_FILE

    def weights_hash(self, name: str) -> str | None:
        return described_hash(self.directory / name / DESCRIPTION_FILE)

    def store_weights_hash(self, name: str) -> str:
        """Compute the hash of the weights of the encoder `name` and store it in its description. Returns it."""
        return describe_hash(self.directory / name / DESCRIPTION_FILE, self.weights_path(name))

    def measurements(self, name: str) -> list[EncoderMeasurement]:
        description = json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        return [EncoderMeasurement.model_validate(measurement) for measurement in description["measurements"]]
