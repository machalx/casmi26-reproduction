
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from src.common.content_hash import WEIGHTS_HASH_KEY, describe_hash, described_hash, file_sha256
from src.towers.datamodels import TowerMeasurement, TowerTrainingConfig, TwoTowerConfig
from src.towers.network import TwoTowerNetwork

MODELS_DIRECTORY = Path("models") / "towers"
WEIGHTS_FILE = "weights.pt"
DESCRIPTION_FILE = "model.json"

# section 9): judged on Kaggle only.
EVERYTHING_KEY = "trained_on_everything"


class TwoTowerRepository:
    """Saves and loads two-tower networks by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / MODELS_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / WEIGHTS_FILE).exists()

    def save(
        self,
        name: str,
        network: TwoTowerNetwork,
        training_config: TowerTrainingConfig,
        measurements: Sequence[TowerMeasurement],
        initialized_from: str | None = None,
        provenance: dict | None = None,
    ) -> Path:
        """Write the network `name`, replacing one of that name, with `provenance` in its description. Returns its
        directory."""
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(network.state_dict(), directory / WEIGHTS_FILE)
        description = {
            "network": network.config.model_dump(mode="json"),
            "training": training_config.model_dump(mode="json"),
            "initialized_from": initialized_from,
            "measurements": [measurement.model_dump(mode="json") for measurement in measurements],

            **(provenance or {}),

            WEIGHTS_HASH_KEY: file_sha256(directory / WEIGHTS_FILE),
        }
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        return directory

    def load(self, name: str, device: torch.device) -> TwoTowerNetwork:
        """The network `name`, on `device`, ready to score. Raises FileNotFoundError when it wasn't trained."""
        directory = self.directory / name
        if not self.exists(name):
            raise FileNotFoundError(f"no two-tower network {name!r} in {self.directory}: run towers train first")
        description = json.loads((directory / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        network = TwoTowerNetwork(TwoTowerConfig.model_validate(description["network"]))
        network.load_state_dict(torch.load(directory / WEIGHTS_FILE, map_location=device, weights_only=True))
        return network.to(device).eval()

    def weights_path(self, name: str) -> Path:
        return self.directory / name / WEIGHTS_FILE

    def weights_hash(self, name: str) -> str | None:
        return described_hash(self.directory / name / DESCRIPTION_FILE)

    def store_weights_hash(self, name: str) -> str:
        """Compute the hash of the weights of the network `name` and store it in its description. Returns it."""
        return describe_hash(self.directory / name / DESCRIPTION_FILE, self.weights_path(name))

    def measurements(self, name: str) -> list[TowerMeasurement]:
        description = json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        return [TowerMeasurement.model_validate(measurement) for measurement in description["measurements"]]

    def trained_on_everything(self, name: str) -> bool:
        """Whether the network `name` was trained on every structure, the validation and tuning ones included
        (`towers train --everything`): a local score of it means nothing."""
        description = self.directory / name / DESCRIPTION_FILE
        return description.is_file() and bool(json.loads(description.read_text(encoding="utf-8")).get(EVERYTHING_KEY))
