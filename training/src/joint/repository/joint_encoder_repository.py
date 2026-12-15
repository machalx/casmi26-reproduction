
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.common.content_hash import describe_hash, described_hash, file_sha256
from src.joint.end_to_end_data import EndToEndConfig
from src.joint.end_to_end_trainer import EndToEndMeasurement
from src.joint.network import JointEncoderConfig, JointEncoderNetwork

MODELS_DIRECTORY = Path("models") / "joint"
DATA_DIRECTORY = Path("joint") / "encoder_data"
WEIGHTS_FILE = "weights.pt"
DESCRIPTION_FILE = "model.json"
TRAINING_DIRECTORY = "training"
MANIFEST_FILE = "manifest.json"
# The marker of a network trained on everything (for Kaggle only, never scored locally).
EVERYTHING_KEY = "trained_on_everything"


class JointEncoderRepository:
    """Saves and loads trained joint encoders by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / MODELS_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / WEIGHTS_FILE).exists()

    def checkpoint_directory(self, name: str) -> Path:
        return self.directory / name / TRAINING_DIRECTORY

    def save(
        self,
        name: str,
        state: dict[str, torch.Tensor],
        config: JointEncoderConfig,
        training_config: EndToEndConfig,
        measurements: Sequence[EndToEndMeasurement],
        about: dict[str, Any],
    ) -> Path:
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(state, directory / WEIGHTS_FILE)
        description = {
            "kind": "joint encoder",
            "network": config.model_dump(mode="json"),
            "training": training_config.model_dump(mode="json"),
            "measurements": [measurement.model_dump(mode="json") for measurement in measurements],
            **about,
        }
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=1) + "\n", encoding="utf-8")
        describe_hash(directory / DESCRIPTION_FILE, directory / WEIGHTS_FILE)
        return directory

    def description(self, name: str) -> dict[str, Any]:
        if not self.exists(name):
            raise FileNotFoundError(f"no joint encoder {name!r} in {self.directory}: run joint train first")
        return json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))

    def weights_hash(self, name: str) -> str | None:
        return described_hash(self.directory / name / DESCRIPTION_FILE)

    def load(self, name: str, device: torch.device, local_scoring: bool = True) -> JointEncoderNetwork:
        """The network `name` on `device`, ready to read. With `local_scoring` one trained on everything is refused:
        it has seen the validation and tuning structures."""
        description = self.description(name)
        if local_scoring and description.get(EVERYTHING_KEY):
            raise ValueError(f"{name!r} was trained on everything: it is for Kaggle only, never scored locally")
        network = JointEncoderNetwork(JointEncoderConfig.model_validate(description["network"]))
        network.load_state_dict(
            torch.load(self.directory / name / WEIGHTS_FILE, map_location=device, weights_only=True)
        )
        return network.to(device).eval()


class EndToEndDataRepository:
    """Saves and loads the data of an end-to-end training by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / DATA_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / MANIFEST_FILE).exists()

    def save_side(self, name: str, side: str, arrays: dict[str, np.ndarray]) -> None:
        folder = self.directory / name / side
        folder.mkdir(parents=True, exist_ok=True)
        for key, array in arrays.items():
            np.save(folder / f"{key}.npy", np.asarray(array), allow_pickle=False)

    def save_manifest(self, name: str, manifest: dict[str, Any]) -> Path:
        """Written last: data without a manifest are unfinished and do not exist."""
        path = self.directory / name / MANIFEST_FILE
        path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        return path

    def manifest(self, name: str) -> dict[str, Any]:
        if not self.exists(name):
            raise FileNotFoundError(f"no encoder data {name!r} in {self.directory}: run joint encoder-data first")
        return json.loads((self.directory / name / MANIFEST_FILE).read_text(encoding="utf-8"))

    def content_hash(self, name: str) -> str:
        """The SHA-256 of the data's manifest, which names every input's hash and every count."""
        self.manifest(name)
        return file_sha256(self.directory / name / MANIFEST_FILE)

    def load_side(self, name: str, side: str) -> dict[str, np.ndarray]:
        self.manifest(name)
        folder = self.directory / name / side
        return {path.stem: np.load(path, mmap_mode="r", allow_pickle=False) for path in sorted(folder.glob("*.npy"))}
