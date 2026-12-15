
from pathlib import Path

import numpy as np

from src.common.content_hash import store_hash, stored_hash

NATURAL_LIKENESS_FILE = Path("external") / "natural_likeness.npz"


class NaturalLikenessRepository:
    """Saves and loads the likeness's weights, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.path = data_dir / NATURAL_LIKENESS_FILE

    def exists(self) -> bool:
        return self.path.exists()

    def save(self, weights: np.ndarray, bias: float, radius: int) -> None:
        """Write the weights (one a fingerprint bit), the constant and the fingerprint's radius, and store the
        file's hash beside it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.path, weights=np.asarray(weights, dtype=np.float32), bias=np.float64(bias), radius=np.int64(radius)
        )
        self.store_content_hash()

    def content_hash(self) -> str | None:
        return stored_hash(self.path)

    def store_content_hash(self) -> str:
        """Compute the file's hash and store it beside the file. Returns it."""
        return store_hash(self.path)

    def load(self) -> tuple[np.ndarray, float, int]:
        """The weights, the constant and the fingerprint's radius. Raises FileNotFoundError when
        `build-natural-likeness` hasn't run."""
        if not self.exists():
            raise FileNotFoundError(f"{self.path} is missing: run build-natural-likeness first")
        with np.load(self.path) as stored:
            return stored["weights"].astype(np.float32), float(stored["bias"]), int(stored["radius"])
