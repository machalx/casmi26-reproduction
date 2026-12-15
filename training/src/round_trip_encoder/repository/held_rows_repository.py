
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.round_trip_encoder.datamodels import HeldRowsManifest, HeldSet

HELD_ROWS_DIRECTORY = Path("round_trip_encoder") / "held_rows"
HELD_SET_FILE = "held_set.parquet"
PRODUCT_KEYS_FILE = "product_keys.npy"
ROWS_FILE = "rows.npy"
KINDS_FILE = "kinds.npy"
MANIFEST_FILE = "manifest.json"
HELD_SET_COLUMNS = ["inchikey14", "smiles", "connectivity_key", "formula", "kind"]
BY_STRUCTURE_KEY = 1
BY_CONNECTIVITY_KEY = 2
AS_PRODUCT = 4


class HeldRowsRepository:
    """Saves and loads held-row lists by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / HELD_ROWS_DIRECTORY

    def folder(self, name: str) -> Path:
        return self.directory / name

    def exists(self, name: str) -> bool:
        return (self.folder(name) / MANIFEST_FILE).exists()

    def save(
        self, name: str, held_set: HeldSet, rows: np.ndarray, kinds: np.ndarray, manifest: HeldRowsManifest
    ) -> Path:
        """Write the list `name`; refused when one of that name is finished."""
        if self.exists(name):
            raise ValueError(f"the held rows {name!r} exist: a list is written once")
        if len(rows) != len(kinds) or (len(rows) and not bool(np.all(np.diff(rows) > 0))):
            raise ValueError("the held rows are ascending and distinct, with a kind each")
        folder = self.folder(name)
        folder.mkdir(parents=True, exist_ok=True)
        held_set.structures[HELD_SET_COLUMNS].to_parquet(folder / HELD_SET_FILE, index=False)
        np.save(folder / PRODUCT_KEYS_FILE, np.asarray(sorted(held_set.product_keys), dtype="U14"))
        np.save(folder / ROWS_FILE, np.asarray(rows, dtype=np.int64))
        np.save(folder / KINDS_FILE, np.asarray(kinds, dtype=np.uint8))
        (folder / MANIFEST_FILE).write_text(json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n")
        return folder

    def manifest(self, name: str) -> HeldRowsManifest:
        if not self.exists(name):
            raise FileNotFoundError(f"no held rows {name!r} in {self.directory}: run round-trip-encoder held-rows")
        return HeldRowsManifest.model_validate_json((self.folder(name) / MANIFEST_FILE).read_text())

    def held_set(self, name: str) -> HeldSet:
        self.manifest(name)
        folder = self.folder(name)
        return HeldSet(
            structures=pd.read_parquet(folder / HELD_SET_FILE),
            product_keys=np.load(folder / PRODUCT_KEYS_FILE, allow_pickle=False),
        )

    def rows(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The held rows and each one's kind."""
        self.manifest(name)
        folder = self.folder(name)
        return np.load(folder / ROWS_FILE, allow_pickle=False), np.load(folder / KINDS_FILE, allow_pickle=False)
