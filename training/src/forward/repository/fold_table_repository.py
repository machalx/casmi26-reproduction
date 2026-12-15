
import json
from pathlib import Path

import pandas as pd

from src.common.content_hash import file_sha256

FOLDS_DIRECTORY = Path("forward") / "folds"


class FoldTableRepository:
    """Saves and loads fold tables by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / FOLDS_DIRECTORY

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.parquet"

    def manifest_path(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def save(self, name: str, table: pd.DataFrame, about: dict) -> str:
        """Write the table and its manifest (with the table's SHA-256); refused when the table exists. Returns the
        hash."""
        if self.exists(name):
            raise ValueError(f"the fold table {name!r} exists: a fold table is written once")
        self.directory.mkdir(parents=True, exist_ok=True)
        partial = self.path(name).with_suffix(".parquet.partial")
        table.to_parquet(partial, index=False)
        partial.replace(self.path(name))
        sha256 = file_sha256(self.path(name))
        manifest = {**about, "sha256": sha256}
        self.manifest_path(name).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        return sha256

    def load(self, name: str) -> pd.DataFrame:
        if not self.exists(name):
            raise FileNotFoundError(f"no fold table {name!r} in {self.directory}: run forward folds first")
        return pd.read_parquet(self.path(name))

    def manifest(self, name: str) -> dict:
        if not self.manifest_path(name).exists():
            raise FileNotFoundError(f"no fold table {name!r} in {self.directory}: run forward folds first")
        return json.loads(self.manifest_path(name).read_text(encoding="utf-8"))

    def sha256(self, name: str) -> str:
        """The table's hash as its manifest holds it; refused when the file on disk differs."""
        stored = self.manifest(name)["sha256"]
        if file_sha256(self.path(name)) != stored:
            raise ValueError(f"the fold table {name!r} differs from its manifest's hash")
        return stored
