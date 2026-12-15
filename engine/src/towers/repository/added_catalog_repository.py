
import json
from pathlib import Path

import pandas as pd

from src.common.content_hash import file_sha256

ADDED_CATALOGS_DIRECTORY = Path("towers") / "added-catalogs"
STRUCTURES_FILE = "structures.parquet"
SUMMARY_FILE = "summary.json"
# The column naming the catalog a structure came from: lotus, massbank, coconut-2026-11, pubchem.
CATALOG = "catalog"


class AddedCatalogRepository:
    """Saves and loads added catalogs by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / ADDED_CATALOGS_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / STRUCTURES_FILE).exists()

    def save(self, name: str, structures: pd.DataFrame, summary: dict) -> Path:
        """Write the catalog `name`, replacing one of that name, with the hash of its structures in its summary."""
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        structures.to_parquet(directory / STRUCTURES_FILE, index=False)
        summary = {**summary, "structures_sha256": file_sha256(directory / STRUCTURES_FILE)}
        (directory / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return directory

    def load(self, name: str) -> pd.DataFrame:
        """The structures of the catalog `name`. Raises FileNotFoundError when it wasn't built."""
        if not self.exists(name):
            raise FileNotFoundError(f"no added catalog {name!r} in {self.directory}: run towers added-catalog first")
        return pd.read_parquet(self.directory / name / STRUCTURES_FILE)

    def summary(self, name: str) -> dict:
        return json.loads((self.directory / name / SUMMARY_FILE).read_text(encoding="utf-8"))
