"""A derivative table as a standard structure table (`fingerprint derivative-table`), in `data/external/derivative_table/NAME/`."""

import json
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DERIVATIVE_TABLE_DIRECTORY = Path("external") / "derivative_table"
MANIFEST_FILE = "manifest.json"


class DerivativeTableRepository:
    """Saves and loads the parts of a derivative table by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / DERIVATIVE_TABLE_DIRECTORY

    def folder(self, name: str) -> Path:
        return self.directory / name

    def part_path(self, name: str, number: int) -> Path:
        return self.folder(name) / f"part-{number:05d}.parquet"

    def has_part(self, name: str, number: int) -> bool:
        return self.part_path(name, number).exists()

    def save_part(self, name: str, number: int, table: pa.Table) -> Path:
        """Write one part whole: to a temporary file, then renamed."""
        path = self.part_path(name, number)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f".{path.stem}.unfinished.parquet")
        pq.write_table(table, staging, compression="zstd")
        os.replace(staging, path)
        return path

    def load_part(self, name: str, number: int, columns: list[str] | None = None) -> pd.DataFrame:
        return pq.read_table(self.part_path(name, number), columns=columns).to_pandas()

    def has_manifest(self, name: str) -> bool:
        return (self.folder(name) / MANIFEST_FILE).exists()

    def save_manifest(self, name: str, manifest: dict) -> Path:
        path = self.folder(name) / MANIFEST_FILE
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        return path

    def manifest(self, name: str) -> dict:
        path = self.folder(name) / MANIFEST_FILE
        if not path.exists():
            raise FileNotFoundError(f"{self.folder(name)} has no {MANIFEST_FILE}: the table is unfinished")
        return json.loads(path.read_text())

    def load(self, name: str, columns: list[str] | None = None) -> pd.DataFrame:
        """Every row, the parts joined in row order; `columns` to read only some (the SMILES are about 3 GB)."""
        manifest = self.manifest(name)
        return pd.concat(
            [self.load_part(name, part["number"], columns) for part in manifest["parts"]], ignore_index=True
        )
