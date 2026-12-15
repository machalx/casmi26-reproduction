
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fingerprint.near_isomers import RIVAL_COLUMNS, STRUCTURE_COLUMNS, NearIsomerTable

NEAR_ISOMER_DIRECTORY = Path("fingerprint") / "near-isomers"
RIVALS_FILE = "rivals.parquet"
STRUCTURES_FILE = "structures.parquet"
BITS_FILE = "bits.npz"
DESCRIPTION_FILE = "about.json"
CONTENT_HASH_KEY = "sha256"


class NearIsomerTableRepository:
    """Saves and loads near tables by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / NEAR_ISOMER_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / DESCRIPTION_FILE).exists()

    def save(self, name: str, table: NearIsomerTable) -> Path:
        """Write `table` as `name`; refused when a table of that name exists. The description goes last: a table
        whose description is written is whole."""
        if self.exists(name):
            raise ValueError(f"the near table {name!r} exists in {self.directory}: a table is written once")
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        table.rivals[RIVAL_COLUMNS].to_parquet(directory / RIVALS_FILE, index=False)
        table.structures[STRUCTURE_COLUMNS].to_parquet(directory / STRUCTURES_FILE, index=False)
        np.savez(directory / BITS_FILE, starts=table.bit_starts, indices=table.bit_indices)
        description = {
            **table.about,
            "fingerprint_size": table.fingerprint_size,
            CONTENT_HASH_KEY: _content_hash(directory),
        }
        (directory / DESCRIPTION_FILE).write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
        return directory

    def load(self, name: str) -> NearIsomerTable:
        """The table `name`. Raises FileNotFoundError when it was not made, ValueError when its files are not the
        ones it was written with."""
        directory = self.directory / name
        if not self.exists(name):
            raise FileNotFoundError(f"no near table {name!r} in {self.directory}: run `fingerprint near-isomers` first")
        about = json.loads((directory / DESCRIPTION_FILE).read_text(encoding="utf-8"))
        if _content_hash(directory) != about[CONTENT_HASH_KEY]:
            raise ValueError(f"the near table {name!r} changed since it was written: build it again under a new name")
        bits = np.load(directory / BITS_FILE)
        return NearIsomerTable(
            rivals=pd.read_parquet(directory / RIVALS_FILE),
            structures=pd.read_parquet(directory / STRUCTURES_FILE),
            bit_starts=bits["starts"],
            bit_indices=bits["indices"],
            fingerprint_size=int(about["fingerprint_size"]),
            about=about,
        )

    def content_hash(self, name: str) -> str:
        """The stored content hash of the table `name`."""
        return json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))[CONTENT_HASH_KEY]


def _content_hash(directory: Path) -> str:
    """One SHA-256 over the table's three data files, in a fixed order."""
    digest = hashlib.sha256()
    for file in (RIVALS_FILE, STRUCTURES_FILE, BITS_FILE):
        digest.update((directory / file).read_bytes())
    return digest.hexdigest()
