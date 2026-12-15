
from pathlib import Path

import pandas as pd

from src.candidates.structure_table import EXACT_MASS
from src.common.content_hash import store_hash, stored_hash
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

STRUCTURE_DATABASE_FILE = Path("external") / "structure_database.parquet"
COLUMNS = [STRUCTURE_KEY, SMILES, EXACT_MASS]


class StructureDatabaseRepository:
    """Saves and loads the external structures, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.path = data_dir / STRUCTURE_DATABASE_FILE

    def exists(self) -> bool:
        return self.path.exists()

    def save(self, external_structures: pd.DataFrame) -> None:
        """Write `external_structures` (a `structure_table`: key, SMILES, exact mass), sorted by mass."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        external_structures[COLUMNS].sort_values(EXACT_MASS, kind="stable").to_parquet(self.path, index=False)
        self.store_content_hash()

    def content_hash(self) -> str | None:
        return stored_hash(self.path)

    def store_content_hash(self) -> str:
        """Compute the table's hash and store it beside the table. Returns it."""
        return store_hash(self.path)

    def load(self) -> pd.DataFrame:
        """The saved external structures. Raises FileNotFoundError when `build-structure-database` hasn't run."""
        if not self.exists():
            raise FileNotFoundError(f"{self.path} is missing: run build-structure-database first")
        return pd.read_parquet(self.path, columns=COLUMNS)
