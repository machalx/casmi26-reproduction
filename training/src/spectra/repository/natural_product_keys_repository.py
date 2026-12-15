
from pathlib import Path

import pandas as pd

from src.common.content_hash import stored_hash
from src.common.datamodels import FrozenModel
from src.spectra.repository.competition_data_repository import STRUCTURE_KEY

# The same files as `src/candidates/repository/structure_database_repository.STRUCTURE_DATABASE_FILE` and the
# `lotus-2026` table of `PublicStructureRepository` (a test holds the paths equal).
COCONUT_FILE = Path("external") / "structure_database.parquet"
LOTUS_FILE = Path("external") / "structure_tables" / "lotus-2026.parquet"
COCONUT, LOTUS = "coconut", "lotus-2026"


class NaturalProductKeys(FrozenModel):
    """The `inchikey14` of every structure of COCONUT and of LOTUS, and each table's stored hash (None for a table
    written before its hash was kept)."""

    coconut: frozenset[str]
    lotus: frozenset[str]
    hashes: dict[str, str | None]

    def keys(self) -> frozenset[str]:
        """The keys of either table: a natural product by the domain's rule."""
        return self.coconut | self.lotus


class NaturalProductKeysRepository:
    """Reads the two tables' keys, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.paths = {COCONUT: data_dir / COCONUT_FILE, LOTUS: data_dir / LOTUS_FILE}

    def load(self) -> NaturalProductKeys:
        """Raises FileNotFoundError naming the table that is missing."""
        found = {}
        for name, path in self.paths.items():
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing: the {name} table of the natural-product keys")
            found[name] = frozenset(pd.read_parquet(path, columns=[STRUCTURE_KEY])[STRUCTURE_KEY].astype(str))
        return NaturalProductKeys(
            coconut=found[COCONUT],
            lotus=found[LOTUS],
            hashes={name: stored_hash(path) for name, path in self.paths.items()},
        )
