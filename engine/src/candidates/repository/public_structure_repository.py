
import json
from pathlib import Path

import pandas as pd

from src.candidates.public_structure_sources import LICENCE, SOURCE_IDS
from src.candidates.structure_table import EXACT_MASS
from src.common.content_hash import store_hash, stored_hash
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

STRUCTURE_TABLES_DIR = Path("external") / "structure_tables"
COLUMNS = [STRUCTURE_KEY, SMILES, EXACT_MASS, SOURCE_IDS, LICENCE]
# `public-new`: the structures of LOTUS 2026-04, ChEBI and LIPID MAPS that the structure database and the training file

# licence is non-commercial.
NEW_STRUCTURES_TABLE = "public-new"
NEW_STRUCTURE_PARTS = ("lotus-2026", "chebi", "lipidmaps")

# allowed) add to the structure database, the training file and `public-new`. A table of its own, so that the
# profiles reading `public-new` keep their files.
SECOND_NEW_STRUCTURES_TABLE = "public-new-2"
SECOND_NEW_STRUCTURE_PARTS = ("npatlas", "mibig", "streptomedb")
NEW_STRUCTURE_TABLES = {
    NEW_STRUCTURES_TABLE: NEW_STRUCTURE_PARTS,
    SECOND_NEW_STRUCTURES_TABLE: SECOND_NEW_STRUCTURE_PARTS,
}

# key PubChem's table does not hold (`build_public_sources off-pubchem`). S47 read the two tables as holding about one
# public test molecule; this one says whether that molecule is one S43's PubChem group could already list.
OFF_PUBCHEM_TABLE = "public-new-off-pubchem"
OFF_PUBCHEM_PARTS = (NEW_STRUCTURES_TABLE, SECOND_NEW_STRUCTURES_TABLE)
PUBLIC_STRUCTURE_SOURCES = (
    "npatlas",
    "mibig",
    "streptomedb",
    "chebi",
    "lipidmaps",
    "lotus-2026",
    "foodb",
    "phenolicsdb",
    NEW_STRUCTURES_TABLE,
    SECOND_NEW_STRUCTURES_TABLE,
    OFF_PUBCHEM_TABLE,
)


class PublicStructureRepository:
    """Saves and loads one public source's structure table, with a description of its release beside it."""

    def __init__(self, data_dir: Path, source: str):
        if source not in PUBLIC_STRUCTURE_SOURCES:
            raise ValueError(f"unknown structure source {source!r}; known: {', '.join(PUBLIC_STRUCTURE_SOURCES)}")
        self.source = source
        self.path = data_dir / STRUCTURE_TABLES_DIR / f"{source}.parquet"
        self.description_path = self.path.with_suffix(".json")

    def exists(self) -> bool:
        return self.path.exists()

    def save(self, table: pd.DataFrame, description: dict) -> str:
        """Write `table` sorted by mass and its `description` (release, date, licence, counts). Returns its hash."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        table[COLUMNS].sort_values(EXACT_MASS, kind="stable").to_parquet(self.path, index=False)
        digest = store_hash(self.path)
        self.description_path.write_text(json.dumps({**description, "sha256": digest}, indent=2, sort_keys=True))
        return digest

    def content_hash(self) -> str | None:
        return stored_hash(self.path)

    def load(self) -> pd.DataFrame:
        if not self.exists():
            raise FileNotFoundError(f"{self.path} is missing: run `build_public_sources structures {self.source}`")
        return pd.read_parquet(self.path, columns=COLUMNS)

    def description(self) -> dict:
        return json.loads(self.description_path.read_text())
