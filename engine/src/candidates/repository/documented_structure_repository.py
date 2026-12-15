
import json
from collections.abc import Collection, Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.candidates.documented_structures import (
    CHANNEL_COUNTS,
    DOCUMENTATION,
    LIBRARY_DEPOSITED,
    DocumentedStructures,
)
from src.candidates.structure_table import EXACT_MASS
from src.common.content_hash import store_hash, stored_hash
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

DOCUMENTED_STRUCTURES_FILE = Path("external") / "documented_structures.parquet"
# The table built from PubChem's own counts over all of its structures.
PUBCHEM_TABLE = "pubchem"
# The channel prior's table: the two counts of `pubchem` and four more terms, over every recorded structure.
CHANNEL_TABLE = "pubchem-channel"
# The name a command gives the default table, PubChemLite's, which a profile's block names None.
PUBCHEMLITE_TABLE = "pubchemlite"
REQUIRED_COLUMNS = [STRUCTURE_KEY, SMILES, EXACT_MASS, DOCUMENTATION]
# A table written a batch at a time holds no SMILES: its structures are looked up, never proposed.
BATCH_REQUIRED_COLUMNS = [STRUCTURE_KEY, EXACT_MASS, DOCUMENTATION]
# The rows of a row group of a table written a batch at a time: a mass window reads one or two of them.
ROW_GROUP_SIZE = 1 << 16
# The key of the Parquet metadata that holds a table's description (its sources and their licences).
DESCRIPTION_METADATA_KEY = b"casmi.description"
# The tables too large to load whole: 91 million rows.
_READ_BY_KEY_ONLY = frozenset({CHANNEL_TABLE})
_BUILD_COMMANDS = {
    None: "build-documented-structures",
    PUBCHEM_TABLE: "build-pubchem-documented-structures",
    CHANNEL_TABLE: "build-pubchem-documented-structures --synonyms --sid-map --lotus",
}


class DocumentedStructureRepository:
    """Saves and loads the tables of documented structures, in `data_dir`. `table` names one: None is PubChemLite's."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def path(self, table: str | None = None) -> Path:
        """Where the table `table` is kept: `documented_structures.parquet`, or for a named one
        `documented_structures_<table>.parquet`."""
        if table is None:
            return self.data_dir / DOCUMENTED_STRUCTURES_FILE
        return self.data_dir / DOCUMENTED_STRUCTURES_FILE.with_name(f"documented_structures_{table}.parquet")

    def description_path(self, table: str | None = None) -> Path:
        """Where the description of a table written a batch at a time is kept: beside it, as JSON."""
        return self.path(table).with_suffix(".json")

    def exists(self, table: str | None = None) -> bool:
        return self.path(table).exists()

    def save(self, documented_structures: pd.DataFrame, table: str | None = None) -> None:
        """Write `documented_structures` (key, SMILES, exact mass, documentation, and the counts it has), sorted by
        mass, and store the table's hash beside it."""
        missing = [column for column in REQUIRED_COLUMNS if column not in documented_structures.columns]
        if missing:
            raise ValueError(f"a table of documented structures needs the columns {missing}")
        path = self.path(table)
        path.parent.mkdir(parents=True, exist_ok=True)
        documented_structures.sort_values(EXACT_MASS, kind="stable").to_parquet(path, index=False)
        self.store_content_hash(table)

    def save_batches(self, batches: Iterable[pa.Table], table: str, description: dict) -> int:
        """Write a table too large to hold at once, a batch at a time, with `description` (its sources, their         licences and its counts) in the file's metadata and beside it as JSON with the table's hash."""
        path = self.path(table)
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name(path.name + ".unfinished")
        metadata = {DESCRIPTION_METADATA_KEY: json.dumps(description, sort_keys=True).encode()}
        writer: pq.ParquetWriter | None = None
        written, highest = 0, -np.inf
        try:
            for batch in batches:
                missing = [column for column in BATCH_REQUIRED_COLUMNS if column not in batch.column_names]
                if missing:
                    raise ValueError(f"a table of documented structures needs the columns {missing}")
                masses = batch.column(EXACT_MASS).to_numpy()
                if len(masses) and (masses[0] < highest or (np.diff(masses) < 0).any()):
                    raise ValueError("a table written a batch at a time must be written by increasing mass")
                if len(masses):
                    highest = float(masses[-1])
                if writer is None:
                    schema = batch.schema.with_metadata(metadata)
                    writer = pq.ParquetWriter(unfinished, schema, compression="zstd")
                writer.write_table(batch.cast(schema), row_group_size=ROW_GROUP_SIZE)
                written += batch.num_rows
        finally:
            if writer is not None:
                writer.close()
        if writer is None:
            raise ValueError("no batch to write")
        unfinished.replace(path)
        digest = self.store_content_hash(table)
        self.description_path(table).write_text(json.dumps({**description, "sha256": digest}, indent=2, sort_keys=True))
        return written

    def description(self, table: str) -> dict:
        """The description of a table written a batch at a time: its sources, their licences, its counts."""
        return json.loads(self.description_path(table).read_text())

    def content_hash(self, table: str | None = None) -> str | None:
        return stored_hash(self.path(table))

    def store_content_hash(self, table: str | None = None) -> str:
        """Compute the table's hash and store it beside the table. Returns it."""
        return store_hash(self.path(table))

    def load_table(self, table: str | None = None, structure_keys: Collection[str] | None = None) -> pd.DataFrame:
        """The saved table; with `structure_keys`, only its rows of those keys (read by a filter, so a reading of
        kept pools need not hold the 5.4 million rows of `pubchem`). Raises FileNotFoundError when its build command
        hasn't run, and ValueError for a table too large to load whole (`pubchem-channel`) without keys."""
        if not self.exists(table):
            command = _BUILD_COMMANDS.get(table, f"build-{table}-documented-structures")
            raise FileNotFoundError(f"{self.path(table)} is missing: run {command} first")
        if structure_keys is None:
            if table in _READ_BY_KEY_ONLY:
                raise ValueError(f"the table {table} holds about 91 million structures: read it by structure key")
            return pd.read_parquet(self.path(table))
        if not structure_keys:
            return pq.read_schema(self.path(table)).empty_table().to_pandas()
        return pd.read_parquet(self.path(table), filters=[(STRUCTURE_KEY, "in", sorted(set(structure_keys)))])

    def load(self, table: str | None = None, structure_keys: Collection[str] | None = None) -> DocumentedStructures:
        """The documented structures, found by mass and by key; with `structure_keys`, only those of the table.
        A table with the channel's terms gives them too, and a table without SMILES (`pubchem-channel`) gives
        empty ones. Raises FileNotFoundError without the table."""
        return _documented(self.load_table(table, structure_keys))

    def load_mass_window(self, table: str | None, lowest: float, highest: float) -> DocumentedStructures:
        """The table's structures whose exact mass is within `lowest` to `highest`, as `load` gives them: the table is
        sorted by mass, so only the row groups that meet the window are read (about 30 ms for a window of 50 ppm of
        `pubchem-channel`, 30,000 structures). Raises FileNotFoundError without the table."""
        if not self.exists(table):
            command = _BUILD_COMMANDS.get(table, f"build-{table}-documented-structures")
            raise FileNotFoundError(f"{self.path(table)} is missing: run {command} first")
        frame = pd.read_parquet(self.path(table), filters=[(EXACT_MASS, ">=", lowest), (EXACT_MASS, "<=", highest)])
        return _documented(frame)


def _documented(frame: pd.DataFrame) -> DocumentedStructures:
    """A table's rows as documented structures, with the channel's terms when it has them."""
    channel_terms = None
    if LIBRARY_DEPOSITED in frame.columns:
        columns = [
            column
            for column in frame.columns
            if column in CHANNEL_COUNTS or column == LIBRARY_DEPOSITED or column.startswith("in_")
        ]
        channel_terms = {column: frame[column].to_numpy() for column in columns}
    return DocumentedStructures(
        frame[STRUCTURE_KEY].tolist(),
        frame[SMILES].tolist() if SMILES in frame.columns else [""] * len(frame),
        frame[EXACT_MASS].to_numpy(),
        frame[DOCUMENTATION].to_numpy(),
        channel_terms,
    )
