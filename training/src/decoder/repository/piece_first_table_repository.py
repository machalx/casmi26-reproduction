
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.common.content_hash import file_sha256
from src.decoder.piece_first_rows import PieceFirstTable
from src.decoder.repository.structure_decoder_repository import EVERYTHING_KEY

TABLES_DIRECTORY = Path("decoder") / "piece_first"
STRUCTURES_FILE = "structures.parquet"
TOKENS_FILE = "tokens.npy"
SPELLING_ENDS_FILE = "spelling_ends.npy"
START_LENGTHS_FILE = "start_lengths.npy"
STRUCTURE_ENDS_FILE = "structure_ends.npy"
SUMMARY_FILE = "summary.json"
SMILES = "smiles"
TOKENS_HASH_KEY = "tokens_sha256"
VOCABULARY_KEY = "vocabulary"


class PieceFirstTableRepository:
    """Saves and loads piece-first tables by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / TABLES_DIRECTORY
        # Each table's structures as an index of their SMILES, kept once read: a training asks twice (its measured
        # structures, its corpus), and a table of millions of structures takes half a minute to index.
        self._smiles_indexes: dict[str, pd.Index] = {}

    def folder(self, name: str) -> Path:
        return self.directory / name

    def exists(self, name: str) -> bool:
        return (self.folder(name) / SUMMARY_FILE).exists()

    def save(self, name: str, structures: pd.DataFrame, table: PieceFirstTable, summary: dict) -> Path:
        """Write the table `name`: `structures` one row a structure in the table's order, `summary` what it was
        built from. Refuses a table that exists (a training names its table and its hash). Returns its folder."""
        if self.exists(name):
            raise FileExistsError(
                f"a piece-first table {name!r} exists at {self.folder(name)}: a table is written once"
            )
        if len(structures) != table.structures or SMILES not in structures.columns:
            raise ValueError("the structures are one row a structure of the table, with their SMILES")
        if table.structures and int(table.structure_ends[-1]) != table.spellings:
            raise ValueError("the last structure ends at the last spelling")
        if table.spellings and int(table.spelling_ends[-1]) != len(table.tokens):
            raise ValueError("the last spelling ends at the last token")
        folder = self.folder(name)
        folder.mkdir(parents=True, exist_ok=True)
        structures.to_parquet(folder / STRUCTURES_FILE, index=False)
        np.save(folder / TOKENS_FILE, np.asarray(table.tokens, dtype=np.int16))
        np.save(folder / SPELLING_ENDS_FILE, np.asarray(table.spelling_ends, dtype=np.int64))
        np.save(folder / START_LENGTHS_FILE, np.asarray(table.start_lengths, dtype=np.int16))
        np.save(folder / STRUCTURE_ENDS_FILE, np.asarray(table.structure_ends, dtype=np.int64))
        written = {**summary, TOKENS_HASH_KEY: file_sha256(folder / TOKENS_FILE)}
        (folder / SUMMARY_FILE).write_text(json.dumps(written, indent=2) + "\n", encoding="utf-8")
        return folder

    def summary(self, name: str) -> dict:
        path = self.folder(name) / SUMMARY_FILE
        if not path.exists():
            raise FileNotFoundError(
                f"no piece-first table {name!r} in {self.directory}: run decoder piece-first-table {name}"
            )
        return json.loads(path.read_text(encoding="utf-8"))

    def vocabulary(self, name: str) -> tuple[str, ...]:
        """The tokens the table's numbers are of: a decoder with another vocabulary can't read it."""
        return tuple(self.summary(name)[VOCABULARY_KEY])

    def tokens_hash(self, name: str) -> str:
        return self.summary(name)[TOKENS_HASH_KEY]

    def trained_on_everything(self, name: str) -> bool:
        """Whether the table was built without its leak gates (`--everything`): for a submission's decoder only."""
        return bool(self.summary(name).get(EVERYTHING_KEY))

    def load(self, name: str) -> PieceFirstTable:
        """The table `name`, its arrays mapped from disk."""
        self.summary(name)
        folder = self.folder(name)
        return PieceFirstTable(
            tokens=np.load(folder / TOKENS_FILE, mmap_mode="r"),
            spelling_ends=np.load(folder / SPELLING_ENDS_FILE, mmap_mode="r"),
            start_lengths=np.load(folder / START_LENGTHS_FILE, mmap_mode="r"),
            structure_ends=np.load(folder / STRUCTURE_ENDS_FILE, mmap_mode="r"),
        )

    def structures(self, name: str) -> pd.DataFrame:
        """One row a structure of the table, in its order."""
        self.summary(name)
        return pd.read_parquet(self.folder(name) / STRUCTURES_FILE)

    def structures_of(self, name: str, smiles: Sequence[str | None]) -> np.ndarray:
        """The table's structure of each of `smiles` (canonical SMILES without stereo, as `structure_description`
        gives them), -1 for one the table does not hold and for None."""
        if name not in self._smiles_indexes:
            self.summary(name)
            held = pq.read_table(self.folder(name) / STRUCTURES_FILE, columns=[SMILES]).column(SMILES).to_pandas()
            index = pd.Index(held)
            if not index.is_unique:
                raise ValueError(f"the piece-first table {name!r} holds a structure twice")
            self._smiles_indexes[name] = index
        asked = pd.Index(["" if text is None else text for text in smiles])
        return self._smiles_indexes[name].get_indexer(asked).astype(np.int64)
