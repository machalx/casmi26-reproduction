
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.candidates.structure_table import EXACT_MASS
from src.common.content_hash import store_hash, stored_hash
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

PUBCHEM_FILE = Path("external") / "pubchem_structures.parquet"
ROW_GROUP_SIZE = 1 << 16
# A structure's row in the table, from 0: the row of the stores made in the table's order.
TABLE_ROW = "table_row"


def pubchem_members(path: Path, wanted: set[str]) -> set[str]:
    """Find deposited connectivity keys in a Parquet snapshot without loading the full table."""
    if not wanted:
        return set()
    matched: set[str] = set()
    query = pa.array(sorted(wanted), type=pa.string())
    for batch in pq.ParquetFile(path).iter_batches(columns=[STRUCTURE_KEY]):
        keys = batch.column(0)
        matched.update(pc.unique(pc.filter(keys, pc.is_in(keys, value_set=query))).to_pylist())
        if matched == wanted:
            break
    return matched


class PubchemStructureRepository:
    """Saves PubChem's structures sorted by mass, and reads the ones between two masses."""

    def __init__(self, data_dir: Path, row_group_size: int = ROW_GROUP_SIZE):
        self.path = data_dir / PUBCHEM_FILE
        self.row_group_size = row_group_size
        self._file: pq.ParquetFile | None = None
        # Each row group's lowest and highest mass.
        self._lowest = np.zeros(0)
        self._highest = np.zeros(0)
        # Each row group's first row in the table.
        self._group_starts = np.zeros(0, dtype=np.int64)

    def exists(self) -> bool:
        return self.path.exists()

    def save(self, structures: pd.DataFrame) -> int:
        """Write `structures` (key, SMILES, exact mass), sorted by mass, replacing the file. Returns their number."""
        return self.save_batches([structures.sort_values(EXACT_MASS, kind="stable")])

    def save_batches(self, batches: Iterable[pd.DataFrame]) -> int:
        """Write the structures of `batches` (each key, SMILES, exact mass), replacing the file: for a table too
        large to hold at once. The batches must be sorted by mass and follow each other by increasing mass, or the
        mass windows can't be read; raises ValueError otherwise. Returns the number of structures written."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema([(STRUCTURE_KEY, pa.string()), (SMILES, pa.string()), (EXACT_MASS, pa.float64())])
        written, highest = 0, -np.inf
        # Written beside the file and moved over it at the end: a run that is reading the old table keeps it whole.
        unfinished = self.path.with_name(self.path.name + ".unfinished")
        with pq.ParquetWriter(unfinished, schema, compression="zstd") as writer:
            for batch in batches:
                masses = batch[EXACT_MASS].to_numpy()
                if len(masses) and (masses[0] < highest or (np.diff(masses) < 0).any()):
                    raise ValueError("PubChem's structures must be written by increasing mass")
                if len(masses):
                    highest = float(masses[-1])
                table = pa.Table.from_pandas(
                    batch[[STRUCTURE_KEY, SMILES, EXACT_MASS]], schema=schema, preserve_index=False
                )
                writer.write_table(table, row_group_size=self.row_group_size)
                written += len(batch)
        unfinished.replace(self.path)
        self._file = None
        self.store_content_hash()
        return written

    def content_hash(self) -> str | None:
        return stored_hash(self.path)

    def store_content_hash(self) -> str:
        """Compute the table's hash and store it beside the table. Returns it."""
        return store_hash(self.path)

    def structure_count(self) -> int:
        return self._opened().metadata.num_rows

    def batches(self, columns: list[str], batch_size: int) -> Iterator[pa.RecordBatch]:
        """The whole table, a batch of `batch_size` rows at a time, by increasing mass: only `columns`."""
        yield from self._opened().iter_batches(batch_size=batch_size, columns=columns)

    def structures_between(self, lowest_mass: float, highest_mass: float, with_rows: bool = False) -> pd.DataFrame:
        """The structures whose exact mass is from `lowest_mass` to `highest_mass`, by increasing mass: key, SMILES and
        exact mass, and with `with_rows` each one's row in the table (`TABLE_ROW`, the row of the stores made in the
        table's order: `pubchem-r2-4096`, `pubchem-b1`). Raises FileNotFoundError when the table wasn't built.

        Example: `structures_between(46.0414, 46.0423)` gives ethanol and dimethyl ether (46.041865 Da).
        """
        file = self._opened()
        # The row groups that can hold such a mass: the file is sorted, so they follow each other.
        first = int(np.searchsorted(self._highest, lowest_mass, side="left"))
        last = int(np.searchsorted(self._lowest, highest_mass, side="right"))
        if first >= last:
            empty = pd.DataFrame({STRUCTURE_KEY: [], SMILES: [], EXACT_MASS: np.zeros(0)})
            return empty.assign(**{TABLE_ROW: np.zeros(0, dtype=np.int64)}) if with_rows else empty
        rows = file.read_row_groups(list(range(first, last)), columns=[STRUCTURE_KEY, SMILES, EXACT_MASS]).to_pandas()
        if with_rows:
            rows[TABLE_ROW] = self._group_starts[first] + np.arange(len(rows), dtype=np.int64)
        masses = rows[EXACT_MASS].to_numpy()
        return rows[(masses >= lowest_mass) & (masses <= highest_mass)].reset_index(drop=True)

    def sample_around(self, masses: np.ndarray, per_mass: int, tolerance_ppm: float, seed: int) -> pd.DataFrame:
        """Up to `per_mass` structures drawn at random within `tolerance_ppm` of each of `masses`, each structure         once, by increasing mass: key, SMILES and exact mass."""
        file = self._opened()
        all_masses = file.read(columns=[EXACT_MASS]).column(0).to_numpy()
        masses = np.asarray(masses, dtype=np.float64)
        margins = masses * tolerance_ppm * 1e-6
        first = np.searchsorted(all_masses, masses - margins, side="left")
        counts = np.searchsorted(all_masses, masses + margins, side="right") - first
        del all_masses
        drawn = first[:, None] + (np.random.default_rng(seed).random((len(masses), per_mass)) * counts[:, None])
        positions = np.unique(drawn.astype(np.int64)[counts > 0])
        sizes = [file.metadata.row_group(group).num_rows for group in range(file.num_row_groups)]
        group_starts = np.concatenate([[0], np.cumsum(sizes)])
        groups = np.searchsorted(group_starts, positions, side="right") - 1
        parts = [
            file.read_row_group(int(group), columns=[STRUCTURE_KEY, SMILES, EXACT_MASS])
            .take(pa.array(positions[groups == group] - group_starts[group]))
            .to_pandas()
            for group in np.unique(groups)
        ]
        if not parts:
            return pd.DataFrame({STRUCTURE_KEY: [], SMILES: [], EXACT_MASS: np.zeros(0)})
        return pd.concat(parts, ignore_index=True)

    def _opened(self) -> pq.ParquetFile:
        if self._file is None:
            if not self.exists():
                raise FileNotFoundError(f"no PubChem structures at {self.path}: run build-pubchem-database first")
            self._file = pq.ParquetFile(self.path)
            metadata = self._file.metadata
            column = self._file.schema_arrow.names.index(EXACT_MASS)
            statistics = [
                metadata.row_group(group).column(column).statistics for group in range(metadata.num_row_groups)
            ]
            self._lowest = np.array([group.min for group in statistics], dtype=np.float64)
            self._highest = np.array([group.max for group in statistics], dtype=np.float64)
            sizes = [metadata.row_group(group).num_rows for group in range(metadata.num_row_groups)]
            self._group_starts = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        return self._file
