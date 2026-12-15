
import fcntl
import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.content_hash import file_sha256
from src.forward.datamodels import SyntheticRecord
from src.forward.record_batch import EXACT_MASS, STRUCTURE_KEY, RecordBatch, record_table

RECORDS_DIRECTORY = Path("forward") / "records"
MANIFEST_FILE = "manifest.json"
PLAN_FILE = "plan.parquet"
CENSUS_FILE = "census.json"
RECORD_FORMAT = 1
ROW_GROUP_SIZE = 16_384
SHARD_ROWS = 262_144
# The manifest's key for a store made by a network trained on everything: for Kaggle only.
EVERYTHING_KEY = "trained_on_everything"
# A table made with `--limit` (a check): never read by default and never left out of a later table.
CHECK_KEY = "limit"


def store_name(network: str, grid: str) -> str:
    return f"{network}__{grid}"


def shard_file(index: int) -> str:
    return f"part-{index:05d}.parquet"


class RecordStore:
    """A store's records, read by mass range or table by table. A shard whose SHA-256 is not the manifest's is
    refused when it is first read."""

    def __init__(self, directory: Path, manifest: dict):
        self.directory = directory
        self.manifest = manifest
        self.adducts = len(manifest["grid"]["adducts"])
        self.settings = len(manifest["grid"]["settings"])
        self._checked: set[Path] = set()
        self._ranges: dict[Path, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def name(self) -> str:
        return self.directory.name

    @property
    def grid_name(self) -> str:
        return self.manifest["grid"]["name"]

    def default_tables(self) -> list[str]:
        return [name for name, table in self.manifest["tables"].items() if not table.get(CHECK_KEY)]

    def between(self, lowest_mass: float, highest_mass: float, tables: Sequence[str] | None = None) -> RecordBatch:
        """The records whose exact mass is from `lowest_mass` to `highest_mass`, from `tables` (every table but the
        checks by default), by increasing mass; a structure key once, the first table's row winning."""
        parts = []
        for table in tables if tables is not None else self.default_tables():
            for shard, info in sorted(self.manifest["tables"][table]["shards"].items()):
                if info["rows"] and info["lowest_mass"] <= highest_mass and info["highest_mass"] >= lowest_mass:
                    parts.append(self._read_range(self.directory / table / shard, info, lowest_mass, highest_mass))
        parts = [part for part in parts if part.num_rows]
        if not parts:
            return RecordBatch(record_table([], self.adducts), self.adducts, self.settings)
        found = pa.concat_tables(parts)
        keys = found.column(STRUCTURE_KEY).to_numpy(zero_copy_only=False)
        _, first = np.unique(keys, return_index=True)
        found = found.take(np.sort(first))
        order = np.argsort(found.column(EXACT_MASS).to_numpy(), kind="stable")
        return RecordBatch(found.take(order), self.adducts, self.settings)

    def shards(self, table: str) -> Iterator[RecordBatch]:
        """The table `table` shard by shard, by increasing mass."""
        for shard, info in sorted(self.manifest["tables"][table]["shards"].items()):
            path = self.directory / table / shard
            self._check(path, info)
            yield RecordBatch(pq.read_table(path), self.adducts, self.settings)

    def _check(self, path: Path, info: dict) -> None:
        if path in self._checked:
            return
        if file_sha256(path) != info["sha256"]:
            raise ValueError(f"the shard {path} is not the one the manifest names (its SHA-256 differs)")
        self._checked.add(path)

    def _read_range(self, path: Path, info: dict, lowest_mass: float, highest_mass: float) -> pa.Table:
        self._check(path, info)
        file = pq.ParquetFile(path)
        if path not in self._ranges:
            column = file.schema_arrow.get_field_index(EXACT_MASS)
            groups = [file.metadata.row_group(index).column(column).statistics for index in range(file.num_row_groups)]
            self._ranges[path] = (
                np.array([np.nan if s is None or not s.has_min_max else s.min for s in groups]),
                np.array([np.nan if s is None or not s.has_min_max else s.max for s in groups]),
            )
        lowest, highest = self._ranges[path]
        # A row group of masses all NaN (unreadable structures) has no statistics and holds nothing in range.
        wanted = np.flatnonzero((highest >= lowest_mass) & (lowest <= highest_mass))
        if not len(wanted):
            return record_table([], self.adducts)
        rows = file.read_row_groups([int(group) for group in wanted])
        masses = rows.column(EXACT_MASS).to_numpy()
        return rows.filter(pa.array((masses >= lowest_mass) & (masses <= highest_mass)))


class SyntheticRecordRepository:
    """Saves and reads stores of synthetic records, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / RECORDS_DIRECTORY

    def store_directory(self, store: str) -> Path:
        return self.directory / store

    def exists(self, store: str) -> bool:
        return (self.store_directory(store) / MANIFEST_FILE).exists()

    def manifest(self, store: str) -> dict:
        path = self.store_directory(store) / MANIFEST_FILE
        if not path.exists():
            raise FileNotFoundError(f"no record store {store!r} in {self.directory}: run forward synthesize first")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("format") != RECORD_FORMAT:
            raise ValueError(f"the record store {store!r} has format {manifest.get('format')}, not {RECORD_FORMAT}")
        return manifest

    def content_hash(self, store: str) -> str:
        return file_sha256(self.store_directory(store) / MANIFEST_FILE)

    def store(self, store: str, local_scoring: bool = True) -> RecordStore:
        """The store `store` to read. With `local_scoring` a store made by a network trained on everything is refused:
        it has seen the validation and tuning structures."""
        manifest = self.manifest(store)
        if local_scoring and manifest.get(EVERYTHING_KEY):
            raise ValueError(
                f"the record store {store!r} was made by a network trained on everything: it is for Kaggle only, never "
                "scored locally"
            )
        return RecordStore(self.store_directory(store), manifest)

    def open_store(self, store: str, header: dict) -> dict:
        """Create the store `store` with `header` (the format, the generator, the grid, how a record is made), or
        check that the existing one was made the same way. Raises ValueError when it was not. Returns the manifest."""
        directory = self.store_directory(store)
        directory.mkdir(parents=True, exist_ok=True)
        with self._locked(store):
            path = directory / MANIFEST_FILE
            if path.exists():
                manifest = json.loads(path.read_text(encoding="utf-8"))
                differing = sorted(key for key, value in header.items() if manifest.get(key) != value)
                if differing:
                    raise ValueError(f"the record store {store!r} was made otherwise: {', '.join(differing)} differ")
                return manifest
            manifest = {**header, "tables": {}}
            self._write_manifest(store, manifest)
            return manifest

    def update_manifest(self, store: str, change: Callable[[dict], None]) -> dict:
        """Apply `change` to the store's manifest under a lock, and write it. Returns it."""
        with self._locked(store):
            manifest = self.manifest(store)
            change(manifest)
            self._write_manifest(store, manifest)
            return manifest

    def plan_path(self, store: str, table: str) -> Path:
        return self.store_directory(store) / table / PLAN_FILE

    def save_plan(self, store: str, table: str, plan: pd.DataFrame) -> Path:
        path = self.plan_path(store, table)
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name(path.name + ".unfinished")
        plan.to_parquet(unfinished, index=False, compression="zstd", row_group_size=ROW_GROUP_SIZE)
        unfinished.replace(path)
        return path

    def load_plan(self, store: str, table: str, columns: Sequence[str] | None = None) -> pd.DataFrame:
        return pd.read_parquet(self.plan_path(store, table), columns=list(columns) if columns else None)

    def shard_path(self, store: str, table: str, index: int) -> Path:
        return self.store_directory(store) / table / shard_file(index)

    def save_shard(self, store: str, table: str, index: int, records: Sequence[SyntheticRecord], adducts: int) -> dict:
        """Write shard `index` of `table`: written as `.unfinished` and renamed when whole. Returns what the manifest
        keeps of it: rows, lowest and highest mass, SHA-256."""
        path = self.shard_path(store, table, index)
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name(path.name + ".unfinished")
        pq.write_table(record_table(records, adducts), unfinished, compression="zstd", row_group_size=ROW_GROUP_SIZE)
        masses = np.array([record.exact_mass for record in records], dtype=np.float64)
        known = masses[np.isfinite(masses)]
        info = {
            "rows": len(records),
            "lowest_mass": float(known.min()) if len(known) else None,
            "highest_mass": float(known.max()) if len(known) else None,
            "sha256": file_sha256(unfinished),
            "bytes": unfinished.stat().st_size,
        }
        unfinished.replace(path)
        return info

    def remove_unfinished(self, store: str, table: str) -> list[Path]:
        """Delete the shards left `.unfinished` by a run that stopped. Returns them."""
        found = sorted((self.store_directory(store) / table).glob("part-*.parquet.unfinished"))
        for path in found:
            path.unlink()
        return found

    def save_census(self, store: str, table: str, census: dict) -> Path:
        path = self.store_directory(store) / table / CENSUS_FILE
        path.write_text(json.dumps(census, indent=2) + "\n", encoding="utf-8")
        return path

    def census(self, store: str, table: str) -> dict | None:
        path = self.store_directory(store) / table / CENSUS_FILE
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    @contextmanager
    def _locked(self, store: str) -> Iterator[None]:
        lock = self.store_directory(store) / "manifest.lock"
        with lock.open("w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _write_manifest(self, store: str, manifest: dict) -> None:
        path = self.store_directory(store) / MANIFEST_FILE
        unfinished = path.with_name(path.name + ".unfinished")
        unfinished.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        unfinished.replace(path)
