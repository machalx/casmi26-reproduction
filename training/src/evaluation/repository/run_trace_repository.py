
import csv
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.chem.connectivity_key import CONNECTIVITY_KEY_VERSION
from src.common.content_hash import file_sha256
from src.evaluation.repository.kept_pool_repository import RUNS_DIR

CONNECTIVITY_KEYS_FILE = "connectivity_keys.parquet"

# the top of some order, whatever their formula. One file a run, a cache that only saves time.
RANKING_KEYS_FILE = "ranking_keys.parquet"

POOL_KEYS_FILE = "pool_keys.parquet"
FUNNEL_MOLECULES_FILE = "funnel_molecules.csv"
FUNNEL_FILE = "funnel.json"
WATCHES_FILE = "stage_watches.parquet"
PROPOSALS_FILE = "stage_proposals.parquet"
SOURCES_FILE = "sources.parquet"
TRACE_FILE = "trace.json"
# The run's profile, stored in the run's folder by a traced run.
PROFILE_FILE = "profile.json"
TRACE_SCHEMA_VERSION = 1
NEIGHBOURS_DIR = Path("validation") / "neighbours"
SEEDS_FILE = "seeds.parquet"
NEIGHBOURS_FILE = "neighbours.parquet"
NEIGHBOURS_MANIFEST = "manifest.json"
WATCH_SCHEMA = pa.schema(
    [
        ("molecule_id", pa.string()),
        ("group", pa.string()),
        ("stage", pa.string()),
        ("sequence", pa.int64()),
        ("watch", pa.string()),
        ("ordered", pa.bool_()),
        ("size", pa.int64()),
        ("place", pa.int64()),
        ("identity", pa.string()),
        ("score", pa.float64()),
    ]
)
PROPOSAL_SCHEMA = pa.schema(
    [
        ("molecule_id", pa.string()),
        ("group", pa.string()),
        ("stage", pa.string()),
        ("place", pa.int64()),
        ("identity", pa.string()),
        ("smiles", pa.string()),
        ("score", pa.float64()),
    ]
)
SEED_SCHEMA = pa.schema(
    [
        ("molecule_id", pa.string()),
        ("moves", pa.int64()),
        ("source", pa.string()),
        ("seed_key", pa.string()),
        ("seed_smiles", pa.string()),
        ("edits", pa.string()),
        ("mass_difference", pa.float64()),
        ("between_smiles", pa.string()),
    ]
)
SOURCE_SCHEMA = pa.schema(
    [
        ("molecule_id", pa.string()),
        ("source", pa.string()),
        ("state", pa.string()),
        ("part", pa.string()),
        ("count", pa.int64()),
    ]
)


class RunTraceRepository:
    """Saves and loads a run's trace and the funnel's files, one folder a split."""

    def __init__(self, data_dir: Path, runs_dir: Path | None = None):
        self.runs_dir = runs_dir if runs_dir is not None else data_dir / RUNS_DIR
        self.neighbours_dir = (runs_dir.parent if runs_dir is not None else data_dir / "validation") / "neighbours"

    def has_trace(self, run_id: str, split: str) -> bool:
        return (self.split_dir(run_id, split) / TRACE_FILE).exists()

    def save_trace(
        self, run_id: str, split: str, watches: Sequence, proposals: Sequence[tuple], sources: Sequence, fields: Mapping
    ) -> Path:
        """Write the stage watches, the wider lists (when any were kept), the sources and `trace.json`."""
        folder = self.split_dir(run_id, split)
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.Table.from_pylist([w.model_dump() for w in watches], schema=WATCH_SCHEMA), folder / WATCHES_FILE
        )
        names = PROPOSAL_SCHEMA.names
        pq.write_table(
            pa.Table.from_pylist([dict(zip(names, row, strict=True)) for row in proposals], schema=PROPOSAL_SCHEMA),
            folder / PROPOSALS_FILE,
        )
        pq.write_table(
            pa.Table.from_pylist([row.model_dump(mode="json") for row in sources], schema=SOURCE_SCHEMA),
            folder / SOURCES_FILE,
        )
        trace = {
            "schema_version": TRACE_SCHEMA_VERSION,
            **fields,
            "files": {name: file_sha256(folder / name) for name in (WATCHES_FILE, PROPOSALS_FILE, SOURCES_FILE)},
        }
        (folder / TRACE_FILE).write_text(json.dumps(trace, indent=1, default=str))
        return folder

    def load_trace(self, run_id: str, split: str) -> dict:
        """`trace.json`; raises ValueError when a file changed after it was written."""
        folder = self.split_dir(run_id, split)
        trace = json.loads((folder / TRACE_FILE).read_text())
        for name, digest in trace["files"].items():
            if file_sha256(folder / name) != digest:
                raise ValueError(f"{folder / name} changed after the run kept it: its hash is not the trace's")
        return trace

    def load_watches(self, run_id: str, split: str) -> list[dict]:
        self.load_trace(run_id, split)
        return pq.read_table(self.split_dir(run_id, split) / WATCHES_FILE).to_pylist()

    def load_sources(self, run_id: str, split: str) -> list[dict]:
        self.load_trace(run_id, split)
        return pq.read_table(self.split_dir(run_id, split) / SOURCES_FILE).to_pylist()

    def load_proposals(self, run_id: str, split: str, group: str, stage: str) -> list[dict]:
        """One group's wider list of one stage."""
        self.load_trace(run_id, split)
        table = pq.read_table(
            self.split_dir(run_id, split) / PROPOSALS_FILE, filters=[("group", "=", group), ("stage", "=", stage)]
        )
        return table.to_pylist()

    def save_neighbours(self, split: str, seeds: Sequence, neighbours: Sequence, manifest: Mapping) -> Path:
        """Write a split's `seeds.parquet` (a row a path), `neighbours.parquet` (a row a molecule) and
        `manifest.json`."""
        folder = self.neighbours_dir / split
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(_table([row.model_dump() for row in seeds], SEED_SCHEMA), folder / SEEDS_FILE)
        pq.write_table(pa.Table.from_pylist([row.model_dump() for row in neighbours]), folder / NEIGHBOURS_FILE)
        (folder / NEIGHBOURS_MANIFEST).write_text(json.dumps(dict(manifest), indent=1, default=str))
        return folder

    def load_neighbours(self, split: str) -> list[dict] | None:
        path = self.neighbours_dir / split / NEIGHBOURS_FILE
        return pq.read_table(path).to_pylist() if path.exists() else None

    def load_seeds(self, split: str) -> dict[str, list[str]]:
        """The keys of each molecule's seeds at one move (section 9), when the split's seeds are kept; empty
        otherwise."""
        path = self.neighbours_dir / split / SEEDS_FILE
        if not path.exists():
            return {}
        seeds: dict[str, list[str]] = {}
        for row in pq.read_table(path, columns=["molecule_id", "moves", "seed_key"]).to_pylist():
            if row["moves"] == 1:
                seeds.setdefault(row["molecule_id"], []).append(row["seed_key"])
        return seeds

    def load_seed_paths(self, split: str) -> list[dict] | None:
        """Every row of a split's `seeds.parquet` (a row a path: molecule, moves, source, seed, the moves' names);
        None when the split's seeds are not kept."""
        path = self.neighbours_dir / split / SEEDS_FILE
        if not path.exists():
            return None
        return pq.read_table(path, columns=["molecule_id", "moves", "source", "seed_key", "edits"]).to_pylist()

    def split_dir(self, run_id: str, split: str) -> Path:
        return self.runs_dir / run_id / split

    def save_connectivity_keys(self, run_id: str, split: str, keys: Mapping[str, Mapping[str, str | None]]) -> None:
        rows = [
            {"molecule_id": molecule_id, "smiles": smiles, "connectivity_key": key}
            for molecule_id, molecule_keys in keys.items()
            for smiles, key in molecule_keys.items()
        ]
        folder = self.split_dir(run_id, split)
        folder.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(
            rows,
            schema=pa.schema(
                [("molecule_id", pa.string()), ("smiles", pa.string()), ("connectivity_key", pa.string())],
                metadata={"connectivity_key_version": str(CONNECTIVITY_KEY_VERSION)},
            ),
        )
        pq.write_table(table, folder / CONNECTIVITY_KEYS_FILE)

    def save_ranking_keys(self, run_id: str, keys: Mapping[str, str | None]) -> None:
        folder = self.runs_dir / run_id
        folder.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(
            [{"smiles": smiles, "connectivity_key": key} for smiles, key in keys.items()],
            schema=pa.schema(
                [("smiles", pa.string()), ("connectivity_key", pa.string())],
                metadata={"connectivity_key_version": str(CONNECTIVITY_KEY_VERSION)},
            ),
        )
        pq.write_table(table, folder / RANKING_KEYS_FILE)

    def save_pool_keys(self, run_id: str, keys: Mapping[str, str | None]) -> None:
        folder = self.runs_dir / run_id
        folder.mkdir(parents=True, exist_ok=True)
        merged = {**self.load_pool_keys(run_id), **keys}
        table = pa.Table.from_pylist(
            [{"smiles": smiles, "connectivity_key": key} for smiles, key in merged.items()],
            schema=pa.schema(
                [("smiles", pa.string()), ("connectivity_key", pa.string())],
                metadata={"connectivity_key_version": str(CONNECTIVITY_KEY_VERSION)},
            ),
        )
        written = folder / f".{POOL_KEYS_FILE}.{os.getpid()}"
        pq.write_table(table, written)
        os.replace(written, folder / POOL_KEYS_FILE)

    def load_pool_keys(self, run_id: str) -> dict[str, str | None]:
        """The run's pool keys (`save_pool_keys`); empty when none are kept, or they were computed by another version
        of the key."""
        return self._keys(self.runs_dir / run_id / POOL_KEYS_FILE)

    def load_ranking_keys(self, run_id: str) -> dict[str, str | None]:
        """Empty when none are kept, or they were computed by another version of the key."""
        return self._keys(self.runs_dir / run_id / RANKING_KEYS_FILE)

    @staticmethod
    def _keys(path: Path) -> dict[str, str | None]:
        """A file of keys by SMILES; empty when it is missing or computed by another version of the key."""
        if not path.exists():
            return {}
        table = pq.read_table(path)
        if (table.schema.metadata or {}).get(b"connectivity_key_version", b"").decode() != str(
            CONNECTIVITY_KEY_VERSION
        ):
            return {}
        return dict(zip(table.column("smiles").to_pylist(), table.column("connectivity_key").to_pylist(), strict=True))

    def load_connectivity_keys(self, run_id: str, split: str) -> dict[str, dict[str, str | None]] | None:
        """None when none are kept, or they were computed by another version of the key."""
        path = self.split_dir(run_id, split) / CONNECTIVITY_KEYS_FILE
        if not path.exists():
            return None
        table = pq.read_table(path)
        version = (table.schema.metadata or {}).get(b"connectivity_key_version", b"").decode()
        if version != str(CONNECTIVITY_KEY_VERSION):
            return None
        keys: dict[str, dict[str, str | None]] = {}
        for row in table.to_pylist():
            keys.setdefault(row["molecule_id"], {})[row["smiles"]] = row["connectivity_key"]
        return keys

    def save_funnel(self, run_id: str, split: str, rows: Sequence[Mapping], tables: Mapping) -> Path:
        """Write `funnel_molecules.csv` (a row a molecule) and `funnel.json` (the tables as numbers)."""
        folder = self.split_dir(run_id, split)
        folder.mkdir(parents=True, exist_ok=True)
        columns = list(dict.fromkeys(name for row in rows for name in row))
        with (folder / FUNNEL_MOLECULES_FILE).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        (folder / FUNNEL_FILE).write_text(json.dumps(tables, indent=1))
        return folder

    def funnel_splits(self, run_id: str) -> list[str]:
        """The splits of a run that `pool-funnel show` read."""
        return sorted(path.parent.name for path in (self.runs_dir / run_id).glob(f"*/{FUNNEL_MOLECULES_FILE}"))

    def load_funnel(self, run_id: str, split: str) -> dict:
        path = self.split_dir(run_id, split) / FUNNEL_FILE
        return json.loads(path.read_text()) if path.exists() else {}

    def load_funnel_molecules(self, run_id: str, split: str) -> list[dict[str, str]]:
        path = self.split_dir(run_id, split) / FUNNEL_MOLECULES_FILE
        if not path.exists():
            raise FileNotFoundError(f"no funnel of run {run_id} on {split}: run `pool-funnel show {run_id}` first")
        with path.open(newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))


def _table(rows: list[dict], schema: pa.Schema) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=schema)
