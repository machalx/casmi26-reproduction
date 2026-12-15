"""A table of label conflicts on disk (`src.evaluation.label_conflicts`, report 08): one parquet file a build,
`data/external/label_conflicts/<name>.parquet`, never written twice, so that a recorded run's table never changes
under it. Its metadata names the training file's and each public library's SHA-256 it was built from: a run refuses a
table built from another library file (`library_hashes`).
"""

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.evaluation.label_conflicts import LIBRARY_NAME, LIBRARY_ROW

LABEL_CONFLICTS_DIR = Path("external") / "label_conflicts"
_TRAINING_SHA256 = b"training_sha256"
_LIBRARY_SHA256 = b"library_sha256"
_PREDICTION_ONLY = b"prediction_only"


def label_conflicts_file(name: str) -> Path:
    """The data-relative path of the table `name`: `training-v1` is `external/label_conflicts/training-v1.parquet`."""
    return LABEL_CONFLICTS_DIR / f"{name}.parquet"


class LabelConflictRepository:
    """The label conflict tables under one data directory."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def path(self, name: str) -> Path:
        return self.data_dir / label_conflicts_file(name)

    def save(self, name: str, conflicts: pd.DataFrame, training_sha256: str, library_hashes: Mapping[str, str]) -> Path:
        """Write the conditional conflicts once, beside the hashes of all files used to build them."""
        return self._save(name, conflicts, library_hashes, {_TRAINING_SHA256: training_sha256.encode()})

    def save_prediction(self, name: str, drops: pd.DataFrame, library_hashes: Mapping[str, str]) -> Path:
        """Write a public-reference-only drop table for prediction over the full training library."""
        if list(drops.columns) != [LIBRARY_NAME, LIBRARY_ROW]:
            raise ValueError("the prediction screen holds only library names and rows")
        return self._save(name, drops, library_hashes, {_PREDICTION_ONLY: b"true"})

    def prediction_only(self, name: str) -> bool:
        metadata = pq.read_schema(self.path(name)).metadata or {}
        return _PREDICTION_ONLY in metadata

    def _save(
        self, name: str, rows: pd.DataFrame, library_hashes: Mapping[str, str], metadata: dict[bytes, bytes]
    ) -> Path:
        path = self.path(name)
        if path.exists():
            raise FileExistsError(f"{path} exists: a built table is never rewritten, give the new one another name")
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(rows, preserve_index=False)
        metadata[_LIBRARY_SHA256] = json.dumps(dict(sorted(library_hashes.items()))).encode()
        pq.write_table(table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata}), path)
        return path

    def load(self, name: str) -> pd.DataFrame:
        """The table `name`; FileNotFoundError, naming the command that builds it, when it is not there."""
        path = self.path(name)
        if not path.is_file():
            raise FileNotFoundError(f"no label conflicts at {path}: `build_public_sources label-conflicts {name}`")
        return pq.read_table(path).to_pandas()

    def library_hashes(self, name: str) -> dict[str, str]:
        """The SHA-256 of each public library's built file the table `name` was built from, by library name."""
        metadata = pq.read_schema(self.path(name)).metadata or {}
        return json.loads(metadata.get(_LIBRARY_SHA256, b"{}"))
