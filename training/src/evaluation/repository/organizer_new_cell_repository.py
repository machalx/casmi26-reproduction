
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict

from src.common.content_hash import file_sha256
from src.evaluation.organizer_new_cell import (
    ACCESSIONS,
    ADDUCTS,
    MOLECULE_COLUMNS,
    MOLECULE_ID,
    PART,
    SPECTRA,
    SPECTRUM_ROWS,
    TRUE_SMILES,
    OrganizerNewCell,
)
from src.evaluation.parity_set import CONNECTIVITY_KEY
from src.spectra.repository.competition_data_repository import STRUCTURE_KEY

CELL_DIRECTORY = Path("validation") / "o-new"
MOLECULES_FILE = "molecules.parquet"
MANIFEST_FILE = "manifest.json"
BUILD_VERSION = 1
MOLECULES_SCHEMA = pa.schema(
    [
        (MOLECULE_ID, pa.string()),
        (CONNECTIVITY_KEY, pa.string()),
        (STRUCTURE_KEY, pa.string()),
        (TRUE_SMILES, pa.string()),
        (SPECTRA, pa.int64()),
        (PART, pa.string()),
        (SPECTRUM_ROWS, pa.list_(pa.int64())),
        (ACCESSIONS, pa.list_(pa.string())),
        (ADDUCTS, pa.list_(pa.string())),
    ]
)


class StoredOrganizerNewCell(BaseModel):
    """The stored list and its manifest, the list's hash checked."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    molecules: pd.DataFrame
    manifest: dict

    @property
    def molecules_sha256(self) -> str:
        return self.manifest["molecules_sha256"]


class OrganizerNewCellRepository:
    """Saves the cell's list once under `data_dir`, and reads it back with its hash checked."""

    def __init__(self, data_dir: Path):
        self.folder = data_dir / CELL_DIRECTORY

    @property
    def molecules_path(self) -> Path:
        return self.folder / MOLECULES_FILE

    @property
    def manifest_path(self) -> Path:
        return self.folder / MANIFEST_FILE

    def exists(self) -> bool:
        return self.molecules_path.is_file() and self.manifest_path.is_file()

    def save(self, cell: OrganizerNewCell, provenance: dict) -> dict:
        """Write the list and its manifest (`provenance`: the reference file, the named molecules' source, the config,
        the code), and return the manifest. Refuses a list that exists: a cell a run reads is never rewritten."""
        if self.molecules_path.exists() or self.manifest_path.exists():
            raise FileExistsError(f"{self.molecules_path} exists; the cell o-new is written once")
        self.folder.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(cell.molecules[MOLECULE_COLUMNS], schema=MOLECULES_SCHEMA, preserve_index=False)
        pq.write_table(table, self.molecules_path)
        manifest = {
            "build_version": BUILD_VERSION,
            "molecules_sha256": file_sha256(self.molecules_path),
            **provenance,
            "counts": cell.counts,
        }
        self.manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    def load(self) -> StoredOrganizerNewCell:
        """The stored list. Raises FileNotFoundError when it was not built, and ValueError when the molecules file is
        not the one the manifest names."""
        if not self.exists():
            raise FileNotFoundError(
                f"no cell o-new at {self.folder}: build it first (python -m cli.dataset_audit o-new-build)"
            )
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        actual = file_sha256(self.molecules_path)
        if actual != manifest["molecules_sha256"]:
            raise ValueError(
                f"{self.molecules_path} has hash {actual[:10]}, its manifest {manifest['molecules_sha256'][:10]}: the "
                "list changed after it was built"
            )
        molecules = pq.read_table(self.molecules_path).to_pandas()
        for column in (SPECTRUM_ROWS, ACCESSIONS, ADDUCTS):
            molecules[column] = [list(values) for values in molecules[column]]
        return StoredOrganizerNewCell(molecules=molecules, manifest=manifest)
