
import csv
import json
import re
from pathlib import Path

from src.common.datamodels import FrozenModel

MOLECULE_ID = "molecule_id"
SMILES = "smiles"
CANDIDATE_SEPARATOR = ";"
COMPLETE_STATUS = "status=0"


class KeptCell(FrozenModel):
    """One code cell of a kept run."""

    cell: int
    seconds: float
    since_start: float
    submission_sha256: str | None = None
    error: str | None = None


class KeptVersion(FrozenModel):
    """One version of a `submission*.csv` a kept run wrote."""

    number: int
    seconds: float
    # Relative to the working folder: `submission.csv`, `p2s_pipeline/submission.csv`.
    path: str
    sha256: str


def read_ranking_file(path: Path) -> dict[str, tuple[str, ...]]:
    """A submission file's rankings by molecule id, in the file's order; the SMILES as written, none dropped.

    Example: the row `m_1,CCO;CCN` gives `{"m_1": ("CCO", "CCN")}`."""
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != [MOLECULE_ID, SMILES]:
            raise ValueError(f"{path} has columns {reader.fieldnames}, expected {[MOLECULE_ID, SMILES]}")
        return {row[MOLECULE_ID]: tuple(row[SMILES].split(CANDIDATE_SEPARATOR)) for row in reader}


class KeptRunRepository:
    """Reads one kept run. It owns the folder's layout."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.working = folder / "working"
        self.trace = folder / "trace"

    @property
    def name(self) -> str:
        return self.folder.name

    def complete(self) -> bool:
        """Whether the run ended and its driver reported no failing cell."""
        info = self.folder / "run-info.txt"
        return info.is_file() and info.read_text().rstrip().endswith(COMPLETE_STATUS)

    def info(self) -> dict[str, str]:
        """The `key=value` words of `run-info.txt`."""
        text = (self.folder / "run-info.txt").read_text()
        return dict(re.findall(r"(\w+)=(\S+)", text))

    def cells(self) -> list[KeptCell]:
        path = self.trace / "cells.jsonl"
        return [KeptCell(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]

    def versions(self) -> list[KeptVersion]:
        path = self.trace / "versions.jsonl"
        if not path.is_file():
            return []
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        return [
            KeptVersion(number=row["n"], seconds=row["seconds"], path=row["path"], sha256=row["sha256"]) for row in rows
        ]

    def after_cells(self) -> dict[int, dict[str, tuple[str, ...]]]:
        """The rankings after each cell that changed `submission.csv`, by the cell's index."""
        files = sorted((self.trace / "after-cell").glob("c*.csv"))
        return {int(file.stem[1:]): read_ranking_file(file) for file in files}

    def version_rankings(self, version: KeptVersion) -> dict[str, tuple[str, ...]]:
        name = f"{version.number:04d}__{version.path.replace('/', '__')}"
        return read_ranking_file(self.trace / "versions" / name)

    def working_rankings(self, name: str) -> dict[str, tuple[str, ...]]:
        """A submission file of the working folder by its name: `submission_pre_aprior.csv`."""
        return read_ranking_file(self.working / name)

    def working_ranking_names(self) -> list[str]:
        """The `submission*.csv` files at the working folder's top."""
        return sorted(path.name for path in self.working.glob("submission*.csv"))
