
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.content_hash import file_sha256

RIVAL_TABLE_DIRECTORY = Path("joint") / "rivals"
RIVALS_FILE = "rivals.parquet"
MOLECULES_FILE = "molecules.parquet"
MANIFEST_FILE = "manifest.json"
SCORES_DIRECTORY = "scores"
RIVAL_COLUMNS = (
    "true_key",
    "true_smiles",
    "rival_key",
    "rival_smiles",
    "source",
    "chosen_by",
    "likeness",
    "tower_score",
)
MOLECULE_COLUMNS = ("run", "split", "molecule_id", "true_key", "true_smiles")
SCORE_COLUMNS = ("split", "molecule_id", "smiles", "is_true", "score")


class RivalTableRepository:
    """Saves and loads rival tables by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / RIVAL_TABLE_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / MANIFEST_FILE).exists()

    def save(self, name: str, rivals: pd.DataFrame, molecules: pd.DataFrame, about: dict[str, Any]) -> Path:
        """Write a new table; refused when `name` exists."""
        if self.exists(name):
            raise ValueError(f"the rival table {name!r} exists: a table is written once")
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        rivals[list(RIVAL_COLUMNS)].to_parquet(directory / RIVALS_FILE, index=False)
        molecules[list(MOLECULE_COLUMNS)].to_parquet(directory / MOLECULES_FILE, index=False)
        manifest = {
            **about,
            "rivals": len(rivals),
            "molecules": len(molecules),
            "rivals_sha256": file_sha256(directory / RIVALS_FILE),
            "molecules_sha256": file_sha256(directory / MOLECULES_FILE),
        }
        (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
        return directory

    def manifest(self, name: str) -> dict[str, Any]:
        if not self.exists(name):
            raise FileNotFoundError(f"no rival table {name!r} in {self.directory}: run joint rivals first")
        return json.loads((self.directory / name / MANIFEST_FILE).read_text(encoding="utf-8"))

    def load(self, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The rivals and the molecules; refused when a file changed since the table was written."""
        manifest = self.manifest(name)
        directory = self.directory / name
        for file, key in ((RIVALS_FILE, "rivals_sha256"), (MOLECULES_FILE, "molecules_sha256")):
            if file_sha256(directory / file) != manifest[key]:
                raise ValueError(f"the rival table {name!r}'s {file} changed since it was written")
        return pd.read_parquet(directory / RIVALS_FILE), pd.read_parquet(directory / MOLECULES_FILE)

    def scores_path(self, name: str, score: str) -> Path:
        return self.directory / name / SCORES_DIRECTORY / f"{score.replace(':', '__')}.parquet"

    def has_scores(self, name: str, score: str) -> bool:
        return self.scores_path(name, score).exists()

    def save_scores(self, name: str, score: str, scores: pd.DataFrame) -> Path:
        path = self.scores_path(name, score)
        path.parent.mkdir(parents=True, exist_ok=True)
        scores[list(SCORE_COLUMNS)].to_parquet(path, index=False)
        return path

    def load_scores(self, name: str, score: str) -> pd.DataFrame:
        return pd.read_parquet(self.scores_path(name, score))
