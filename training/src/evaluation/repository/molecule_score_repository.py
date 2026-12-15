"""Per-molecule reciprocal ranks kept with a recorded validation split."""

import csv
from collections.abc import Mapping
from pathlib import Path

RUNS_DIRECTORY = "runs"
MOLECULE_SCORES_FILE = "molecule_scores.csv"
MOLECULE_ID, RECIPROCAL_RANK = "molecule_id", "reciprocal_rank"


def write_molecule_scores(reciprocal_ranks: Mapping[str, float], path: Path) -> None:
    """Write each molecule's own score, 1 / the rank of its true structure."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([MOLECULE_ID, RECIPROCAL_RANK])
        writer.writerows((molecule_id, repr(score)) for molecule_id, score in reciprocal_ranks.items())


def read_molecule_scores(path: Path, *, strict: bool = False) -> dict[str, float]:
    """Read the scores by molecule ID. Strict reads reject duplicate IDs and invalid reciprocal ranks."""
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, strict=strict)
        if strict and reader.fieldnames is not None and not {MOLECULE_ID, RECIPROCAL_RANK}.issubset(reader.fieldnames):
            raise ValueError("missing molecule score CSV columns")
        scores: dict[str, float] = {}
        for row in reader:
            molecule_id = row[MOLECULE_ID]
            score = float(row[RECIPROCAL_RANK])
            if strict and (not molecule_id or not molecule_id.strip() or molecule_id in scores or not 0 <= score <= 1):
                raise ValueError("invalid or duplicate molecule score")
            scores[molecule_id] = score
        return scores
