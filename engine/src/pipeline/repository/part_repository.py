
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from src.common.run_timer import RunTimes

MOLECULES_SUFFIX = ".molecules.txt"
RANKINGS_SUFFIX = ".rankings.jsonl"
PART_NAME = re.compile(r"round(\d+)-part(\d+)")


class PartRanking(NamedTuple):
    smiles: list[str]
    arms: dict[str, list[str]]


def part_name(round_number: int, part_number: int) -> str:
    """The name of a part: `round1-part2`, both counted from 1."""
    return f"round{round_number}-part{part_number}"


class PartRepository:
    """Reads and writes the files of the parts of one run, in `folder` (beside the run's output:
    `submission.parts/` for `submission.csv`)."""

    def __init__(self, folder: Path):
        self.folder = folder

    def write_molecules(self, name: str, molecule_ids: Sequence[str]) -> None:
        """The molecules part `name` ranks, in its order; a ranking file left by an earlier run is removed."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self._path(name, MOLECULES_SUFFIX).write_text("".join(f"{molecule_id}\n" for molecule_id in molecule_ids))
        for stale in (
            self._path(name, RANKINGS_SUFFIX),
            self.submission_path(name),
            self.times_path(name),
            self.b_provenance_path(name),
        ):
            stale.unlink(missing_ok=True)

    def b_provenance_path(self, name: str) -> Path:
        return self._path(name, ".b-provenance.jsonl")

    def read_molecules(self, name: str) -> list[str]:
        """The molecules part `name` ranks. Raises FileNotFoundError when it was given none."""
        return self._path(name, MOLECULES_SUFFIX).read_text().split()

    def add_ranking(
        self, name: str, molecule_id: str, ranking: Sequence[str], arms: Mapping[str, list[str]] | None = None
    ) -> None:
        """Keep one molecule's ranking of part `name` on disk at once: a line appended and flushed."""
        line = json.dumps(
            {"molecule_id": molecule_id, "smiles": list(ranking), **({"arms": dict(arms)} if arms else {})}
        )
        with self._path(name, RANKINGS_SUFFIX).open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    def read_rankings(self, name: str) -> dict[str, list[str]]:
        """The latest complete ranking each molecule has in part `name`."""
        return {molecule_id: row.smiles for molecule_id, row in self.ranking_rows(name).items()}

    def ranking_rows(self, name: str) -> dict[str, PartRanking]:
        """The latest complete ranking and arms per molecule. A trailing partial line leaves its earlier row live, and
        a line of another shape is left out."""
        path = self._path(name, RANKINGS_SUFFIX)
        if not path.is_file():
            return {}
        rankings: dict[str, PartRanking] = {}
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if (row := ranking_row(line)) is not None:
                rankings[row[0]] = row[1]
        return rankings

    def part_names(self) -> list[str]:
        """The parts that were given molecules in this folder, in the order they ran: by round, then by number."""
        names = (path.name.removesuffix(MOLECULES_SUFFIX) for path in self.folder.glob(f"*{MOLECULES_SUFFIX}"))
        numbered = [(tuple(map(int, found.groups())), name) for name in names if (found := PART_NAME.fullmatch(name))]
        return [name for _, name in sorted(numbered)]

    def finished_rankings(self) -> dict[str, list[str]]:
        """Each molecule's latest complete ranking in a part that was given it, a later round's over an earlier's. These
        are the rows `PartedPrediction` joins into the run's file, so for a run stopped before it joined its parts they
        are what it had finished. Empty when no part ranked a molecule or the folder does not exist.

        Example: part 1 was given m1 and m3 and wrote m1; part 2 was given m2 and m4, wrote m2 and was killed half way
        through m4's line. The finished rankings are m1's and m2's."""
        finished: dict[str, list[str]] = {}
        for name in self.part_names():
            given = set(self.read_molecules(name))
            rows = self.ranking_rows(name).items()
            finished.update({molecule_id: row.smiles for molecule_id, row in rows if molecule_id in given})
        return finished

    def read_times(self, name: str) -> RunTimes | None:
        """The times part `name` wrote when it ended; None for a part that did not end well."""
        path = self.times_path(name)
        if not path.is_file():
            return None
        try:
            return RunTimes.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def submission_path(self, name: str) -> Path:
        return self._path(name, ".csv")

    def times_path(self, name: str) -> Path:
        return self._path(name, ".times.json")

    def _path(self, name: str, suffix: str) -> Path:
        return self.folder / f"{name}{suffix}"


def ranking_row(line: str) -> tuple[str, PartRanking] | None:
    """A line's molecule id and ranking, or None for a line that is not a whole row: cut short, or of another shape (a
    molecule id that is not a string, or a ranking or an arm that is not a list of strings)."""
    try:
        row = json.loads(line)
    except ValueError:
        return None
    if not isinstance(row, dict) or not isinstance(molecule_id := row.get("molecule_id"), str):
        return None
    smiles, arms = row.get("smiles"), row.get("arms", {})
    if not _strings(smiles) or not isinstance(arms, dict) or not all(map(_strings, arms.values())):
        return None
    return molecule_id, PartRanking(list(smiles), {arm: list(ranked) for arm, ranked in arms.items()})


def _strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)
