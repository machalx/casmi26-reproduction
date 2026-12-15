
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from src.public_stack.datamodels import InputStageReport, StageSource, WholeRunResult
from src.public_stack.repository.kept_run_repository import CANDIDATE_SEPARATOR, MOLECULE_ID, SMILES

ANSWER_FILE = "submission.csv"
STAGES_FILE = "stages.json"
INFO_FILE = "run-info.txt"


def write_ranking_file(rankings: Mapping[str, Sequence[str]], path: Path) -> None:
    """Writes `rankings` as their submission file, in the rankings' order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([MOLECULE_ID, SMILES])
        for molecule_id, ranking in rankings.items():
            writer.writerow([molecule_id, CANDIDATE_SEPARATOR.join(ranking)])


class WholeRunRepository:
    """Writes one whole run's folder. It owns the folder's layout."""

    def __init__(self, folder: Path):
        self.folder = folder

    def write(
        self, result: WholeRunResult, info: Mapping[str, str], input_stages: Sequence[InputStageReport] = ()
    ) -> None:
        """Every stage's files, the answer, the stages' record (after `input_stages`, the makers of the merge's
        inputs, when the run made them), and `run-info.txt` ending in `status=0`."""
        working = self.folder / "working"
        for stage in result.stages:
            if stage.file is not None:
                write_ranking_file(stage.rankings, working / stage.file)
            if stage.cell is not None:
                write_ranking_file(stage.rankings, self.folder / "trace" / "after-cell" / f"c{stage.cell:02d}.csv")
        write_ranking_file(result.rankings, working / ANSWER_FILE)
        record = [
            {
                "stage": stage.stage,
                "source": StageSource.OURS.value,
                "cell": None,
                "file": None,
                "seconds": stage.seconds,
                "report": None,
                "input": stage.model_dump(mode="json"),
            }
            for stage in input_stages
        ] + [
            {
                "stage": stage.stage,
                "source": stage.source.value,
                "cell": stage.cell,
                "file": stage.file,
                "seconds": result.seconds.get(stage.stage),
                "report": None if stage.report is None else stage.report.model_dump(mode="json"),
            }
            for stage in result.stages
        ]
        (self.folder / STAGES_FILE).write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
        lines = [f"{key}={value}" for key, value in info.items()] + ["status=0"]
        (self.folder / INFO_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def stages(self) -> list[dict]:
        """The stages' record as written."""
        return json.loads((self.folder / STAGES_FILE).read_text(encoding="utf-8"))
