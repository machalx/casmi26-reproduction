
import hashlib
from pathlib import Path

from src.candidates.datamodels import FittedTableRanker, TableRankerExposure
from src.common.serving_model_metadata import read_model_metadata

TABLE_RANKERS_DIRECTORY = Path("models") / "table_ranker"
RANKER_FILE = "ranker.json"


class TableRankerRepository:
    """Saves and loads table rankers by name, in `data_dir/models/table_ranker/NAME/`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / TABLE_RANKERS_DIRECTORY

    def path(self, name: str) -> Path:
        return self.directory / name

    def exists(self, name: str) -> bool:
        return (self.path(name) / RANKER_FILE).exists()

    def files(self, name: str) -> list[Path]:
        """The ranker's files: its json, then its boosters in the bag's order."""
        boosters = sorted(self.path(name).glob("booster_*.txt"), key=lambda path: int(path.stem.split("_")[1]))
        return [self.path(name) / RANKER_FILE, *boosters]

    def content_hash(self, name: str) -> str:
        digest = hashlib.sha256()
        for path in self.files(name):
            digest.update(path.name.encode())
            digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode())
        return digest.hexdigest()

    def save(self, name: str, fitted: FittedTableRanker) -> Path:
        """Write the ranker `name`, replacing one of that name. Returns its folder."""
        folder = self.path(name)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("booster_*.txt"):
            old.unlink()
        for index, text in enumerate(fitted.boosters):
            (folder / f"booster_{index}.txt").write_text(text, encoding="utf-8")
        (folder / RANKER_FILE).write_text(fitted.model_dump_json(indent=1, exclude={"boosters"}) + "\n", "utf-8")
        return folder

    def load(self, name: str, local_scoring: bool = False, *, allow_serving_only: bool = False) -> FittedTableRanker:
        """The ranker `name`. With `local_scoring`, one fitted on every kept pool (exposure `everything`) is refused:
        it has seen the molecules a local score is read on. Raises FileNotFoundError when it wasn't fitted, ValueError
        when it is refused."""
        if not self.exists(name):
            raise FileNotFoundError(f"no table ranker {name!r} in {self.directory}: run table-ranker fit first")
        ranker, *boosters = self.files(name)
        about = read_model_metadata(ranker, allow_serving_only=allow_serving_only and not local_scoring)
        about["boosters"] = [path.read_text(encoding="utf-8") for path in boosters]
        fitted = FittedTableRanker.model_validate(about)
        if local_scoring and fitted.exposure == TableRankerExposure.EVERYTHING:
            raise ValueError(
                f"the table ranker {name} was fitted on every kept pool, the cells' and the organizer's held 250 among "
                "them (table-ranker fit --everything): score it on Kaggle only"
            )
        return fitted
