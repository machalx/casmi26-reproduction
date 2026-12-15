
from pathlib import Path

from src.candidates.datamodels import FittedFormulaRanker
from src.common.content_hash import file_sha256

FORMULA_RANKERS_DIRECTORY = Path("models") / "formula_ranker"


class FormulaRankerRepository:
    """Saves and loads formula rankers by name, in `data_dir/models/formula_ranker/NAME.json`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / FORMULA_RANKERS_DIRECTORY

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def content_hash(self, name: str) -> str:
        return file_sha256(self.path(name))

    def save(self, name: str, fitted: FittedFormulaRanker) -> Path:
        """Write the ranker `name`, replacing one of that name. Returns its file."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path(name).write_text(fitted.model_dump_json() + "\n", encoding="utf-8")
        return self.path(name)

    def load(self, name: str, local_scoring: bool = False) -> FittedFormulaRanker:
        """The ranker `name`. With `local_scoring`, one whose training saw every structure is refused. Raises
        FileNotFoundError when it wasn't fitted, ValueError when it is refused."""
        if not self.exists(name):
            raise FileNotFoundError(f"no formula ranker {name!r} in {self.directory}: run formula-ranker fit first")
        fitted = FittedFormulaRanker.model_validate_json(self.path(name).read_text(encoding="utf-8"))
        if local_scoring and fitted.everything:
            raise ValueError(f"the formula ranker {name} was fitted on every structure: score it on Kaggle only")
        return fitted
