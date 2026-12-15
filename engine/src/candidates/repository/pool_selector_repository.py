
from pathlib import Path

from src.candidates.datamodels import FittedSelector, SelectorExposure
from src.common.content_hash import file_sha256

SELECTORS_DIRECTORY = Path("models") / "selector"


class PoolSelectorRepository:
    """Saves and loads pool selectors by name, in `data_dir/models/selector/NAME.json`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / SELECTORS_DIRECTORY

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def content_hash(self, name: str) -> str:
        return file_sha256(self.path(name))

    def save(self, name: str, fitted: FittedSelector) -> Path:
        """Write the selector `name`, replacing one of that name. Returns its file."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path(name).write_text(fitted.model_dump_json(indent=1) + "\n", encoding="utf-8")
        return self.path(name)

    def load(self, name: str, local_scoring: bool = False) -> FittedSelector:
        """The selector `name`. With `local_scoring`, one whose fit saw every pool (exposure `everything`) is
        refused: it has seen the molecules a local score is read on. Raises FileNotFoundError when it wasn't fitted,
        ValueError when it is refused."""
        if not self.exists(name):
            raise FileNotFoundError(f"no pool selector {name!r} in {self.directory}: run selector fit first")
        fitted = FittedSelector.model_validate_json(self.path(name).read_text(encoding="utf-8"))
        if local_scoring and fitted.exposure == SelectorExposure.EVERYTHING:
            raise ValueError(
                f"the pool selector {name} was fitted to every pool, the cells' and the 250's among them (selector fit "
                "--everything): score it on Kaggle only"
            )
        return fitted
