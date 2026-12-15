
from pathlib import Path

from src.candidates.datamodels import LinearPoolRankerWeights
from src.candidates.pool_ranker import LinearPoolRanker
from src.common.content_hash import file_sha256

RANKERS_DIRECTORY = Path("models") / "ranker"


class PoolRankerRepository:
    """Saves and loads pool rankers by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / RANKERS_DIRECTORY

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def content_hash(self, name: str) -> str:
        return file_sha256(self.path(name))

    def save(self, name: str, pool_ranker: LinearPoolRanker) -> Path:
        """Write the ranker `name`, replacing one of that name. Returns its file."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path(name).write_text(pool_ranker.weights.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return self.path(name)

    def load(self, name: str) -> LinearPoolRanker:
        """The ranker `name`. Raises FileNotFoundError when it wasn't fitted."""
        if not self.exists(name):
            raise FileNotFoundError(f"no pool ranker {name!r} in {self.directory}: run ranker validate --save first")
        return LinearPoolRanker(
            LinearPoolRankerWeights.model_validate_json(self.path(name).read_text(encoding="utf-8"))
        )
