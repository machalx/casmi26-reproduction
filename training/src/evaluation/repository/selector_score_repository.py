
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel

SELECTOR_SCORES_DIR = Path("validation") / "selector-scores"
SCORE_COLUMNS = (
    "run_id",
    "split",
    "world",
    "molecule_id",
    "place",
    "structure_key",
    "smiles",
    "score",
    "guard_led",
    "library_score",
    "is_true",
    "dropped",
    "scale",
    "fold",
    "rank",
)


class SelectorScoresAbout(FrozenModel):
    """What a scores file holds: the reading that wrote it."""

    name: str
    read_run: str
    splits: tuple[str, ...]
    # The selector's recipe (`FittedSelector.recipe`): the same for every fold's selector of the reading.
    recipe: str
    method: str
    seed: int
    molecules: int
    candidates: int
    code: str
    sha256: str = ""


class SelectorScoreRepository:
    """Saves and loads a reading's selector scores by name. A name already kept is never written again."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / SELECTOR_SCORES_DIR

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.parquet"

    def about_path(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def save(self, about: SelectorScoresAbout, rows: Sequence[dict]) -> Path:
        if self.exists(about.name):
            raise FileExistsError(
                f"selector scores {about.name} exist ({self.path(about.name)}): name the new ones anew"
            )
        self.directory.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(list(rows)).select(list(SCORE_COLUMNS))
        return self._write_table(about, table)

    def save_columns(self, about: SelectorScoresAbout, columns: Mapping[str, Sequence | np.ndarray | pa.Array]) -> Path:
        """Write selector scores directly from columnar arrays (exact same schema as `save`, without per-row dicts)."""
        if self.exists(about.name):
            raise FileExistsError(
                f"selector scores {about.name} exist ({self.path(about.name)}): name the new ones anew"
            )
        self.directory.mkdir(parents=True, exist_ok=True)
        table = pa.table({name: columns[name] for name in SCORE_COLUMNS})
        return self._write_table(about, table)

    def _write_table(self, about: SelectorScoresAbout, table: pa.Table) -> Path:
        pq.write_table(table, self.path(about.name))
        about = about.model_copy(update={"sha256": file_sha256(self.path(about.name))})
        self.about_path(about.name).write_text(about.model_dump_json(indent=1) + "\n", encoding="utf-8")
        return self.path(about.name)

    def load(self, name: str) -> tuple[SelectorScoresAbout, pd.DataFrame]:
        """The scores `name` and what wrote them. Raises FileNotFoundError when they were never written."""
        if not self.exists(name):
            raise FileNotFoundError(f"no selector scores {name!r} in {self.directory}: selector validate --scores")
        about = SelectorScoresAbout.model_validate(json.loads(self.about_path(name).read_text(encoding="utf-8")))
        return about, pq.read_table(self.path(name)).to_pandas()

    def load_split(self, name: str, split: str, columns: Sequence[str] = SCORE_COLUMNS) -> pd.DataFrame:
        """The rows of `name` on one split, only `columns`: a split's share of the file in memory, not the whole.
        Empty when the scores hold no molecule of `split`. Raises FileNotFoundError when they were never written."""
        if not self.exists(name):
            raise FileNotFoundError(f"no selector scores {name!r} in {self.directory}: selector validate --scores")
        return pq.read_table(self.path(name), columns=list(columns), filters=[("split", "=", split)]).to_pandas()
