
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.candidates.corpus_formula_prior import FORMULA_COUNT_COLUMNS, CorpusFormulaPrior
from src.common.content_hash import store_hash, stored_hash

FORMULA_COUNTS_DIRECTORY = Path("external")
FORMULA_COUNTS_PREFIX = "formula_counts__"
# The file's metadata key that says its corpus left nothing out (`decoder corpus --everything`): such counts include
# every validation and tuning structure once, and a local score with them means nothing.
EVERYTHING_METADATA = b"counted_on_everything"


class FormulaCountRepository:
    """Saves and loads the formula counts of a corpus by the corpus' name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def path(self, corpus: str) -> Path:
        """Where the counts of `corpus` are kept: `external/formula_counts__<corpus>.parquet`."""
        return self.data_dir / FORMULA_COUNTS_DIRECTORY / f"{FORMULA_COUNTS_PREFIX}{corpus}.parquet"

    def exists(self, corpus: str) -> bool:
        return self.path(corpus).exists()

    def save(self, corpus: str, formula_counts: pd.DataFrame, counted_on_everything: bool) -> Path:
        """Write the counts (`formula_count_table`'s columns), marked when the corpus left nothing out, and store the
        file's hash beside it. Returns the path."""
        missing = [column for column in FORMULA_COUNT_COLUMNS if column not in formula_counts.columns]
        if missing:
            raise ValueError(f"a table of formula counts needs the columns {missing}")
        path = self.path(corpus)
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(formula_counts[list(FORMULA_COUNT_COLUMNS)], preserve_index=False)
        metadata = {**(table.schema.metadata or {}), EVERYTHING_METADATA: str(counted_on_everything).encode()}
        pq.write_table(table.replace_schema_metadata(metadata), path)
        self.store_content_hash(corpus)
        return path

    def counted_on_everything(self, corpus: str) -> bool:
        """Whether the counts of `corpus` include every validation and tuning structure (a submission's counts)."""
        metadata = pq.read_schema(self.path(corpus)).metadata or {}
        return metadata.get(EVERYTHING_METADATA) == b"True"

    def content_hash(self, corpus: str) -> str | None:
        return stored_hash(self.path(corpus))

    def store_content_hash(self, corpus: str) -> str:
        """Compute the file's hash and store it beside the file. Returns it."""
        return store_hash(self.path(corpus))

    def load(self, corpus: str) -> CorpusFormulaPrior:
        """The counts of `corpus` as a prior. Raises FileNotFoundError when `decoder formula-counts` hasn't run."""
        if not self.exists(corpus):
            raise FileNotFoundError(f"{self.path(corpus)} is missing: run `decoder formula-counts {corpus}` first")
        return CorpusFormulaPrior(pd.read_parquet(self.path(corpus)))
