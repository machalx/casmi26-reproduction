
from pathlib import Path

import pandas as pd

ISOMER_DIRECTORY = Path("forward") / "isomers"
COLUMNS = ["true_key", "kind", "smiles", "key"]


class IsomerTableRepository:
    """Saves and loads isomer tables by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / ISOMER_DIRECTORY

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.parquet"

    def save(self, name: str, table: pd.DataFrame) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        table[COLUMNS].to_parquet(self.path(name), index=False)
        return self.path(name)

    def load(self, name: str) -> pd.DataFrame:
        if not self.path(name).exists():
            raise FileNotFoundError(f"no isomer table {name!r} in {self.directory}: run forward isomers first")
        return pd.read_parquet(self.path(name))
