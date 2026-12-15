
from pathlib import Path

import numpy as np

from src.fingerprint.datamodels import TrainingPeakNames

PEAK_NAMES_DIRECTORY = Path("fingerprint") / "peak-names"
ROWS_FILE = "rows.npy"
FIELDS = ("named", "parts", "ions")


class PeakNamesRepository:
    """Saves and loads named training peaks by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / PEAK_NAMES_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / ROWS_FILE).exists()

    def save(self, name: str, names: TrainingPeakNames) -> Path:
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        for field in FIELDS:
            np.save(directory / f"{field}.npy", getattr(names, field))
        # The rows last: a set whose rows are written is whole.
        np.save(directory / ROWS_FILE, np.asarray(names.rows))
        return directory

    def load(self, name: str, rows: np.ndarray) -> TrainingPeakNames:
        """The names `name`, mapped from disk. Raises FileNotFoundError when they were not made, ValueError when they
        are not of the spectra at `rows`, in that order."""
        directory = self.directory / name
        if not self.exists(name):
            raise FileNotFoundError(f"no peak names {name!r} in {self.directory}: run `fingerprint peak-names` first")
        stored_rows = np.load(directory / ROWS_FILE)
        if not np.array_equal(stored_rows, rows):
            raise ValueError(f"the peak names {name!r} are not of these spectra: make them again")
        fields = {field: np.load(directory / f"{field}.npy", mmap_mode="r") for field in FIELDS}
        return TrainingPeakNames(rows=stored_rows, **fields)
