
from pathlib import Path

import numpy as np

from src.decoder.peak_names import CompactNames

NAMED_PEAKS_DIRECTORY = Path("decoder") / "named-peaks"
ROWS_FILE = "rows.npy"
FIELDS = ("fitting", "parts", "errors_ppm", "twice_rings", "radical", "ions")


class NamedPeaksRepository:
    """Saves and loads the named peaks of a set of training spectra, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / NAMED_PEAKS_DIRECTORY

    def save(self, name: str, rows: np.ndarray, names: CompactNames) -> Path:
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        for field in FIELDS:
            np.save(directory / f"{field}.npy", getattr(names, field))
        # The rows last: a set whose rows are written is whole.
        np.save(directory / ROWS_FILE, np.asarray(rows))
        return directory

    def load(self, name: str, rows: np.ndarray) -> CompactNames | None:
        """The named peaks `name` if they are of the spectra at `rows`, in that order, mapped from disk; None
        otherwise."""
        directory = self.directory / name
        if not (directory / ROWS_FILE).exists() or not np.array_equal(np.load(directory / ROWS_FILE), rows):
            return None
        return CompactNames(**{field: np.load(directory / f"{field}.npy", mmap_mode="r") for field in FIELDS})
