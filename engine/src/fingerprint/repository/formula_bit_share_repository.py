
import json
from pathlib import Path

import numpy as np

FORMULA_BIT_SHARES_DIRECTORY = Path("fingerprint") / "formula_bit_shares"
SHARES_FILE = "shares.npz"
MANIFEST_FILE = "manifest.json"


class FormulaBitShares:
    """The shares of one table: a formula's bit shares as a dense row on demand."""

    def __init__(self, formulas: np.ndarray, rows: np.ndarray, offsets: np.ndarray, bits: np.ndarray, counts):
        self.formulas = formulas
        self.rows = rows
        self.offsets = offsets
        self.bits = bits
        self.counts = counts
        self.position = {str(formula): place for place, formula in enumerate(formulas)}

    def shares(self, formula: str, size: int = 4096) -> np.ndarray | None:
        """The share of the formula's rows that have each bit; None for a formula the table does not hold."""
        place = self.position.get(formula)
        if place is None:
            return None
        found = np.zeros(size, dtype=np.float32)
        start, end = int(self.offsets[place]), int(self.offsets[place + 1])
        found[self.bits[start:end]] = self.counts[start:end] / max(int(self.rows[place]), 1)
        return found


class FormulaBitShareRepository:
    """Saves and loads formula bit shares by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / FORMULA_BIT_SHARES_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / MANIFEST_FILE).exists()

    def save(self, name: str, shares: FormulaBitShares, manifest: dict) -> Path:
        folder = self.directory / name
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(
            folder / SHARES_FILE,
            formulas=np.asarray(shares.formulas, dtype=str),
            rows=np.asarray(shares.rows, dtype=np.int32),
            offsets=np.asarray(shares.offsets, dtype=np.int64),
            bits=np.asarray(shares.bits, dtype=np.uint16),
            counts=np.asarray(shares.counts, dtype=np.int32),
        )
        (folder / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
        return folder

    def manifest(self, name: str) -> dict:
        """What `save` was given as the manifest of the shares `name`."""
        return json.loads((self.directory / name / MANIFEST_FILE).read_text())

    def load(self, name: str) -> FormulaBitShares:
        with np.load(self.directory / name / SHARES_FILE, allow_pickle=False) as arrays:
            return FormulaBitShares(
                arrays["formulas"], arrays["rows"], arrays["offsets"], arrays["bits"], arrays["counts"]
            )
