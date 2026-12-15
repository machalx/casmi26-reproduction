
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np

EMBEDDINGS_DIRECTORY = Path("embeddings")
DESCRIPTION_FILE = "about.json"


class SpectrumEmbeddingRepository:
    """Saves and loads passes of spectrum embeddings by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / EMBEDDINGS_DIRECTORY

    def describe(self, name: str, about: dict) -> None:
        """Write the pass's description, refusing a pass of that name made otherwise (another model, precision or
        part size): its parts would not belong together."""
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / DESCRIPTION_FILE
        if path.exists():
            kept = json.loads(path.read_text(encoding="utf-8"))
            if kept != about:
                raise ValueError(f"the pass {name!r} was made otherwise: {kept}")
            return
        path.write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")

    def description(self, name: str) -> dict:
        return json.loads((self.directory / name / DESCRIPTION_FILE).read_text(encoding="utf-8"))

    def save_part(self, name: str, part: int, rows: np.ndarray, embeddings: np.ndarray) -> None:
        """Write part `part`: the embeddings come last, so a part whose embeddings exist is whole."""
        directory = self.directory / name
        np.save(directory / f"rows-{part:03d}.npy", np.asarray(rows, dtype=np.int64))
        np.save(directory / f"embeddings-{part:03d}.npy.tmp.npy", np.asarray(embeddings, dtype=np.float16))
        (directory / f"embeddings-{part:03d}.npy.tmp.npy").rename(directory / f"embeddings-{part:03d}.npy")

    def has_part(self, name: str, part: int) -> bool:
        return (self.directory / name / f"embeddings-{part:03d}.npy").exists()

    def parts(self, name: str) -> int:
        """How many parts the pass `name` was written in, by its description."""
        about = self.description(name)
        return -(-int(about["spectra"]) // int(about["part_size"]))

    def take_available(self, name: str, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The embeddings of the file's `rows` (float16, in the order given) and which of them have one: a spectrum
        of an adduct the pass did not read has none, and its row is zeros."""
        rows = np.asarray(rows, dtype=np.int64)
        found = None
        filled = np.zeros(len(rows), dtype=bool)
        directory = self.directory / name
        for part in range(self.parts(name)):
            if not self.has_part(name, part):
                raise FileNotFoundError(f"the pass {name!r} lacks part {part}: run fingerprint dreams-embeddings")
            part_rows = np.load(directory / f"rows-{part:03d}.npy")
            embeddings = np.load(directory / f"embeddings-{part:03d}.npy", mmap_mode="r")
            if found is None:
                found = np.zeros((len(rows), embeddings.shape[1]), dtype=np.float16)
            places = np.searchsorted(part_rows, rows).clip(0, len(part_rows) - 1)
            inside = part_rows[places] == rows
            found[inside] = embeddings[places[inside]]
            filled |= inside
        if found is None:
            raise FileNotFoundError(f"the pass {name!r} has no part")
        return found, filled

    def iter_parts(self, name: str) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Each part of the pass `name` in order: its rows and its embeddings (float16, memory-mapped); refused when a
        part is missing."""
        directory = self.directory / name
        parts = self.parts(name)
        if parts == 0:
            raise FileNotFoundError(f"the pass {name!r} has no part")
        for part in range(parts):
            if not self.has_part(name, part):
                raise FileNotFoundError(f"the pass {name!r} lacks part {part}")
            yield (
                np.load(directory / f"rows-{part:03d}.npy"),
                np.load(directory / f"embeddings-{part:03d}.npy", mmap_mode="r"),
            )

    def load_all(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Every row of the pass `name` and its embedding (float16), the parts joined in order. A pass of one part is
        read memory-mapped, as it is kept."""
        parts = list(self.iter_parts(name))
        if len(parts) == 1:
            return parts[0]
        return np.concatenate([rows for rows, _ in parts]), np.concatenate([embeddings for _, embeddings in parts])

    def take(self, name: str, parts: int, rows: np.ndarray) -> np.ndarray:
        """The embeddings of the file's `rows` (float16, in the order given), gathered a part at a time from the
        first `parts` parts; refused when a row has none."""
        rows = np.asarray(rows, dtype=np.int64)
        found = None
        filled = np.zeros(len(rows), dtype=bool)
        for part in range(parts):
            if not self.has_part(name, part):
                raise FileNotFoundError(f"the pass {name!r} lacks part {part}: run fingerprint dreams-embeddings")
            directory = self.directory / name
            part_rows = np.load(directory / f"rows-{part:03d}.npy")
            embeddings = np.load(directory / f"embeddings-{part:03d}.npy", mmap_mode="r")
            if found is None:
                found = np.zeros((len(rows), embeddings.shape[1]), dtype=np.float16)
            places = np.searchsorted(part_rows, rows).clip(0, len(part_rows) - 1)
            inside = part_rows[places] == rows
            found[inside] = embeddings[places[inside]]
            filled |= inside
        if found is None or not filled.all():
            raise ValueError(f"the pass {name!r} has no embedding for {int((~filled).sum())} of the rows asked for")
        return found
