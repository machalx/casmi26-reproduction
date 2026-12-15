"""The Morgan bits of a derivative table's rows (`fingerprint derivative-bits`), in `data/fingerprint/derivative_bits/NAME/`."""

import json
import os
from pathlib import Path

import numpy as np

DERIVATIVE_BITS_DIRECTORY = Path("fingerprint") / "derivative_bits"
MANIFEST_FILE = "manifest.json"
JOINED_DIRECTORY = "joined"
JOINED_ARRAYS = ("counts", "offsets", "bits")
PART_ARRAYS = ("first_row", "counts", "offsets", "bits")


class DerivativeBitsRepository:
    """Saves and loads the shards of a derivative table's bits by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / DERIVATIVE_BITS_DIRECTORY

    def folder(self, name: str) -> Path:
        return self.directory / name

    def part_path(self, name: str, number: int) -> Path:
        return self.folder(name) / f"part-{number:05d}.npz"

    def has_part(self, name: str, number: int) -> bool:
        return self.part_path(name, number).exists()

    def save_part(
        self, name: str, number: int, first_row: int, counts: np.ndarray, offsets: np.ndarray, bits: np.ndarray
    ) -> Path:
        """Write one part whole: to a temporary file, then renamed."""
        if len(offsets) != len(counts) + 1 or int(offsets[-1]) != len(bits):
            raise ValueError("a part's offsets do not fit its counts and bits")
        path = self.part_path(name, number)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f".{path.stem}.unfinished.npz")
        np.savez(
            staging,
            first_row=np.asarray([first_row], dtype=np.int64),
            counts=counts.astype(np.int16, copy=False),
            offsets=offsets.astype(np.int64, copy=False),
            bits=bits.astype(np.uint16, copy=False),
        )
        os.replace(staging, path)
        return path

    def load_part(self, name: str, number: int) -> dict[str, np.ndarray]:
        with np.load(self.part_path(name, number), allow_pickle=False) as arrays:
            return {key: arrays[key] for key in PART_ARRAYS}

    def has_manifest(self, name: str) -> bool:
        return (self.folder(name) / MANIFEST_FILE).exists()

    def save_manifest(self, name: str, manifest: dict) -> Path:
        path = self.folder(name) / MANIFEST_FILE
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        return path

    def manifest(self, name: str) -> dict:
        path = self.folder(name) / MANIFEST_FILE
        if not path.exists():
            raise FileNotFoundError(f"{self.folder(name)} has no {MANIFEST_FILE}: the bits are unfinished")
        return json.loads(path.read_text())

    def load(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every row's count, offsets and bits, the parts joined in row order (about 5 GB for 47.7 million rows)."""
        manifest = self.manifest(name)
        parts = [self.load_part(name, part["number"]) for part in manifest["parts"]]
        counts = np.concatenate([part["counts"] for part in parts])
        bits = np.concatenate([part["bits"] for part in parts])
        offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        position, base = 0, 0
        for part in parts:
            rows = len(part["counts"])
            offsets[position + 1 : position + rows + 1] = part["offsets"][1:] + base
            position, base = position + rows, base + int(part["offsets"][-1])
        return counts, offsets, bits

    def has_joined(self, name: str) -> bool:
        return all((self.folder(name) / JOINED_DIRECTORY / f"{array}.npy").exists() for array in JOINED_ARRAYS)

    def join(self, name: str) -> Path:
        """Join the finished parts into the flat arrays of `joined/`, a part at a time into memory-mapped files (the
        pages written are the files', not held memory); each file written to a temporary name and
        renamed, `bits` last, so a folder with it is whole."""
        manifest = self.manifest(name)
        rows, bit_count = manifest["rows"], manifest["bits"]
        folder = self.folder(name) / JOINED_DIRECTORY
        folder.mkdir(parents=True, exist_ok=True)
        staging = {array: folder / f".{array}.unfinished.npy" for array in JOINED_ARRAYS}
        counts = np.lib.format.open_memmap(staging["counts"], mode="w+", dtype=np.int16, shape=(rows,))
        offsets = np.lib.format.open_memmap(staging["offsets"], mode="w+", dtype=np.int64, shape=(rows + 1,))
        bits = np.lib.format.open_memmap(staging["bits"], mode="w+", dtype=np.uint16, shape=(bit_count,))
        offsets[0] = 0
        position, base = 0, 0
        for described in manifest["parts"]:
            part = self.load_part(name, described["number"])
            part_rows, part_bits = len(part["counts"]), int(part["offsets"][-1])
            counts[position : position + part_rows] = part["counts"]
            offsets[position + 1 : position + part_rows + 1] = part["offsets"][1:] + base
            bits[base : base + part_bits] = part["bits"]
            position, base = position + part_rows, base + part_bits
        if position != rows or base != bit_count:
            raise ValueError(
                f"the parts of {name} hold {position} rows and {base} bits, the manifest {rows} and {bit_count}"
            )
        for array in (counts, offsets, bits):
            array.flush()
        del counts, offsets, bits
        for array in JOINED_ARRAYS:
            os.replace(staging[array], folder / f"{array}.npy")
        return folder

    def window(self, name: str, first: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rows `first` to `end` (exclusive) of the joined arrays, memory-mapped: their counts, their offsets from 0
        and their bits. Example: a molecule's mass window is rows 1,200,000 to 1,203,400 of the sorted table."""
        folder = self.folder(name) / JOINED_DIRECTORY
        counts = np.load(folder / "counts.npy", mmap_mode="r", allow_pickle=False)
        offsets = np.load(folder / "offsets.npy", mmap_mode="r", allow_pickle=False)
        bits = np.load(folder / "bits.npy", mmap_mode="r", allow_pickle=False)
        row_offsets = np.asarray(offsets[first : end + 1], dtype=np.int64)
        return (
            np.asarray(counts[first:end]),
            row_offsets - row_offsets[0],
            np.asarray(bits[row_offsets[0] : row_offsets[-1]]),
        )

    def rows(self, name: str, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The joined bits of `rows` (any rows, in the order given), memory-mapped: compressed rows (starts from 0,
        one more than the rows; the set bits). A row RDKit could not read (a count of -1) has none."""
        folder = self.folder(name) / JOINED_DIRECTORY
        counts = np.load(folder / "counts.npy", mmap_mode="r", allow_pickle=False)
        offsets = np.load(folder / "offsets.npy", mmap_mode="r", allow_pickle=False)
        bits = np.load(folder / "bits.npy", mmap_mode="r", allow_pickle=False)
        rows = np.asarray(rows, dtype=np.int64)
        lengths = np.maximum(np.asarray(counts[rows], dtype=np.int64), 0)
        starts = np.zeros(len(rows) + 1, dtype=np.int64)
        np.cumsum(lengths, out=starts[1:])
        found = []
        # A million rows at a time, so that the index arrays stay small beside the bits.
        for first in range(0, len(rows), 1_000_000):
            chosen, chosen_lengths = rows[first : first + 1_000_000], lengths[first : first + 1_000_000]
            firsts = np.asarray(offsets[chosen], dtype=np.int64)
            local = np.zeros(len(chosen) + 1, dtype=np.int64)
            np.cumsum(chosen_lengths, out=local[1:])
            within = np.arange(int(local[-1]), dtype=np.int64) - np.repeat(local[:-1], chosen_lengths)
            found.append(np.asarray(bits[np.repeat(firsts, chosen_lengths) + within]))
        return starts, np.concatenate(found) if found else np.zeros(0, dtype=np.uint16)
