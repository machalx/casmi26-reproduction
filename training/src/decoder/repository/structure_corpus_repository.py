
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.content_hash import file_sha256
from src.decoder.datamodels import CorpusBits, StructureArrays
from src.decoder.repository.structure_decoder_repository import EVERYTHING_KEY

CORPORA_DIRECTORY = Path("decoder") / "corpora"
STRUCTURES_FILE = "structures.parquet"
STRUCTURE_KEY = "inchikey14"
SMILES = "normalized_smiles"
SUMMARY_FILE = "summary.json"
NUMBERS = "numbers"
HEAVY_ATOMS = "heavy_atoms"
HYDROGENS = "hydrogens"
VOCABULARY = "vocabulary"
GROUPS = "groups"
BITS_DIRECTORY = "bits"
BITS_FILE = "bits.npy"
BIT_COUNTS_FILE = "bit_counts.npy"
FORMULA_CODES_FILE = "formula_codes.npy"
FORMULAS_FILE = "formulas.json"
BITS_ABOUT_FILE = "about.json"


class StructureCorpusRepository:
    """Saves and loads structure corpora by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / CORPORA_DIRECTORY

    def exists(self, name: str) -> bool:
        return (self.directory / name / SUMMARY_FILE).exists()

    def save(self, name: str, structures: pa.Table, summary: dict) -> Path:
        """Write the corpus `name`: `structures` with the columns of the module's description, `summary` with its
        vocabulary and groups. Refuses a corpus that exists. Returns its directory."""
        directory = self.directory / name
        if directory.exists():
            raise FileExistsError(f"a structure corpus {name!r} exists at {directory}")
        directory.mkdir(parents=True)
        pq.write_table(structures, directory / STRUCTURES_FILE)
        (directory / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return directory

    def structures_path(self, name: str) -> Path:
        """The corpus' table of structures: key, SMILES, group, table, token numbers, heavy atoms, hydrogens."""
        return self.directory / name / STRUCTURES_FILE

    def batches_of_smiles_and_numbers(
        self, name: str, batch_size: int = 100_000
    ) -> Iterator[tuple[list[str], list[list[int]]]]:
        """Each structure's SMILES and token numbers (the start and the end included), in the corpus' order, a batch of
        `batch_size` structures at a time: so that a reader of all 6.7 million holds one batch in memory at once
        (`decoder connections` of a corpus this size)."""
        corpus_file = pq.ParquetFile(self.structures_path(name))
        for batch in corpus_file.iter_batches(batch_size=batch_size, columns=[SMILES, NUMBERS]):
            yield batch.column(SMILES).to_pylist(), batch.column(NUMBERS).to_pylist()

    def keys(self, name: str) -> np.ndarray:
        """Each structure's key (`inchikey14`), in the corpus' order: the row of `arrays` is its place here."""
        return pq.read_table(self.structures_path(name), columns=[STRUCTURE_KEY]).column(STRUCTURE_KEY).to_numpy()

    def smiles(self, name: str) -> list[str]:
        return pq.read_table(self.structures_path(name), columns=[SMILES]).column(SMILES).to_pylist()

    def summary(self, name: str) -> dict:
        path = self.directory / name / SUMMARY_FILE
        if not path.exists():
            raise FileNotFoundError(f"no structure corpus {name!r} in {self.directory}: run decoder corpus first")
        return json.loads(path.read_text(encoding="utf-8"))

    def formulas(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        table = pq.read_table(self.structures_path(name), columns=[HEAVY_ATOMS, HYDROGENS])
        hydrogens = table.column(HYDROGENS).to_numpy().astype(np.int64)
        heavy = table.column(HEAVY_ATOMS).combine_chunks().flatten().to_numpy().astype(np.int64)
        return heavy.reshape(len(hydrogens), -1), hydrogens

    def trained_on_everything(self, name: str) -> bool:
        """Whether nothing was left out of the corpus `name` (`decoder corpus --everything`)."""
        return bool(self.summary(name).get(EVERYTHING_KEY))

    def arrays(self, name: str, max_tokens: int) -> StructureArrays:
        """The corpus `name` as the arrays phase A draws from: token numbers padded to `max_tokens` + 2, heavy
        atoms, hydrogens, and each structure's group as its place in the summary's groups."""
        summary = self.summary(name)
        columns = [NUMBERS, HEAVY_ATOMS, HYDROGENS, "group"]
        table = pq.read_table(self.directory / name / STRUCTURES_FILE, columns=columns)
        numbers = table.column(NUMBERS).combine_chunks()
        offsets = numbers.offsets.to_numpy()
        flat = numbers.flatten().to_numpy().astype(np.int16)
        lengths = np.diff(offsets)
        tokens = np.zeros((len(lengths), max_tokens + 2), dtype=np.int16)
        places = np.arange(max_tokens + 2)
        mask = places[None, :] < lengths[:, None]
        tokens[mask] = flat
        heavy = table.column(HEAVY_ATOMS).combine_chunks()
        heavy_atoms = heavy.flatten().to_numpy().astype(np.int16).reshape(len(lengths), -1)
        group_names = summary[GROUPS]
        group_codes = pd.Categorical(table.column("group").to_pandas(), categories=group_names).codes
        return StructureArrays(
            tokens=tokens,
            heavy_atoms=heavy_atoms,
            hydrogens=table.column(HYDROGENS).to_numpy().astype(np.int16),
            groups=np.asarray(group_codes, dtype=np.int8),
        )

    def bits_exist(self, name: str) -> bool:
        return (self.directory / name / BITS_DIRECTORY / BITS_ABOUT_FILE).exists()

    def save_bits(self, name: str, corpus_bits: CorpusBits) -> Path:
        directory = self.directory / name / BITS_DIRECTORY
        directory.mkdir(parents=True, exist_ok=True)
        (directory / BITS_ABOUT_FILE).unlink(missing_ok=True)
        np.save(directory / BITS_FILE, corpus_bits.bits)
        np.save(directory / BIT_COUNTS_FILE, corpus_bits.counts)
        np.save(directory / FORMULA_CODES_FILE, corpus_bits.formula_codes)
        (directory / FORMULAS_FILE).write_text(json.dumps(list(corpus_bits.formulas)) + "\n", encoding="utf-8")
        about = {
            "radius": corpus_bits.radius,
            "size": corpus_bits.size,
            "places": int(corpus_bits.bits.shape[1]),
            "structures": len(corpus_bits.bits),
            "bits_sha256": file_sha256(directory / BITS_FILE),
        }
        (directory / BITS_ABOUT_FILE).write_text(json.dumps(about, indent=2) + "\n", encoding="utf-8")
        return directory

    def bits_about(self, name: str) -> dict:
        """The fingerprint of the corpus `name`'s bits, their places, the structures and the hash of `bits.npy`.
        Raises FileNotFoundError when they were not built."""
        path = self.directory / name / BITS_DIRECTORY / BITS_ABOUT_FILE
        if not path.exists():
            raise FileNotFoundError(f"no bits of the structure corpus {name!r}: run decoder corpus-bits {name}")
        return json.loads(path.read_text(encoding="utf-8"))

    def bits(self, name: str) -> CorpusBits:
        """The corpus `name`'s bits and formulas; the arrays are mapped from disk, not read into memory."""
        about = self.bits_about(name)
        directory = self.directory / name / BITS_DIRECTORY
        return CorpusBits(
            bits=np.load(directory / BITS_FILE, mmap_mode="r"),
            counts=np.load(directory / BIT_COUNTS_FILE, mmap_mode="r"),
            formula_codes=np.load(directory / FORMULA_CODES_FILE, mmap_mode="r"),
            formulas=tuple(json.loads((directory / FORMULAS_FILE).read_text(encoding="utf-8"))),
            radius=about["radius"],
            size=about["size"],
        )
