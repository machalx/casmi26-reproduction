
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.content_hash import file_sha256
from src.fingerprint.synthetic_pairs import SyntheticPairs

SYNTHETIC_DIRECTORY = Path("fingerprint") / "synthetic"
SAMPLE_FILE = "sample.parquet"
SAMPLE_DESCRIPTION = "sample.json"
PAIRS_DIRECTORY = "pairs"
PAIRS_DESCRIPTION = "pairs.json"
KEYS_FILE = "keys.parquet"
ARRAYS = ("mzs", "roots", "precursor_mzs", "bit_starts", "bit_indices")
CONTENT_HASH_KEY = "sha256"


class SyntheticPairsRepository:
    """Saves and loads synthetic samples and pairs by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / SYNTHETIC_DIRECTORY

    def sample_path(self, name: str) -> Path:
        return self.directory / name / SAMPLE_FILE

    def has_sample(self, name: str) -> bool:
        return (self.directory / name / SAMPLE_DESCRIPTION).exists()

    def save_sample(self, name: str, sample: pd.DataFrame, about: dict) -> Path:
        """Write the sample `name`; refused when one exists. The description goes last."""
        if self.has_sample(name):
            raise ValueError(f"the synthetic sample {name!r} exists in {self.directory}: a sample is written once")
        directory = self.directory / name
        directory.mkdir(parents=True, exist_ok=True)
        sample.to_parquet(directory / SAMPLE_FILE, index=False)
        described = {**about, CONTENT_HASH_KEY: file_sha256(directory / SAMPLE_FILE)}
        (directory / SAMPLE_DESCRIPTION).write_text(json.dumps(described, indent=2) + "\n", encoding="utf-8")
        return directory

    def load_sample(self, name: str, columns: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
        if not self.has_sample(name):
            raise FileNotFoundError(f"no synthetic sample {name!r} in {self.directory}: run synthetic-sample first")
        about = json.loads((self.directory / name / SAMPLE_DESCRIPTION).read_text(encoding="utf-8"))
        if file_sha256(self.sample_path(name)) != about[CONTENT_HASH_KEY]:
            raise ValueError(f"the synthetic sample {name!r} changed since it was written")
        return pd.read_parquet(self.sample_path(name), columns=columns), about

    def has_pairs(self, name: str) -> bool:
        return (self.directory / name / PAIRS_DESCRIPTION).exists()

    def save_pairs(self, name: str, pairs: SyntheticPairs, about: dict) -> Path:
        """Write the pairs `name`; refused when they exist. The description, with the content hash, goes last."""
        if self.has_pairs(name):
            raise ValueError(f"the synthetic pairs {name!r} exist in {self.directory}: pairs are written once")
        directory = self.directory / name / PAIRS_DIRECTORY
        directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"inchikey14": pairs.keys.astype(str)}).to_parquet(directory / KEYS_FILE, index=False)
        for array in ARRAYS:
            np.save(directory / f"{array}.npy", np.ascontiguousarray(getattr(pairs, array)), allow_pickle=False)
        hashes = {file: file_sha256(directory / file) for file in _files()}
        described = {
            **about,
            "adducts": list(pairs.adducts),
            "condition_weights": np.asarray(pairs.condition_weights).tolist(),
            "structures": len(pairs),
            "files": hashes,
            CONTENT_HASH_KEY: _content_hash(hashes),
        }
        (self.directory / name / PAIRS_DESCRIPTION).write_text(json.dumps(described, indent=2) + "\n", encoding="utf-8")
        return directory

    def load_pairs(self, name: str) -> SyntheticPairs:
        """The pairs `name`, their arrays read whole. Refused when a file is not the one written."""
        if not self.has_pairs(name):
            raise FileNotFoundError(f"no synthetic pairs {name!r} in {self.directory}: run synthetic-pairs first")
        about = self.pairs_description(name)
        directory = self.directory / name / PAIRS_DIRECTORY
        for file, digest in about["files"].items():
            if file_sha256(directory / file) != digest:
                raise ValueError(f"the synthetic pairs {name!r} changed since they were written ({file})")
        arrays = {array: np.load(directory / f"{array}.npy", allow_pickle=False) for array in ARRAYS}
        return SyntheticPairs(
            keys=pd.read_parquet(directory / KEYS_FILE)["inchikey14"].to_numpy(dtype=object),
            adducts=tuple(about["adducts"]),
            condition_weights=np.asarray(about["condition_weights"], dtype=np.float64),
            content_hash=about[CONTENT_HASH_KEY],
            **arrays,
        )

    def pairs_description(self, name: str) -> dict:
        return json.loads((self.directory / name / PAIRS_DESCRIPTION).read_text(encoding="utf-8"))


def _files() -> list[str]:
    return [KEYS_FILE, *(f"{array}.npy" for array in ARRAYS)]


def _content_hash(hashes: dict[str, str]) -> str:
    """One SHA-256 over the files' own, in a fixed order."""
    digest = hashlib.sha256()
    for file in _files():
        digest.update(hashes[file].encode("ascii"))
    return digest.hexdigest()
