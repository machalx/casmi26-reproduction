
import csv
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.content_hash import file_sha256
from src.evaluation.parity_set import TEST_COLUMNS, ParitySet
from src.evaluation.submission import CANDIDATE_SEPARATOR, MOLECULE_ID, SMILES

DATASET_DIR = "dataset"
TEST_FILE = "parity_test.parquet"
SAMPLE_FILE = "parity_sample_submission.csv"
MANIFEST_FILE = "parity_manifest.json"
TRUTH_FILE = "truth.csv"
COUNTS_FILE = "counts.json"
# The sample's answer for every molecule, as the competition's sample writes it.
SAMPLE_ANSWER = CANDIDATE_SEPARATOR.join(["CCO"] * 25)
BUILD_VERSION = 1
TEST_SCHEMA = pa.schema(
    [
        ("molecule_id", pa.large_string()),
        ("spectrum_id", pa.large_string()),
        ("ms2_mzs", pa.list_(pa.float64())),
        ("ms2_normalized_intensities", pa.list_(pa.float64())),
        ("base_peak_intensity", pa.float64()),
        ("adduct", pa.large_string()),
        ("ionization_mode", pa.large_string()),
        ("instrument_type", pa.large_string()),
        ("precursor_mz", pa.float64()),
        ("collision_energy_orig", pa.large_string()),
        ("collision_energy_ev", pa.list_(pa.float64())),
        ("collision_energy_orig_units", pa.large_string()),
    ]
)


class ParitySetRepository:
    """Saves a parity set into `folder` once, and reads its truth back."""

    def __init__(self, folder: Path):
        self.folder = folder

    @property
    def dataset_dir(self) -> Path:
        return self.folder / DATASET_DIR

    @property
    def truth_path(self) -> Path:
        return self.folder / TRUTH_FILE

    def save(self, parity_set: ParitySet, seed: int) -> dict:
        """Write the parity set; refuse a folder that exists, since a built file a run reads is never rewritten.
        Returns the manifest."""
        if self.folder.exists():
            raise FileExistsError(f"{self.folder} exists; a parity set is written once, give a new folder")
        self.dataset_dir.mkdir(parents=True)
        spectra = parity_set.spectra[TEST_COLUMNS]
        pq.write_table(
            pa.Table.from_pandas(spectra, schema=TEST_SCHEMA, preserve_index=False), self.dataset_dir / TEST_FILE
        )
        molecules = list(dict.fromkeys(spectra[MOLECULE_ID]))
        with (self.dataset_dir / SAMPLE_FILE).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow([MOLECULE_ID, SMILES])
            writer.writerows([molecule, SAMPLE_ANSWER] for molecule in molecules)
        manifest = {
            "build_version": BUILD_VERSION,
            "seed": seed,
            "molecules": len(molecules),
            "spectra": len(spectra),
            "test_sha256": file_sha256(self.dataset_dir / TEST_FILE),
        }
        (self.dataset_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        parity_set.truth.to_csv(self.truth_path, index=False)
        (self.folder / COUNTS_FILE).write_text(json.dumps(parity_set.counts, indent=2) + "\n", encoding="utf-8")
        return manifest

    def truth(self) -> pd.DataFrame:
        """The molecules' true structures, as saved."""
        return read_truth(self.truth_path)


def read_truth(path: Path) -> pd.DataFrame:
    """A parity set's truth file: molecule id, SMILES and library at least, ids as text."""
    return pd.read_csv(path, dtype={MOLECULE_ID: str, SMILES: str, "library": str})
