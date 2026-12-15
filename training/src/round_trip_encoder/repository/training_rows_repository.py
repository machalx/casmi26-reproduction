
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.content_hash import file_sha256
from src.round_trip_encoder.datamodels import (
    DerivativeRows,
    TrainingRows,
    TrainingRowsExtension,
    TrainingRowsManifest,
    TrainingRowsTwoBonds,
)
from src.round_trip_encoder.derivative_rows import joined_rows

TRAINING_ROWS_DIRECTORY = Path("round_trip_encoder") / "rows"
CATALOGUE_FILE = "catalogue.parquet"
ARRAYS_FILE = "arrays.npz"
MANIFEST_FILE = "manifest.json"
EXTENSION_FILE = "extension.npz"
CATALOGUE_COLUMNS = ["inchikey14", "smiles", "role", "formula_id", "connectivity_key", "exact_mass"]
ARRAY_NAMES = (
    "bit_starts",
    "bit_indices",
    "formula_texts",
    "formula_counts",
    "formula_masses",
    "formula_candidates",
    "true_ids",
    "near_wrong",
    "formula_wrong",
    "mass_wrong",
    "tuning_ids",
    "tuning_rivals",
    "structure_only_ids",
    "panel_ids",
    "panel_starts",
    "panel_products",
)
EXTENSION_ARRAY_NAMES = ("fragment_starts", "fragment_masses", "tuning_rivals_without_spectra")
# The two-bond fragments (`round-trip-encoder rows-two-bonds`).
TWO_BONDS_FILE = "two-bonds.npz"
TWO_BOND_ARRAY_NAMES = ("two_bond_starts", "two_bond_masses")
# Part 2's rows (`round-trip-encoder rows-derivatives`): `derivatives.parquet` (a row each) and `derivatives.npz`.
DERIVATIVES_TABLE_FILE = "derivatives.parquet"
DERIVATIVES_FILE = "derivatives.npz"
DERIVATIVES_COLUMNS = ["derivative_row", "inchikey14", "smiles", "connectivity_key", "kind"]
DERIVATIVE_ARRAY_NAMES = (
    "bit_starts",
    "bit_indices",
    "fragment_starts",
    "fragment_masses",
    "formula_ids",
    "added_formula_texts",
    "added_formula_counts",
    "added_formula_masses",
    "added_formula_candidates",
    "formula_rows",
    "formula_row_bands",
    "mass_rows",
    "mass_row_bands",
    "near_bands",
    "formula_bands",
    "mass_bands",
    "structure_only_rows",
    "product_positive",
)


class TrainingRowsRepository:
    """Saves and loads training rows by name, in `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / TRAINING_ROWS_DIRECTORY

    def folder(self, name: str) -> Path:
        return self.directory / name

    def exists(self, name: str) -> bool:
        return (self.folder(name) / MANIFEST_FILE).exists()

    def unfinished_step(self, name: str, step: str) -> Path:
        """Where a long step's result is kept while NAME is built (`NAME.unfinished-STEP.npz`, beside the folders):
        a build started again reads it instead of computing it again, and removes it once NAME is saved. Example: the
        scorer's keys of `rows-derivatives`'s 2.4 million chosen rows, about an hour of work."""
        return self.directory / f"{name}.unfinished-{step}.npz"

    def save(self, name: str, rows: TrainingRows, manifest: TrainingRowsManifest) -> Path:
        if self.exists(name):
            raise ValueError(f"the training rows {name!r} exist: they are written once")
        folder = self.folder(name)
        folder.mkdir(parents=True, exist_ok=True)
        rows.catalogue[CATALOGUE_COLUMNS].to_parquet(folder / CATALOGUE_FILE, index=False)
        arrays = {array: getattr(rows, array) for array in ARRAY_NAMES}
        arrays["formula_texts"] = np.asarray(arrays["formula_texts"], dtype=str)
        np.savez(folder / ARRAYS_FILE, **arrays)
        described = {
            **manifest.model_dump(mode="json"),
            "sha256": {file: file_sha256(folder / file) for file in (CATALOGUE_FILE, ARRAYS_FILE)},
        }
        (folder / MANIFEST_FILE).write_text(json.dumps(described, indent=2) + "\n")
        return folder

    def manifest(self, name: str) -> dict:
        if not self.exists(name):
            raise FileNotFoundError(f"no training rows {name!r} in {self.directory}: run round-trip-encoder rows")
        return json.loads((self.folder(name) / MANIFEST_FILE).read_text())

    def content_hash(self, name: str) -> str:
        """One hash of the rows: their catalogue's and arrays' hashes, as the manifest keeps them, and the extension's
        for extended rows."""
        hashes = self.manifest(name)["sha256"]
        found = f"{hashes[CATALOGUE_FILE]}:{hashes[ARRAYS_FILE]}"
        found = f"{found}:{hashes[EXTENSION_FILE]}" if EXTENSION_FILE in hashes else found
        found = f"{found}:{hashes[TWO_BONDS_FILE]}" if TWO_BONDS_FILE in hashes else found
        return f"{found}:{hashes[DERIVATIVES_FILE]}" if DERIVATIVES_FILE in hashes else found

    def verify(self, name: str) -> dict:
        """The rows' manifest, once every file's SHA-256 is found equal to the manifest's: refused otherwise."""
        manifest = self.manifest(name)
        folder = self.folder(name)
        for file, expected in manifest["sha256"].items():
            if file_sha256(folder / file) != expected:
                raise ValueError(f"the training rows {name!r}'s {file} changed since they were written")
        return manifest

    def load(self, name: str) -> TrainingRows:
        manifest = self.verify(name)
        folder = self.folder(name)
        with np.load(folder / ARRAYS_FILE, allow_pickle=False) as arrays:
            found = {array: arrays[array] for array in ARRAY_NAMES}
        if EXTENSION_FILE in manifest["sha256"]:
            with np.load(folder / EXTENSION_FILE, allow_pickle=False) as arrays:
                found.update({array: arrays[array] for array in EXTENSION_ARRAY_NAMES})
        if TWO_BONDS_FILE in manifest["sha256"]:
            with np.load(folder / TWO_BONDS_FILE, allow_pickle=False) as arrays:
                found.update({array: arrays[array] for array in TWO_BOND_ARRAY_NAMES})
        rows = TrainingRows(catalogue=pd.read_parquet(folder / CATALOGUE_FILE), manifest=manifest, **found)
        if DERIVATIVES_FILE in manifest["sha256"]:
            return joined_rows(rows, self.derivatives(name))
        return rows

    def derivatives(self, name: str) -> DerivativeRows:
        """Part 2's rows of `name`, as stored (not joined)."""
        folder = self.folder(name)
        with np.load(folder / DERIVATIVES_FILE, allow_pickle=False) as arrays:
            found = {array: arrays[array] for array in DERIVATIVE_ARRAY_NAMES}
        return DerivativeRows(table=pd.read_parquet(folder / DERIVATIVES_TABLE_FILE), **found)

    def add_derivatives(self, source: str, name: str, derivatives: DerivativeRows, described: dict) -> Path:
        """A copy of the extended rows `source` as `name` with part 2's rows beside them (`derivatives.parquet`,
        `derivatives.npz`) and every old file byte for byte (their SHA-256 checked equal to `source`'s manifest), so
        that the draws of `source`'s lists stay the control's. `described` (counts, inputs) goes into the manifest as
        `derivatives`. Refused when `source` is not extended, holds rows already, changed, or `name` exists."""
        if self.exists(name):
            raise ValueError(f"the training rows {name!r} exist: they are written once")
        manifest = self.verify(source)
        if EXTENSION_FILE not in manifest["sha256"] or DERIVATIVES_FILE in manifest["sha256"]:
            raise ValueError(f"part 2's rows extend rows with fragments and without rows: not {source!r}")
        folder = self.folder(name)
        folder.mkdir(parents=True, exist_ok=True)
        for file in (CATALOGUE_FILE, ARRAYS_FILE, EXTENSION_FILE):
            shutil.copyfile(self.folder(source) / file, folder / file)
            if file_sha256(folder / file) != manifest["sha256"][file]:
                raise ValueError(f"the copy of {source!r}'s {file} differs from it")
        derivatives.table[DERIVATIVES_COLUMNS].to_parquet(folder / DERIVATIVES_TABLE_FILE, index=False)
        arrays = {array: getattr(derivatives, array) for array in DERIVATIVE_ARRAY_NAMES}
        arrays["added_formula_texts"] = np.asarray(arrays["added_formula_texts"], dtype=str)
        np.savez(folder / DERIVATIVES_FILE, **arrays)
        written = {
            **{key: value for key, value in manifest.items() if key != "sha256"},
            "name": name,
            "with_rows": {"rows": source, "sha256": manifest["sha256"]},
            "derivatives": described,
            "sha256": {
                **manifest["sha256"],
                DERIVATIVES_TABLE_FILE: file_sha256(folder / DERIVATIVES_TABLE_FILE),
                DERIVATIVES_FILE: file_sha256(folder / DERIVATIVES_FILE),
            },
        }
        (folder / MANIFEST_FILE).write_text(json.dumps(written, indent=2) + "\n")
        return folder

    def add_two_bonds(
        self, source: str, name: str, arrays: dict[str, np.ndarray], two_bonds: TrainingRowsTwoBonds
    ) -> Path:
        """A copy of the extended rows `source` as `name` with `arrays` (`TWO_BOND_ARRAY_NAMES`: each catalogue
        structure's two-bond masses) beside them and every old file byte for byte (their SHA-256 checked equal to
        `source`'s manifest), so that the draws stay `source`'s. Refused when `source` is not extended, holds part 2's
        rows or two-bond fragments already, changed, when the arrays do not fit its catalogue, or `name` exists."""
        if self.exists(name):
            raise ValueError(f"the training rows {name!r} exist: they are written once")
        if set(arrays) != set(TWO_BOND_ARRAY_NAMES):
            raise ValueError(f"two-bond fragments are exactly {TWO_BOND_ARRAY_NAMES}, not {sorted(arrays)}")
        manifest = self.verify(source)
        hashes = manifest["sha256"]
        if EXTENSION_FILE not in hashes or DERIVATIVES_FILE in hashes or TWO_BONDS_FILE in hashes:
            raise ValueError(f"two-bond fragments go beside extended rows without part 2's rows: not {source!r}")
        starts, masses = np.asarray(arrays["two_bond_starts"]), np.asarray(arrays["two_bond_masses"])
        structures = int(manifest["extension"]["structures"])
        if len(starts) != structures + 1 or int(starts[0]) != 0 or int(starts[-1]) != len(masses):
            raise ValueError(f"the two-bond fragments do not fit {source!r}'s {structures} catalogue structures")
        folder = self.folder(name)
        folder.mkdir(parents=True, exist_ok=True)
        for file in (CATALOGUE_FILE, ARRAYS_FILE, EXTENSION_FILE):
            shutil.copyfile(self.folder(source) / file, folder / file)
            if file_sha256(folder / file) != hashes[file]:
                raise ValueError(f"the copy of {source!r}'s {file} differs from it")
        np.savez(
            folder / TWO_BONDS_FILE,
            two_bond_starts=starts.astype(np.int64, copy=False),
            two_bond_masses=masses.astype(np.uint32, copy=False),
        )
        written = {
            **{key: value for key, value in manifest.items() if key != "sha256"},
            "name": name,
            "two_bonds_of": {"rows": source, "sha256": hashes},
            "two_bonds": two_bonds.model_dump(mode="json"),
            "sha256": {**hashes, TWO_BONDS_FILE: file_sha256(folder / TWO_BONDS_FILE)},
        }
        (folder / MANIFEST_FILE).write_text(json.dumps(written, indent=2) + "\n")
        return folder

    def load_catalogue(self, name: str) -> pd.DataFrame:
        """The rows' catalogue alone (`CATALOGUE_COLUMNS`), once its SHA-256 is found equal to the manifest's: what a
        leak check reads, without the arrays."""
        expected = self.manifest(name)["sha256"][CATALOGUE_FILE]
        path = self.folder(name) / CATALOGUE_FILE
        if file_sha256(path) != expected:
            raise ValueError(f"the training rows {name!r}'s {CATALOGUE_FILE} changed since they were written")
        return pd.read_parquet(path)

    def extend(self, source: str, name: str, arrays: dict[str, np.ndarray], extension: TrainingRowsExtension) -> Path:
        """A copy of the rows `source` as `name`, with `arrays` (`EXTENSION_ARRAY_NAMES`) added and every old array
        unchanged: the two files are copied byte for byte and their copies' SHA-256 checked equal to `source`'s
        manifest. Refused when `source` changed since it was written, is extended already, or `name` exists."""
        if self.exists(name):
            raise ValueError(f"the training rows {name!r} exist: they are written once")
        if set(arrays) != set(EXTENSION_ARRAY_NAMES):
            raise ValueError(f"an extension holds exactly {EXTENSION_ARRAY_NAMES}, not {sorted(arrays)}")
        manifest = self.verify(source)
        if EXTENSION_FILE in manifest["sha256"]:
            raise ValueError(f"the training rows {source!r} are extended already: extend the rows they extend")
        folder = self.folder(name)
        folder.mkdir(parents=True, exist_ok=True)
        for file in (CATALOGUE_FILE, ARRAYS_FILE):
            shutil.copyfile(self.folder(source) / file, folder / file)
            if file_sha256(folder / file) != manifest["sha256"][file]:
                raise ValueError(f"the copy of {source!r}'s {file} differs from it")
        np.savez(folder / EXTENSION_FILE, **arrays)
        described = {
            **{key: value for key, value in manifest.items() if key != "sha256"},
            "name": name,
            "extends": {"rows": source, "sha256": manifest["sha256"]},
            "extension": extension.model_dump(mode="json"),
            "sha256": {
                **manifest["sha256"],
                EXTENSION_FILE: file_sha256(folder / EXTENSION_FILE),
            },
        }
        (folder / MANIFEST_FILE).write_text(json.dumps(described, indent=2) + "\n")
        return folder
