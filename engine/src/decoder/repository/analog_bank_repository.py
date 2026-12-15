
import json
from pathlib import Path

import numpy as np

from src.common.content_hash import file_sha256
from src.decoder.analog_bank import AnalogBankData
from src.decoder.repository.structure_decoder_repository import EVERYTHING_KEY

ANALOG_BANKS_DIRECTORY = Path("decoder") / "analog-banks"
MANIFEST_FILE = "manifest.json"
SPECTRUM_VECTORS_FILE = "spectrum_vectors.npy"
SPECTRUM_STRUCTURE_FILE = "spectrum_structure.npy"
STRUCTURE_KEYS_FILE = "structure_keys.npy"
CONNECTIVITY_KEYS_FILE = "connectivity_keys.npy"
STRUCTURE_SMILES_FILE = "structure_smiles.npy"
EXACT_MASSES_FILE = "exact_masses.npy"
MORGAN_PACKED_FILE = "morgan_packed.npy"
GRAPH_VECTORS_FILE = "graph_vectors.npy"
HEAVY_ATOMS_FILE = "heavy_atoms.npy"
HYDROGENS_FILE = "hydrogens.npy"
CATALOG_VECTORS_FILE = "catalog_vectors.npy"
CATALOG_STRUCTURE_KEYS_FILE = "catalog_structure_keys.npy"
CATALOG_CONNECTIVITY_KEYS_FILE = "catalog_connectivity_keys.npy"
CATALOG_SMILES_FILE = "catalog_smiles.npy"
CATALOG_EXACT_MASSES_FILE = "catalog_exact_masses.npy"
CATALOG_HEAVY_ATOMS_FILE = "catalog_heavy_atoms.npy"
CATALOG_HYDROGENS_FILE = "catalog_hydrogens.npy"
CATALOG_MORGAN_PACKED_FILE = "catalog_morgan_packed.npy"
CATALOG_GRAPH_VECTORS_FILE = "catalog_graph_vectors.npy"

# Core Path-1 files required in every analog bank (full or serving-slimmed).
REQUIRED_FILES = (
    MANIFEST_FILE,
    SPECTRUM_VECTORS_FILE,
    SPECTRUM_STRUCTURE_FILE,
    STRUCTURE_KEYS_FILE,
    CONNECTIVITY_KEYS_FILE,
    EXACT_MASSES_FILE,
)
PATH1_OPTIONAL_FILES = (
    MORGAN_PACKED_FILE,
    GRAPH_VECTORS_FILE,
    HEAVY_ATOMS_FILE,
    HYDROGENS_FILE,
)
SMILES_FILES = (
    STRUCTURE_SMILES_FILE,
    CATALOG_SMILES_FILE,
)
CATALOG_FILES = (
    CATALOG_VECTORS_FILE,
    CATALOG_STRUCTURE_KEYS_FILE,
    CATALOG_CONNECTIVITY_KEYS_FILE,
    CATALOG_SMILES_FILE,
    CATALOG_EXACT_MASSES_FILE,
    CATALOG_HEAVY_ATOMS_FILE,
    CATALOG_HYDROGENS_FILE,
    CATALOG_MORGAN_PACKED_FILE,
    CATALOG_GRAPH_VECTORS_FILE,
)
OPTIONAL_FILES = (
    STRUCTURE_SMILES_FILE,
    *PATH1_OPTIONAL_FILES,
    *CATALOG_FILES,
)


def omitted_analog_bank_files(*, include_smiles: bool = True, include_catalog: bool = True) -> tuple[str, ...]:
    """Filenames omitted from an analog bank for serving/Kaggle bundling under `(include_smiles, include_catalog)`.

    Single source of truth shared by `AnalogBankRepository.files`, `ProfileFiles`, and `dataset_files.source_files`.
    """
    omitted: list[str] = []
    if not include_smiles:
        omitted.extend(SMILES_FILES)
    if not include_catalog:
        omitted.extend(CATALOG_FILES)
    return tuple(dict.fromkeys(omitted))


class AnalogBankRepository:
    """Saves, loads and hashes analog retrieval banks by name under `data_dir`."""

    def __init__(self, data_dir: Path):
        self.directory = data_dir / ANALOG_BANKS_DIRECTORY

    def folder(self, name: str) -> Path:
        return self.directory / name

    def exists(self, name: str) -> bool:
        return (self.folder(name) / MANIFEST_FILE).is_file()

    def manifest(self, name: str) -> dict:
        path = self.folder(name) / MANIFEST_FILE
        if not path.is_file():
            raise FileNotFoundError(f"no analog bank {name!r} at {self.folder(name)}")
        return json.loads(path.read_text(encoding="utf-8"))

    def trained_on_everything(self, name: str) -> bool:
        path = self.folder(name) / MANIFEST_FILE
        return path.is_file() and bool(json.loads(path.read_text(encoding="utf-8")).get(EVERYTHING_KEY))

    def files(self, name: str, *, include_smiles: bool = True, include_catalog: bool = True) -> list[Path]:
        directory = self.folder(name)
        omitted = frozenset(omitted_analog_bank_files(include_smiles=include_smiles, include_catalog=include_catalog))
        found = [directory / filename for filename in REQUIRED_FILES if filename not in omitted]
        for optional in OPTIONAL_FILES:
            if optional in omitted:
                continue
            path = directory / optional
            if path.is_file():
                found.append(path)
        return found

    def manifest_hash(self, name: str) -> str:
        return file_sha256(self.folder(name) / MANIFEST_FILE)

    def save(self, name: str, bank: AnalogBankData) -> Path:
        if bank.structure_smiles is None:
            raise ValueError("cannot save an analog bank loaded without structure_smiles (include_smiles=False)")
        directory = self.folder(name)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / SPECTRUM_VECTORS_FILE, bank.spectrum_vectors)
        np.save(directory / SPECTRUM_STRUCTURE_FILE, bank.spectrum_structure)
        np.save(directory / STRUCTURE_KEYS_FILE, bank.structure_keys)
        np.save(directory / CONNECTIVITY_KEYS_FILE, bank.connectivity_keys)
        np.save(directory / STRUCTURE_SMILES_FILE, bank.structure_smiles)
        np.save(directory / EXACT_MASSES_FILE, bank.exact_masses)
        optional_arrays = {
            HEAVY_ATOMS_FILE: bank.heavy_atoms,
            HYDROGENS_FILE: bank.hydrogens,
            MORGAN_PACKED_FILE: bank.morgan_packed,
            GRAPH_VECTORS_FILE: bank.graph_vectors,
            CATALOG_VECTORS_FILE: bank.catalog_vectors,
            CATALOG_STRUCTURE_KEYS_FILE: bank.catalog_structure_keys,
            CATALOG_CONNECTIVITY_KEYS_FILE: bank.catalog_connectivity_keys,
            CATALOG_SMILES_FILE: bank.catalog_smiles,
            CATALOG_EXACT_MASSES_FILE: bank.catalog_exact_masses,
            CATALOG_HEAVY_ATOMS_FILE: bank.catalog_heavy_atoms,
            CATALOG_HYDROGENS_FILE: bank.catalog_hydrogens,
            CATALOG_MORGAN_PACKED_FILE: bank.catalog_morgan_packed,
            CATALOG_GRAPH_VECTORS_FILE: bank.catalog_graph_vectors,
        }
        for filename, values in optional_arrays.items():
            if values is not None:
                np.save(directory / filename, values)
        hashes = {path.name: file_sha256(path) for path in self.files(name) if path.name != MANIFEST_FILE}
        manifest = {**bank.manifest, "files": hashes}
        (directory / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return directory

    def load(
        self,
        name: str,
        *,
        mmap: bool = True,
        include_smiles: bool = True,
        include_catalog: bool = True,
    ) -> AnalogBankData:
        """Load analog bank `name`."""
        manifest = self.manifest(name)
        directory = self.folder(name)
        mmap_mode = "r" if mmap else None

        def req(filename: str) -> np.ndarray:
            return np.load(directory / filename, allow_pickle=False, mmap_mode=mmap_mode)

        def opt(filename: str) -> np.ndarray | None:
            path = directory / filename
            return np.load(path, allow_pickle=False, mmap_mode=mmap_mode) if path.is_file() else None

        return AnalogBankData.from_arrays(
            manifest=manifest,
            spectrum_vectors=req(SPECTRUM_VECTORS_FILE),
            spectrum_structure=req(SPECTRUM_STRUCTURE_FILE),
            structure_keys=req(STRUCTURE_KEYS_FILE),
            connectivity_keys=req(CONNECTIVITY_KEYS_FILE),
            structure_smiles=req(STRUCTURE_SMILES_FILE) if include_smiles else None,
            exact_masses=req(EXACT_MASSES_FILE),
            morgan_packed=opt(MORGAN_PACKED_FILE),
            graph_vectors=opt(GRAPH_VECTORS_FILE),
            heavy_atoms=opt(HEAVY_ATOMS_FILE),
            hydrogens=opt(HYDROGENS_FILE),
            catalog_vectors=opt(CATALOG_VECTORS_FILE) if include_catalog else None,
            catalog_structure_keys=opt(CATALOG_STRUCTURE_KEYS_FILE) if include_catalog else None,
            catalog_connectivity_keys=opt(CATALOG_CONNECTIVITY_KEYS_FILE) if include_catalog else None,
            catalog_smiles=opt(CATALOG_SMILES_FILE) if (include_catalog and include_smiles) else None,
            catalog_exact_masses=opt(CATALOG_EXACT_MASSES_FILE) if include_catalog else None,
            catalog_heavy_atoms=opt(CATALOG_HEAVY_ATOMS_FILE) if include_catalog else None,
            catalog_hydrogens=opt(CATALOG_HYDROGENS_FILE) if include_catalog else None,
            catalog_morgan_packed=opt(CATALOG_MORGAN_PACKED_FILE) if include_catalog else None,
            catalog_graph_vectors=opt(CATALOG_GRAPH_VECTORS_FILE) if include_catalog else None,
        )
