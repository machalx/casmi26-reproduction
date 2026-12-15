
import os
import shutil
from pathlib import Path, PurePosixPath

from src.candidates.repository.derivative_fragments_repository import (
    DERIVATIVE_FRAGMENTS_DIRECTORY,
    DerivativeFragmentsRepository,
)
from src.common.content_hash import file_sha256
from src.decoder.repository.analog_bank_repository import ANALOG_BANKS_DIRECTORY, AnalogBankRepository
from src.decoder.repository.structure_decoder_repository import (
    CONNECTIONS_FILE as DECODER_CONNECTIONS_FILE,
)
from src.decoder.repository.structure_decoder_repository import (
    DESCRIPTION_FILE as DECODER_DESCRIPTION_FILE,
)
from src.decoder.repository.structure_decoder_repository import (
    MODELS_DIRECTORY as DECODER_MODELS_DIRECTORY,
)
from src.decoder.repository.structure_decoder_repository import (
    WEIGHTS_FILE as DECODER_WEIGHTS_FILE,
)
from src.pipeline.datamodels import ProfileFile

# Only runtime serving files inside `models/decoder/<name>/` (never `snapshots/`, `checkpoints/`, curves, or logs).
DECODER_SERVING_FILES = frozenset({DECODER_WEIGHTS_FILE, DECODER_DESCRIPTION_FILE, DECODER_CONNECTIONS_FILE})

# The LOTUS table's name on Kaggle: its folder (`external/lotus/14887271/`) is lost when the files are flat.
FLAT_NAMES = {"external/lotus/14887271/references.parquet": "lotus_isdb_14887271.parquet"}

STORE_MANIFEST = "manifest.json"
# The notebook links files with this prefix to a synthetic record store.
RECORDS_FILE_PREFIX = "records__"
# What a dataset's folder holds beside the files: Kaggle's metadata, and the list of hashes `stage` writes.
NOT_ATTACHED = {"dataset-metadata.json", "files.json"}


def flat_name(relative: str) -> str:
    """The name a file under the data folder has in a flat Kaggle dataset, as the notebook links it back."""
    if relative in FLAT_NAMES:
        return FLAT_NAMES[relative]
    parts = relative.split("/")
    if parts[:2] == ["forward", "records"] and len(parts) in (4, 5) and parts[2].count("__") == 1:
        return RECORDS_FILE_PREFIX + "__".join(parts[2:])
    if parts[0] == "models" and len(parts) == 4:
        return "__".join(parts[1:])
    if parts[:2] == ["models", "selector"] and len(parts) == 3:
        return f"selector__{parts[2]}"
    if (
        len(parts) == 3
        and parts[0] == "models"
        and parts[1] in {"formula_ranker", "rank_correction", "edit_parent_ranker", "pubchem_chooser"}
    ):
        return f"{parts[1]}__{parts[2]}"
    if parts[0] == "external" and len(parts) == 2:
        return parts[1]
    if parts[:2] == ["external", "structure_tables"] and len(parts) == 3:
        return f"structure_table__{parts[2]}"
    if parts[:2] == ["external", "label_conflicts"] and len(parts) == 3:
        return f"label_conflicts__{parts[2]}"
    if parts[:2] == list(DERIVATIVE_FRAGMENTS_DIRECTORY.parts) and len(parts) == 4:
        return "__".join(["derivative_fragments", *parts[2:]])
    if parts[:2] == list(ANALOG_BANKS_DIRECTORY.parts) and len(parts) == 4 and "__" not in parts[2]:
        return "__".join(["analog_bank", *parts[2:]])
    raise ValueError(f"no flat name for {relative}: add it here and to the notebook's links")


def store_files(store: Path) -> list[Path]:
    found = [store / STORE_MANIFEST]
    for table in sorted(path for path in store.iterdir() if path.is_dir()):
        found += sorted(table.glob("part-*.parquet")) + sorted(table.glob("census.json"))
    return found


def fragment_files(data_dir: Path, name: str) -> list[Path]:
    repository = DerivativeFragmentsRepository(data_dir)
    parts = repository.manifest(name)["parts"]
    return [repository.manifest_path(name), *(repository.part_path(name, int(part["number"])) for part in parts)]


def analog_bank_files(
    data_dir: Path,
    name: str,
    *,
    include_smiles: bool = True,
    include_catalog: bool = True,
) -> list[Path]:
    return AnalogBankRepository(data_dir).files(name, include_smiles=include_smiles, include_catalog=include_catalog)


def source_files(data_dir: Path, profile_file: ProfileFile) -> list[Path]:
    """The files under `data_dir` that one file of a profile stands for: a record store's shards, the stored fragments'
    parts, an analog bank's arrays, a network's folder without the `.sha256` files beside its weights (Kaggle's run
    hashes the bytes), or the one file."""
    source = data_dir / profile_file.attached
    attached_parent = PurePosixPath(profile_file.attached).parent
    if attached_parent == PurePosixPath(DERIVATIVE_FRAGMENTS_DIRECTORY.as_posix()):
        return fragment_files(data_dir, source.name)
    if attached_parent == PurePosixPath(ANALOG_BANKS_DIRECTORY.as_posix()):
        omitted = frozenset(getattr(profile_file, "omitted_files", ()))
        return [path for path in analog_bank_files(data_dir, source.name) if path.name not in omitted]
    if (source / STORE_MANIFEST).is_file():
        return store_files(source)
    if attached_parent == PurePosixPath(DECODER_MODELS_DIRECTORY.as_posix()) and source.is_dir():
        return sorted(path for path in source.iterdir() if path.is_file() and path.name in DECODER_SERVING_FILES)
    if source.is_dir():
        return sorted(path for path in source.iterdir() if path.is_file() and path.suffix != ".sha256")
    return [source]


def place(source: Path, destination: Path) -> None:
    """A hard link when the two are on one file system (no copy of gigabytes), else a copy. Raises ValueError when
    the destination exists with other content."""
    # A relative symlink would point somewhere else after flattening the dataset. Stage its bytes.
    source = source.resolve(strict=True)
    if destination.exists():
        if file_sha256(destination) != file_sha256(source):
            raise ValueError(f"{destination} exists with other content")
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def attached_files(folder: Path) -> dict[str, Path]:
    """The files a staged dataset's folder gives a notebook, by the name the notebook finds them by. A dataset
    uploaded as a zip keeps its files in a subfolder; the notebook searches every folder, so this does too."""
    found: dict[str, Path] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name not in NOT_ATTACHED and not path.name.startswith("."):
            found.setdefault(path.name, path)
    return found


def same_content(first: Path, second: Path) -> bool:
    """Whether two files hold the same bytes: the same file, or the same size and hash."""
    try:
        if first.samefile(second):
            return True
    except OSError:
        return False
    return first.stat().st_size == second.stat().st_size and file_sha256(first) == file_sha256(second)
