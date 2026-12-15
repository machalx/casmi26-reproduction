"""CASMI s111astra inputs."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from src.common.content_hash import file_sha256
from src.common.settings import AppSettings
from src.decoder.repository.analog_bank_repository import (
    ANALOG_BANKS_DIRECTORY,
    CONNECTIVITY_KEYS_FILE,
    MANIFEST_FILE,
    STRUCTURE_KEYS_FILE,
    AnalogBankRepository,
)
from src.pipeline.submission.model_assets import export_serving_model

BANK = "p2-rte1b-2path-everything"
SELECTOR = Path("models/selector/w6-pool-sel-r-dev.json")
CORRECTION = Path("models/rank_correction/b-wide-v6-dual-arm-twin-dev.json")
SELECTOR_SHA256 = "f218d3ea7ec27b43a665645c6da07e6d0ef2c1eafea0f6ace57382b12be21532"
SERVED_CORRECTION_SHA256 = "f3d451c152323a746f9b8c7f02af8d7a8c315b30a0aefc57395c41e25b00ff09"


def _writer_bank(source: Path, destination: Path) -> None:
    """Replace measured training identifiers with dense labels in sorted order.

    WR1 only groups the measured rows by connectivity during prediction. Its judge
    is FP4, which never reads the bank. Catalog keys still drive duplicate removal
    when the writer combines public catalog hits with the retrieval shortlist.
    """
    repo = AnalogBankRepository(source)
    manifest = repo.manifest(BANK)
    folder = destination / ANALOG_BANKS_DIRECTORY / BANK
    folder.mkdir(parents=True)
    hashes = {}
    for path in repo.files(BANK, include_smiles=False):
        if path.name == MANIFEST_FILE:
            continue
        target = folder / path.name
        if path.name in (STRUCTURE_KEYS_FILE, CONNECTIVITY_KEYS_FILE):
            keys = np.load(path, allow_pickle=False)
            _, ids = np.unique(keys, return_inverse=True)
            np.save(target, np.char.mod("group%09d", ids), allow_pickle=False)
        else:
            target.symlink_to(path.resolve(strict=True))
        hashes[path.name] = file_sha256(target)
    manifest["files"] = hashes
    (folder / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def create_inputs(source: Path, output: Path) -> None:
    """Freeze the two fits and stage the writer bank without modifying shared models."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    source = source.resolve(strict=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "inputs"
        (staged / SELECTOR.parent).mkdir(parents=True)
        copyfile(source / SELECTOR, staged / SELECTOR)
        if file_sha256(staged / SELECTOR) != SELECTOR_SHA256:
            raise ValueError(f"{SELECTOR} differs from the frozen fit")
        if not export_serving_model(source, staged, CORRECTION) or (
            file_sha256(staged / CORRECTION) != SERVED_CORRECTION_SHA256
        ):
            raise ValueError(f"{CORRECTION} differs from the frozen fit")
        for name in ("external", "kaggle"):
            (staged / name).symlink_to(source / name, target_is_directory=True)
        for path in (source / "models").iterdir():
            if path.is_dir() and path.name not in {SELECTOR.parent.name, CORRECTION.parent.name}:
                (staged / "models" / path.name).symlink_to(path, target_is_directory=True)
        _writer_bank(source, staged)
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    create_inputs(AppSettings().data_dir, parser.parse_args().output)
