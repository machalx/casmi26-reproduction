"""Sparse Morgan fingerprints of the exact representations in a permitted candidate catalog."""

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pydantic import ConfigDict
from rdkit import Chem, rdBase

from src.candidates.datamodels import AbsentStructures
from src.candidates.structure_index import StructureIndex
from src.chem.connectivity_key import CONNECTIVITY_KEY_VERSION, ConnectivityKeyer
from src.chem.fingerprint import StructureFingerprinter
from src.chem.structure_admission import default_structure_admission
from src.common.content_hash import file_sha256
from src.common.datamodels import FrozenModel

logger = logging.getLogger(__name__)


class CatalogFingerprints(FrozenModel):
    """Catalog positions, exact scorer identities, and their sparse binary fingerprints."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    positions: np.ndarray
    scorer_keys: np.ndarray
    offsets: np.ndarray
    bits: np.ndarray
    radius: int
    size: int
    manifest: dict


def catalog_fingerprints(
    index: StructureIndex,
    absent: AbsentStructures,
    radius: int,
    size: int,
    cache: Path | None = None,
    workers: int = 1,
) -> CatalogFingerprints:
    """Build a cache or verify that the existing one matches the full input and split mask."""
    rows = zip(index.keys, index.smiles, map(float, index.masses), strict=True)
    structure_hash = sha256()
    for row in rows:
        structure_hash.update(json.dumps(row, separators=(",", ":"), ensure_ascii=True).encode())
    identity = {
        "format": 1,
        "structures_sha256": structure_hash.hexdigest(),
        "catalog_rows": len(index),
        "mask_sha256": sha256(
            json.dumps([sorted(absent.structure_keys), sorted(absent.connectivity_keys)]).encode()
        ).hexdigest(),
        "radius": radius,
        "size": size,
        "rdkit": rdBase.rdkitVersion,
        # A catalog whose scorer keys were computed another way is rebuilt, never read.
        "connectivity_key": CONNECTIVITY_KEY_VERSION,
    }
    if cache is None:
        return _build(index, absent, identity, workers)
    if not cache.exists():
        catalog = _build(index, absent, identity, workers)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache.parent) as tmp:
            staging = Path(tmp) / "catalog"
            staging.mkdir()
            arrays = staging / "fingerprints.npz"
            np.savez(
                arrays,
                positions=catalog.positions,
                scorer_keys=catalog.scorer_keys,
                offsets=catalog.offsets,
                bits=catalog.bits,
            )
            manifest = {**catalog.manifest, "arrays_sha256": file_sha256(arrays)}
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            try:
                staging.rename(cache)
            except OSError:
                if not cache.is_dir():
                    raise
    manifest = json.loads((cache / "manifest.json").read_text())
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise ValueError(f"catalog fingerprint cache inputs changed: {cache}")
    arrays = cache / "fingerprints.npz"
    if manifest.get("arrays_sha256") != file_sha256(arrays):
        raise ValueError(f"catalog fingerprint cache content changed: {cache}")
    with np.load(arrays, allow_pickle=False) as data:
        return CatalogFingerprints(**data, radius=radius, size=size, manifest=manifest)


def _build(index: StructureIndex, absent: AbsentStructures, identity: dict, workers: int) -> CatalogFingerprints:
    positions = np.asarray([p for p, key in enumerate(index.keys) if key not in absent.structure_keys], dtype=np.int32)
    chunks = [index.smiles[positions[start : start + 512]].tolist() for start in range(0, len(positions), 512)]
    compute = partial(_fingerprint_chunk, radius=identity["radius"], size=identity["size"])
    logger.info("Computing catalog fingerprints and scorer keys for %d structures", len(positions))
    if workers == 1:
        results = list(map(compute, chunks))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(compute, chunks))
    scorer_keys = np.asarray([key for keys, _, _ in results for key in keys], dtype="S14")
    lengths = np.concatenate([n for _, n, _ in results], dtype=np.int32) if results else np.array([], dtype=np.int32)
    bits = np.concatenate([b for _, _, b in results], dtype=np.int32) if results else np.array([], dtype=np.int32)
    offsets = np.concatenate(([0], lengths.cumsum(dtype=np.int64)))
    keep = (scorer_keys != b"") & ~np.isin(scorer_keys, np.asarray(sorted(absent.connectivity_keys), dtype="S14"))
    if not keep.all():
        bits = bits[np.repeat(keep, lengths)]
        offsets = np.concatenate(([0], lengths[keep].cumsum(dtype=np.int64)))
    manifest = {**identity, "eligible_rows": int(keep.sum()), "eligible_scorer_keys": len(np.unique(scorer_keys[keep]))}
    return CatalogFingerprints(
        positions=positions[keep],
        scorer_keys=scorer_keys[keep],
        offsets=offsets,
        bits=bits,
        radius=identity["radius"],
        size=identity["size"],
        manifest=manifest,
    )


def _fingerprint_chunk(smiles: list[str], radius: int, size: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    admission = default_structure_admission()
    keyer = ConnectivityKeyer(cache_size=0)
    fingerprinter = StructureFingerprinter(radius, size, cache_size=0)
    keys, lengths, bits = [], [], []
    with rdBase.BlockLogs():
        for item in smiles:
            mol = Chem.MolFromSmiles(item)
            if admission.molecule_broken_rule(mol) is not None:
                keys.append("")
                lengths.append(0)
                continue
            try:
                key = keyer.molecule_key(mol)
            except (ValueError, RuntimeError):
                key = None
            on_bits = list(fingerprinter.molecule_fingerprint(mol).GetOnBits()) if key else []
            keys.append(key or "")
            lengths.append(len(on_bits))
            bits.extend(on_bits)
    return keys, np.asarray(lengths, dtype=np.int32), np.asarray(bits, dtype=np.int32)
