"""Compute scorer identities once per structure for the dataset audit."""

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from src.chem.connectivity_key import ConnectivityKeyer
from src.spectra.repository.competition_data_repository import SMILES


class Identity(NamedTuple):
    raw_key: str | None
    scorer_key: str | None
    exact_mass: float | None


_keyer = ConnectivityKeyer(cache_size=4096)


def identity(smiles: str | None) -> Identity:
    if not smiles:
        return Identity(None, None, None)
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return Identity(None, None, None)
        return Identity(Chem.MolToInchiKey(molecule) or None, _keyer.key(smiles), Descriptors.ExactMolWt(molecule))


def identities(smiles: Iterable[str | None], workers: int) -> dict[str, Identity]:
    unique = sorted(set(smiles) - {None, ""})
    if workers == 1:
        return {value: identity(value) for value in unique}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(zip(unique, pool.map(identity, unique, chunksize=256), strict=True))


def training_identities(train: Path, digest: str, cache: Path, workers: int) -> dict[str, Identity]:
    metadata = {b"training_sha256": digest.encode(), b"rdkit_version": rdBase.rdkitVersion.encode(), b"identity": b"1"}
    if cache.exists() and pq.read_schema(cache).metadata == metadata:
        columns = [column.to_pylist() for column in pq.read_table(cache).columns]
        return {smiles: Identity(*values) for smiles, *values in zip(*columns, strict=True)}
    smiles = pc.unique(pq.read_table(train, columns=[SMILES]).column(SMILES)).to_pylist()
    results = identities(smiles, workers)
    schema = pa.schema(
        [(SMILES, pa.string()), ("raw_key", pa.string()), ("scorer_key", pa.string()), ("exact_mass", pa.float64())],
        metadata=metadata,
    )
    columns = list(zip(*((smiles, *value) for smiles, value in results.items()), strict=True))
    table = pa.Table.from_arrays(columns or [[], [], [], []], schema=schema)
    temporary = cache.with_suffix(".tmp")
    pq.write_table(table, temporary)
    temporary.replace(cache)
    return results
