
from collections.abc import Sequence
from multiprocessing import Pool
from multiprocessing.pool import Pool as ProcessPool

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolHash

from src.chem.connectivity_key import ConnectivityKeyer

# Structures hashed or keyed by one worker at a time.
ROWS_AT_A_TIME = 2000

_worker_keyer: ConnectivityKeyer | None = None


def skeleton(smiles: str) -> str:
    """The skeleton of `smiles`: its heavy atoms and their connections, without bond orders, hydrogens, charges or
    stereochemistry (RDKit's `ElementGraph` hash); empty when RDKit cannot read it. Acetone `CC(C)=O` and its enol
    `CC(=C)O` share `CC(C)O`."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return ""
    flat = Chem.Mol(molecule)
    Chem.RemoveStereochemistry(flat)
    return rdMolHash.MolHash(flat, rdMolHash.HashFunction.ElementGraph)


def _skeletons(smiles: list[str]) -> list[str]:
    return [skeleton(one) for one in smiles]


def _connectivity_keys(smiles: list[str]) -> list[str | None]:
    """One worker's connectivity keys, by a keyer the worker makes once and that remembers nothing."""
    global _worker_keyer
    if _worker_keyer is None:
        _worker_keyer = ConnectivityKeyer(cache_size=0)
    return [_worker_keyer.key(one) for one in smiles]


def _mapped(function, items: list[str], pool: ProcessPool | None) -> list:
    chunks = [items[first : first + ROWS_AT_A_TIME] for first in range(0, len(items), ROWS_AT_A_TIME)]
    found = map(function, chunks) if pool is None else pool.map(function, chunks)
    return [one for chunk in found for one in chunk]


def scorer_identities(smiles: Sequence[str], anchors: np.ndarray, workers: int = 1) -> np.ndarray:
    """One code a row of `smiles`: the rows that are one structure for the scorer as an anchor row is (the same
    connectivity key) share a code, the lowest row among them; every other row has its own row number. `anchors` are
    the rows whose twins matter. `workers` processes hash and key.

    Two rows that share a key but no anchor's skeleton keep their own codes: they are never compared."""
    texts = [str(one) for one in smiles]
    identities = np.arange(len(texts), dtype=np.int64)
    anchors = np.unique(np.asarray(anchors, dtype=np.int64))
    if not len(texts) or not len(anchors):
        return identities
    pool = Pool(workers) if workers > 1 and len(texts) > ROWS_AT_A_TIME else None
    try:
        skeletons = np.asarray(_mapped(_skeletons, texts, pool), dtype=object)
        of_anchors = set(skeletons[anchors].tolist()) - {""}
        candidates = np.flatnonzero(np.fromiter((one in of_anchors for one in skeletons), dtype=bool, count=len(texts)))
        _, codes, sizes = np.unique(skeletons[candidates].astype(str), return_inverse=True, return_counts=True)
        shared = candidates[sizes[codes] > 1]
        keys = _mapped(_connectivity_keys, [texts[row] for row in shared], pool)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    first_of_key: dict[str, int] = {}
    for row, key in zip(shared.tolist(), keys, strict=True):
        if key is not None:
            identities[row] = first_of_key.setdefault(key, row)
    return identities


def twins_of(identities: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The rows that share an identity code with one of `rows` and are not among them: their twins for the scorer.

    Example: codes (0, 0, 2, 3) and rows (0,): row 1."""
    rows = np.asarray(rows, dtype=np.int64)
    twins = np.flatnonzero(np.isin(identities, identities[rows]))
    return np.setdiff1d(twins, rows)
