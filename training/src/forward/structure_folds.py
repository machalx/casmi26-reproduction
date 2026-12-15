
import hashlib
from collections.abc import Sequence
from multiprocessing.pool import Pool

import numpy as np
import pandas as pd

from src.forward.record_plan import connectivity_key_of

STRUCTURE_KEY = "inchikey14"
SMILES = "normalized_smiles"
CONNECTIVITY_KEY = "connectivity_key"
FOLD = "fold"
# A validation or tuning structure, or a tautomer of one: no fold generator trains on it.
KEPT_OUT = "kept_out"


def fold_of(identity: str, folds: int) -> int:
    """The fold of a structure whose connectivity key (or, without one, structure key) is `identity`.

    Example: `fold_of("WSFSSNUMVMOOMR", 4)` is the same number in every process and on every machine."""
    return int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest()[:8], "big") % folds


def structure_folds(
    structures: pd.DataFrame,
    connectivity_keys: Sequence[str | None],
    kept_out_keys: set[str],
    folds: int,
) -> pd.DataFrame:
    """The fold table: one row a structure of `structures` (key and SMILES), with its connectivity key, its fold and
    whether it is kept out of every fold generator. `kept_out_keys` are the structure keys of the validation and
    tuning structures; a structure of their connectivity keys is kept out too."""
    if folds < 2:
        raise ValueError(f"at least two folds, not {folds}")
    keys = structures[STRUCTURE_KEY].astype(str).to_numpy()
    connectivity = np.array([key or "" for key in connectivity_keys], dtype=object)
    identities = np.where(connectivity != "", connectivity, keys)
    held_connectivity = {c for k, c in zip(keys, connectivity, strict=True) if k in kept_out_keys and c}
    kept_out = np.array(
        [k in kept_out_keys or (c != "" and c in held_connectivity) for k, c in zip(keys, connectivity, strict=True)]
    )
    return pd.DataFrame(
        {
            STRUCTURE_KEY: keys,
            SMILES: structures[SMILES].astype(str).to_numpy(),
            CONNECTIVITY_KEY: connectivity.astype(str),
            FOLD: np.array([fold_of(identity, folds) for identity in identities], dtype=np.int8),
            KEPT_OUT: kept_out,
        }
    )


def keyed(smiles: Sequence[str], pool: Pool) -> list[str | None]:
    """The connectivity key of each SMILES, computed by `pool`'s workers; None where RDKit makes none."""
    return pool.map(connectivity_key_of, list(smiles), chunksize=256)


def fold_training_keys(table: pd.DataFrame, fold: int) -> set[str]:
    """The structure keys a generator that trains without `fold` may read: every other fold's structures that are not
    kept out."""
    allowed = (table[FOLD].to_numpy() != fold) & ~table[KEPT_OUT].to_numpy(dtype=bool)
    return set(table[STRUCTURE_KEY].to_numpy()[allowed])


def fold_structures(table: pd.DataFrame, fold: int) -> pd.DataFrame:
    """The structures of `fold`, every one (the kept-out ones too: no fold generator trained on them): the key and
    SMILES that the table `held-oof` of that fold's generator holds."""
    return table[table[FOLD].to_numpy() == fold][[STRUCTURE_KEY, SMILES]].reset_index(drop=True)
