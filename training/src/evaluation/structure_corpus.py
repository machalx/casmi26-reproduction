
from collections.abc import Mapping, Sequence
from multiprocessing import Pool

import numpy as np
import pandas as pd
from pydantic import ConfigDict

from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import ConnectivityKeyer
from src.common.datamodels import FrozenModel
from src.evaluation.added_catalog import held_out_identities
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

MEASURED_GROUP = "measured"
NATURAL_PRODUCTS_GROUP = "natural products"
PUBCHEM_GROUP = "pubchem"
CORPUS_GROUPS = (MEASURED_GROUP, NATURAL_PRODUCTS_GROUP, PUBCHEM_GROUP)
TABLE = "table"
GROUP = "group"
# Structures keyed by one worker at a time.
KEYED_AT_A_TIME = 2000


class CorpusTable(FrozenModel):
    """One table of the corpus: its name, its group, and its structures (key, SMILES, exact mass)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    group: str
    structures: pd.DataFrame


def structure_corpus(
    connectivity_keyer: ConnectivityKeyer,
    tables: Sequence[CorpusTable],
    held_out: Mapping[str, pd.DataFrame],
    workers: int = 1,
    twin_tolerance_ppm: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """The structures of `tables`, each once under the first table that holds it, none of `held_out`'s (by reason,
    for example validation and tuning: key and SMILES) nor a tautomer of one. Returns the structures (key, SMILES,
    exact mass, table, group) and, for each table, how many it read and why each that left did."""
    counts: dict[str, dict[str, int]] = {}
    frames = []
    for table in tables:
        distinct = table.structures[[STRUCTURE_KEY, SMILES, EXACT_MASS]].drop_duplicates(STRUCTURE_KEY)
        counts[table.name] = {"read": len(distinct)}
        frames.append(distinct.assign(**{TABLE: table.name, GROUP: table.group}))
    combined = pd.concat(frames, ignore_index=True)
    no_mass = combined[EXACT_MASS].isna().to_numpy()
    _count(counts, combined[no_mass], "no mass")
    combined = combined[~no_mass]
    first = ~combined[STRUCTURE_KEY].duplicated().to_numpy()
    _count(counts, combined[~first], "in an earlier table")
    combined = combined[first].reset_index(drop=True)

    for reason, structures in held_out.items():
        keys, connectivity_keys, masses = held_out_identities(connectivity_keyer, structures)
        found = keyed_as(combined, connectivity_keys, masses, workers, twin_tolerance_ppm) | (
            keys & set(combined[STRUCTURE_KEY].astype(str))
        )
        excluded = combined[STRUCTURE_KEY].isin(found).to_numpy()
        _count(counts, combined[excluded], f"a {reason} structure or its tautomer")
        combined = combined[~excluded].reset_index(drop=True)
    for name in counts:
        counts[name]["kept"] = int((combined[TABLE] == name).sum())
    return combined, counts


def keyed_as(
    structures: pd.DataFrame,
    connectivity_keys: set[str],
    masses: Sequence[float],
    workers: int = 1,
    tolerance_ppm: float = 1.0,
) -> set[str]:
    """`structures_keyed_as` on `workers` processes: the keys of `structures` whose connectivity key is one of
    `connectivity_keys`, keying only those within `tolerance_ppm` of one of `masses`."""
    table_masses = structures[EXACT_MASS].to_numpy()
    order = np.argsort(table_masses, kind="stable")
    sorted_masses = table_masses[order]
    windows = np.asarray(sorted(masses), dtype=float)
    margins = windows * tolerance_ppm * 1e-6
    starts = np.searchsorted(sorted_masses, windows - margins)
    ends = np.searchsorted(sorted_masses, windows + margins)
    positions = np.unique(np.concatenate([order[start:end] for start, end in zip(starts, ends, strict=True)] or [[]]))
    positions = positions.astype(np.int64)
    smiles = structures[SMILES].astype(str).to_numpy()[positions].tolist()
    chunks = [smiles[first : first + KEYED_AT_A_TIME] for first in range(0, len(smiles), KEYED_AT_A_TIME)]
    if workers > 1 and len(chunks) > 1:
        with Pool(workers) as pool:
            keyed = [key for chunk in pool.map(_connectivity_keys, chunks) for key in chunk]
    else:
        keyed = [key for chunk in chunks for key in _connectivity_keys(chunk, connectivity_keyer=None)]
    keys = structures[STRUCTURE_KEY].astype(str).to_numpy()[positions]
    return {str(key) for key, connectivity in zip(keys, keyed, strict=True) if connectivity in connectivity_keys}


_WORKER_KEYER: ConnectivityKeyer | None = None


def _connectivity_keys(smiles: list[str], connectivity_keyer: ConnectivityKeyer | None = None) -> list[str | None]:
    """One worker's connectivity keys, by a keyer the worker makes once and that remembers nothing."""
    global _WORKER_KEYER
    if connectivity_keyer is None:
        if _WORKER_KEYER is None:
            _WORKER_KEYER = ConnectivityKeyer(cache_size=0)
        connectivity_keyer = _WORKER_KEYER
    return [connectivity_keyer.key(one) for one in smiles]


def _count(counts: dict[str, dict[str, int]], removed: pd.DataFrame, reason: str) -> None:
    for name, number in removed[TABLE].value_counts().items():
        counts[str(name)][reason] = counts[str(name)].get(reason, 0) + int(number)
