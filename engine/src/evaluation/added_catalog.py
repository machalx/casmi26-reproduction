
from collections.abc import Mapping

import pandas as pd

from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import ConnectivityKeyer
from src.chem.mass import exact_mass
from src.evaluation.validation_split import ValidationSplit, structures_keyed_as
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY
from src.towers.repository.added_catalog_repository import CATALOG


def held_out_identities(
    connectivity_keyer: ConnectivityKeyer, structures: pd.DataFrame
) -> tuple[set[str], set[str], list[float]]:
    """The `inchikey14`, connectivity keys and exact masses of `structures` (key and SMILES)."""
    smiles = structures[SMILES].astype(str).tolist()
    connectivity_keys = {connectivity_keyer.key(one) for one in smiles} - {None}
    masses = [mass for mass in (exact_mass(one) for one in smiles) if mass is not None]
    return set(structures[STRUCTURE_KEY].astype(str)), connectivity_keys, masses


def added_catalog(
    connectivity_keyer: ConnectivityKeyer,
    catalogs: Mapping[str, pd.DataFrame],
    known_keys: set[str],
    held_out: Mapping[str, pd.DataFrame],
    twin_tolerance_ppm: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """The structures of `catalogs` (by name: key, SMILES, exact mass) that the towers' database doesn't hold
    (`known_keys`) and that are none of `held_out`'s (by name, for example validation and tuning: key and SMILES)
    nor their tautomers. A structure in two catalogs counts under the first. Returns the structures by increasing
    mass with the catalog each came from, and for each catalog how many structures it read and why each left."""
    counts: dict[str, dict[str, int]] = {}
    tables = []
    for name, table in catalogs.items():
        distinct = table[[STRUCTURE_KEY, SMILES, EXACT_MASS]].drop_duplicates(STRUCTURE_KEY)
        counts[name] = {"read": len(distinct)}
        tables.append(distinct.assign(**{CATALOG: name}))
    combined = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=[STRUCTURE_KEY, CATALOG])
    combined = combined.dropna(subset=[EXACT_MASS])
    first = ~combined[STRUCTURE_KEY].duplicated()
    _count(counts, combined[~first], "in an earlier catalog")
    combined = combined[first]
    known = combined[STRUCTURE_KEY].isin(known_keys).to_numpy()
    _count(counts, combined[known], "already in the database")
    combined = combined[~known].reset_index(drop=True)
    for reason, structures in held_out.items():
        keys = held_out_keys(connectivity_keyer, combined, structures, twin_tolerance_ppm)
        excluded = combined[STRUCTURE_KEY].isin(keys).to_numpy()
        _count(counts, combined[excluded], f"a {reason} structure or its tautomer")
        combined = combined[~excluded].reset_index(drop=True)
    for name in counts:
        counts[name]["kept"] = int((combined[CATALOG] == name).sum())
    return combined.sort_values(EXACT_MASS, kind="stable").reset_index(drop=True), counts


def held_out_keys(
    connectivity_keyer: ConnectivityKeyer,
    table: pd.DataFrame,
    held_out: pd.DataFrame,
    twin_tolerance_ppm: float = 1.0,
) -> set[str]:
    """The keys of `table` (key, SMILES, exact mass) that are structures of `held_out` (key and SMILES) or their
    tautomers."""
    keys, connectivity_keys, masses = held_out_identities(connectivity_keyer, held_out)
    found = structures_keyed_as(connectivity_keyer, table, connectivity_keys, masses, twin_tolerance_ppm)
    return found | (keys & set(table[STRUCTURE_KEY].astype(str)))


def _count(counts: dict[str, dict[str, int]], removed: pd.DataFrame, reason: str) -> None:
    for name, number in removed[CATALOG].value_counts().items():
        counts[str(name)][reason] = int(number)


def held_out_structures(
    without_validation: ValidationSplit, training_table: pd.DataFrame, tuning_keys: set[str]
) -> dict[str, pd.DataFrame]:
    """The structures no tower may be shown, by why: the validation structures and the tuning exam's (key and
    SMILES)."""
    validation = pd.DataFrame(
        {
            STRUCTURE_KEY: list(without_validation.true_structure_keys.values()),
            SMILES: [without_validation.solution[molecule] for molecule in without_validation.true_structure_keys],
        }
    )
    return {"validation": validation, "tuning": training_table[training_table[STRUCTURE_KEY].isin(tuning_keys)]}
