
import numpy as np
import pandas as pd

from src.candidates.structure_database import IN_EXTERNAL, IN_TRAINING
from src.candidates.structure_table import EXACT_MASS, structure_table
from src.chem.connectivity_key import ConnectivityKeyer
from src.evaluation.added_catalog import held_out_keys
from src.evaluation.validation_split import ValidationSplit
from src.spectra.repository.competition_data_repository import SMILES, SOURCE, STRUCTURE_KEY


def split_with_external_references(
    split: ValidationSplit,
    references: pd.DataFrame,
    external_rows: np.ndarray,
    best_sources: np.ndarray,
    connectivity_keyer: ConnectivityKeyer,
    validation_structures: pd.DataFrame | None,
    class_1: bool,
) -> tuple[ValidationSplit, dict[str, int]]:
    """`split` with the external spectra its rules leave in added to its library and their structures to its
    candidates, and how many external spectra left and why. `references` holds one row per spectrum (key, SMILES,
    source), the competition's rows first; `external_rows` are the external spectra's positions in it and
    `best_sources` each one's best training match's source (None when it has none). `validation_structures` (key
    and SMILES) are left out when the split is built on P2's library; None for a split that is not."""
    external = references.iloc[external_rows]
    external_table = structure_table(external)
    keys = external[STRUCTURE_KEY].to_numpy()
    leaves = np.zeros(len(external_rows), dtype=bool)
    counts = {"external_spectra": len(external_rows)}
    if validation_structures is not None and len(validation_structures):
        validation_keys = held_out_keys(connectivity_keyer, external_table, validation_structures)
        validation = np.isin(keys, list(validation_keys))
        counts["validation_structure"] = int((validation & ~leaves).sum())
        leaves |= validation
    true_structures = pd.DataFrame(
        {
            STRUCTURE_KEY: list(split.true_structure_keys.values()),
            SMILES: [split.solution[molecule] for molecule in split.true_structure_keys],
        }
    )
    if class_1:
        own_series = np.zeros(len(external_rows), dtype=bool)
        sources = references[SOURCE].to_numpy()
        for molecule, key in split.true_structure_keys.items():
            query_source = sources[split.molecule_rows[molecule][0]]
            structure = true_structures[true_structures[STRUCTURE_KEY] == key].head(1)
            twins = held_out_keys(connectivity_keyer, external_table, structure)
            own_series |= np.isin(keys, list(twins)) & (best_sources == query_source)
        counts["own_source_series"] = int((own_series & ~leaves).sum())
        leaves |= own_series
    else:
        true_keys = held_out_keys(connectivity_keyer, external_table, true_structures)
        true = np.isin(keys, list(true_keys))
        counts["true_structure"] = int((true & ~leaves).sum())
        leaves |= true
    kept_rows = np.asarray(external_rows)[~leaves]
    counts["kept"] = len(kept_rows)
    database = split.candidate_database
    added = structure_table(references.iloc[kept_rows])
    added = added[~added[STRUCTURE_KEY].isin(set(database[STRUCTURE_KEY]))][[STRUCTURE_KEY, SMILES, EXACT_MASS]]
    added = added.assign(**{IN_TRAINING: False, IN_EXTERNAL: True})
    counts["structures_added"] = len(added)
    return (
        split.model_copy(
            update={
                "library_rows": np.sort(np.concatenate([np.asarray(split.library_rows), kept_rows])),
                "candidate_database": pd.concat([database, added], ignore_index=True),
            }
        ),
        counts,
    )
