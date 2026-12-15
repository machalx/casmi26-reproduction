
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.round_trip_encoder.catalogue import compressed_set_bits
from src.round_trip_encoder.datamodels import TrainingRows

ADDED_ROLE = "added"


def addable(rows: TrainingRows, keys: Sequence[str], formulas: Sequence[str]) -> np.ndarray:
    """Which structures `with_added_structures` takes: those whose key the catalogue does not hold and whose formula
    the rows hold.

    Example: a catalogue with the key A and the formulas (C2H6O, C3H8O): (A, C2H6O) and (B, C9H9N) are not addable,
    (B, C3H8O) is."""
    known_keys = set(rows.catalogue["inchikey14"].astype(str))
    known_formulas = {str(text) for text in rows.formula_texts}
    return np.array(
        [
            str(key) not in known_keys and str(formula) in known_formulas
            for key, formula in zip(keys, formulas, strict=True)
        ],
        dtype=bool,
    )


def with_added_structures(
    rows: TrainingRows,
    structures: pd.DataFrame,
    set_bits: Sequence[np.ndarray],
    fragment_masses: Sequence[np.ndarray] | None = None,
    role: str = ADDED_ROLE,
) -> tuple[TrainingRows, np.ndarray]:
    """`rows` with `structures` (`inchikey14`, `smiles`, `connectivity_key`, `formula`; one row each, with each one's
    `set_bits`) after the catalogue under `role`, and their places. Extended rows need each structure's one-bond
    `fragment_masses` (uint32, increasing, as `sparse_fragments(smiles, 1)` gives them); rows with two-bond fragments
    or part 2's rows are refused, as is a structure that is not `addable`."""
    if rows.two_bond_starts is not None or rows.with_rows:
        raise ValueError("structures are added to rows without two-bond fragments and without part 2's rows")
    if (rows.fragment_starts is None) != (fragment_masses is None):
        raise ValueError("extended rows need the added structures' fragments, and only extended rows take them")
    if not len(structures) or len(set_bits) != len(structures):
        raise ValueError("an added structure has one row and one set of bits")
    if structures["inchikey14"].duplicated().any():
        raise ValueError("an added structure is given once")
    keys, formulas = structures["inchikey14"].astype(str), structures["formula"].astype(str)
    if not addable(rows, keys.tolist(), formulas.tolist()).all():
        raise ValueError("an added structure is new to the catalogue and of a formula the rows hold")
    formula_id = {str(text): place for place, text in enumerate(rows.formula_texts)}
    ids = np.array([formula_id[formula] for formula in formulas], dtype=np.int64)
    first = len(rows.catalogue)
    added = pd.DataFrame(
        {
            "inchikey14": keys.to_numpy(),
            "smiles": structures["smiles"].to_numpy(),
            "role": role,
            "formula_id": ids,
            "connectivity_key": structures["connectivity_key"].to_numpy(),
            "exact_mass": np.asarray(rows.formula_masses)[ids],
        }
    )
    catalogue = pd.concat([rows.catalogue, added.astype(rows.catalogue.dtypes.to_dict())], ignore_index=True)
    starts, indices = compressed_set_bits([np.asarray(bits) for bits in set_bits])
    update = {
        "catalogue": catalogue,
        "bit_starts": np.concatenate([rows.bit_starts, rows.bit_starts[-1] + starts[1:]]),
        "bit_indices": np.concatenate([rows.bit_indices, indices.astype(rows.bit_indices.dtype)]),
    }
    if fragment_masses is not None:
        if len(fragment_masses) != len(structures):
            raise ValueError("an added structure has one set of fragments")
        lengths = np.array([len(masses) for masses in fragment_masses], dtype=np.int64)
        flat = np.concatenate([np.asarray(masses) for masses in fragment_masses]) if lengths.sum() else np.zeros(0)
        update["fragment_starts"] = np.concatenate(
            [rows.fragment_starts, rows.fragment_starts[-1] + np.cumsum(lengths)]
        ).astype(rows.fragment_starts.dtype)
        update["fragment_masses"] = np.concatenate([rows.fragment_masses, flat.astype(rows.fragment_masses.dtype)])
    return rows.model_copy(update=update), np.arange(first, first + len(structures), dtype=np.int64)


def with_true_structures(
    rows: TrainingRows, places: np.ndarray, formula_lists: np.ndarray, mass_lists: np.ndarray
) -> TrainingRows:
    """`rows` with the catalogue `places` as true structures after its own (arm F1's fold proof: the examples of the
    other folds), each with its wrong structures' lists (`formula_lists`, `mass_lists`: catalogue places, -1 past the
    last, no wider than the rows' own) and no near isomers. A place that is a true structure already, or outside the
    catalogue, is refused.

    Example: rows with 9 true structures and the added places (12, 13) have 11; the tenth's lists are the first row
    of `formula_lists` and `mass_lists`."""
    places = np.asarray(places, dtype=np.int64)
    if len(places) != len(formula_lists) or len(places) != len(mass_lists):
        raise ValueError("a true structure has one list of each kind")
    if np.isin(places, rows.true_ids).any() or (places >= len(rows.catalogue)).any() or (places < 0).any():
        raise ValueError("an added true structure is a catalogue place that is no true structure yet")
    near = np.full((len(places), rows.near_wrong.shape[1]), -1, dtype=rows.near_wrong.dtype)
    update = {
        "true_ids": np.concatenate([np.asarray(rows.true_ids, dtype=np.int64), places]),
        "near_wrong": np.concatenate([rows.near_wrong, near]),
        "formula_wrong": np.concatenate([rows.formula_wrong, _as_wide(formula_lists, rows.formula_wrong)]),
        "mass_wrong": np.concatenate([rows.mass_wrong, _as_wide(mass_lists, rows.mass_wrong)]),
    }
    return rows.model_copy(update=update)


def _as_wide(lists: np.ndarray, like: np.ndarray) -> np.ndarray:
    """`lists` (rows, places) with -1 added up to the width of `like`, in its type; a wider list is refused."""
    spare = like.shape[1] - lists.shape[1]
    if spare < 0:
        raise ValueError(f"a list holds {lists.shape[1]} places, over the rows' {like.shape[1]}")
    return np.pad(np.asarray(lists, dtype=like.dtype), ((0, 0), (0, spare)), constant_values=-1)
