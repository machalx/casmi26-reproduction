
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.round_trip_encoder.catalogue import BAND_EDGES, differing_bit_band
from src.round_trip_encoder.datamodels import DerivativeRows, TrainingRows

BANDS = len(BAND_EDGES) + 1
# The role of a row of the derivative table in a joined catalogue.
ROW_ROLE = "row"


def differing_bits(true_bits: np.ndarray, starts: np.ndarray, indices: np.ndarray, size: int = 4096) -> np.ndarray:
    """The bits each of some structures (compressed rows `starts`, `indices`) differs in from `true_bits` (its set
    bits). Example: (1, 5) against (1, 2) and () differs in 2 and 2."""
    dense = np.zeros(size, dtype=bool)
    dense[np.asarray(true_bits, dtype=np.int64)] = True
    hits = np.concatenate([[0], np.cumsum(dense[np.asarray(indices, dtype=np.int64)])])
    shared = hits[starts[1:]] - hits[starts[:-1]]
    return len(true_bits) + np.diff(starts) - 2 * shared


def bands_against(true_bits: np.ndarray, starts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """The band (0 to 3) of each structure of the compressed rows against `true_bits`."""
    return differing_bit_band(differing_bits(true_bits, starts, indices)).astype(np.int8)


def level_pick(bands: np.ndarray, count: int, generator: np.random.Generator) -> np.ndarray:
    """Up to `count` of the places of `bands` (each candidate's band), as level across the bands as they allow:
    `count / BANDS` from each band at random, then the slots a short band leaves to the others' remaining candidates at
    random. Example: bands (3, 3, 3, 3, 0) and a count of 4: the one of band 0 and three of band 3."""
    bands = np.asarray(bands)
    if len(bands) <= count:
        return np.arange(len(bands))
    order = generator.permutation(len(bands))
    share = count // BANDS
    chosen = [order[bands[order] == band][:share] for band in range(BANDS)]
    taken = np.concatenate(chosen)
    rest = order[~np.isin(order, taken)]
    return np.sort(np.concatenate([taken, rest[: count - len(taken)]]))


def sibling_rows(
    parents_of: dict[int, Sequence[int]],
    products_of: dict[int, np.ndarray],
    true_formulas: dict[int, int],
    true_keys: dict[int, str],
    row_of_key: dict[str, int],
    row_formulas: np.ndarray,
) -> dict[int, np.ndarray]:
    """Each product positive's sibling rows: the rows (`row_of_key`, by `inchikey14`) of its own formula
    (`true_formulas`, `row_formulas`) among the products (`products_of`, `inchikey14`) of its parents (`parents_of`),
    never a row of its own key. A true structure without a parent has none.

    Example: true structure 7 with parent 2, whose products are keys A (row 0, formula 5), B (row 1, formula 5) and C
    (row 2, formula 6), of formula 5 and key B: its sibling rows are (0,)."""
    found = {}
    for true, parents in parents_of.items():
        rows = {
            row_of_key[key]
            for parent in parents
            for key in products_of.get(parent, ())
            if key in row_of_key and key != true_keys[true]
        }
        rows = {row for row in rows if row_formulas[row] == true_formulas[true]}
        if rows:
            found[true] = np.array(sorted(rows), dtype=np.int64)
    return found


def joined_rows(rows: TrainingRows, derivatives: DerivativeRows) -> TrainingRows:
    """The training rows with the derivative rows joined (section 6): the rows' structures after the catalogue's, the
    added formulas after its formulas, and the lists of the rows (`formula_rows`, `mass_rows`, `structure_only_rows`)
    as catalogue places. Refused for rows without one-bond fragments (`rows-extend` first)."""
    if rows.fragment_starts is None or rows.fragment_masses is None:
        raise ValueError("part 2's rows join extended training rows (rows-extend): the leg reads every fragment")
    offset = len(rows.catalogue)
    table = derivatives.table
    catalogue = pd.concat(
        [
            rows.catalogue,
            pd.DataFrame(
                {
                    "inchikey14": table["inchikey14"].astype(str).to_numpy(),
                    "smiles": table["smiles"].astype(str).to_numpy(),
                    "role": ROW_ROLE,
                    "formula_id": derivatives.formula_ids,
                    "connectivity_key": table["connectivity_key"].fillna("").astype(str).to_numpy(),
                    "exact_mass": np.concatenate([rows.formula_masses, derivatives.added_formula_masses])[
                        derivatives.formula_ids
                    ],
                }
            ),
        ],
        ignore_index=True,
    )

    def shifted(places: np.ndarray) -> np.ndarray:
        return np.where(places >= 0, places + offset, -1)

    return rows.model_copy(
        update={
            "catalogue": catalogue,
            "bit_starts": np.concatenate([rows.bit_starts[:-1], rows.bit_starts[-1] + derivatives.bit_starts]),
            "bit_indices": np.concatenate([rows.bit_indices, derivatives.bit_indices.astype(rows.bit_indices.dtype)]),
            "fragment_starts": np.concatenate(
                [rows.fragment_starts[:-1], rows.fragment_starts[-1] + derivatives.fragment_starts]
            ),
            "fragment_masses": np.concatenate([rows.fragment_masses, derivatives.fragment_masses]),
            "formula_texts": np.concatenate([rows.formula_texts, derivatives.added_formula_texts]).astype(str),
            "formula_counts": np.concatenate([rows.formula_counts, derivatives.added_formula_counts]),
            "formula_masses": np.concatenate([rows.formula_masses, derivatives.added_formula_masses]),
            "formula_candidates": _joined_candidates(rows.formula_candidates, derivatives.added_formula_candidates),
            "formula_rows": shifted(derivatives.formula_rows),
            "formula_row_bands": derivatives.formula_row_bands,
            "mass_rows": shifted(derivatives.mass_rows),
            "mass_row_bands": derivatives.mass_row_bands,
            "near_bands": derivatives.near_bands,
            "formula_bands": derivatives.formula_bands,
            "mass_bands": derivatives.mass_bands,
            "structure_only_rows": derivatives.structure_only_rows + offset,
        }
    )


def _joined_candidates(old: np.ndarray, added: np.ndarray) -> np.ndarray:
    """The candidate formulas of the catalogue's formulas (unchanged) and of the added ones, padded to one width."""
    width = max(old.shape[1], added.shape[1] if added.ndim == 2 else 0)
    padded_old = np.pad(old, ((0, 0), (0, width - old.shape[1])), constant_values=-1)
    if not len(added):
        return padded_old
    padded_added = np.pad(added, ((0, 0), (0, width - added.shape[1])), constant_values=-1)
    return np.concatenate([padded_old, padded_added])
