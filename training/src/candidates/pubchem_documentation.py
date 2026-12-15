
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH

# A first block as fixed-width bytes: PubChem has over 100 million of them, and Python strings would not fit.
BLOCK_DTYPE = f"S{CONNECTIVITY_KEY_LENGTH}"
# No structure: a compound whose first block is no key of the table.
NO_PLACE = -1


def fixed_blocks(keys: pa.Array) -> np.ndarray:
    """The first block of each of `keys` (InChIKeys, or structure keys) as fixed-width bytes, straight from Arrow's
    buffer: 124 million Python strings would take 10 GB.

    Example: `["LFQSCWFLJHTTHZ-UHFFFAOYSA-N"]` gives `[b"LFQSCWFLJHTTHZ"]`."""
    first = pc.utf8_slice_codeunits(keys, 0, CONNECTIVITY_KEY_LENGTH)
    fixed = first.cast(pa.binary()).cast(pa.binary(CONNECTIVITY_KEY_LENGTH))
    return np.frombuffer(
        fixed.buffers()[1], dtype=BLOCK_DTYPE, count=len(fixed), offset=fixed.offset * CONNECTIVITY_KEY_LENGTH
    ).copy()


def sorted_structure_keys(key_batches: Iterable[pa.Array], row_count: int) -> np.ndarray:
    """The distinct keys of a table of `row_count` rows, read a batch at a time, as sorted fixed-width bytes. Raises
    ValueError when the batches hold another number of rows.

    PubChem's table can hold one key in two rows: the first block leaves out protonation, so acetic acid and acetate
    are one key of two masses. Both rows are the one structure and get its counts.

    Example: the batches ["B", "C"] and ["A", "B"] of 4 rows give [A, B, C]."""
    keys = np.empty(row_count, dtype=BLOCK_DTYPE)
    filled = 0
    for batch in key_batches:
        if filled + len(batch) > row_count:
            raise ValueError(f"more than the {row_count} rows the table holds")
        keys[filled : filled + len(batch)] = fixed_blocks(batch)
        filled += len(batch)
    if filled != row_count:
        raise ValueError(f"{filled} rows read of the {row_count} the table holds")
    keys.sort()
    if len(keys) > 1:
        distinct = np.empty(len(keys), dtype=bool)
        distinct[0] = True
        np.not_equal(keys[1:], keys[:-1], out=distinct[1:])
        if not distinct.all():
            keys = keys[distinct]
    return keys


def places_of_keys(sorted_keys: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """The place of each of `keys` (first blocks) among `sorted_keys`; `NO_PLACE` for one that is none of them.

    Example: the keys [B, Z, A] among [A, B] give [1, -1, 0]."""
    wanted = np.asarray(keys, dtype=BLOCK_DTYPE)
    if not len(sorted_keys):
        return np.full(len(wanted), NO_PLACE, dtype=np.int64)
    places = np.minimum(np.searchsorted(sorted_keys, wanted), len(sorted_keys) - 1)
    return np.where(sorted_keys[places] == wanted, places, NO_PLACE)


def structure_places(sorted_keys: np.ndarray, compound_batches: Iterable[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Where each compound's structure is among `sorted_keys`, as an array indexed by compound id: `NO_PLACE` for a
    compound whose first block is no key, or that no batch names. Each batch is compound ids and their first blocks
    (`CID-InChI-Key.gz`). 32-bit places: the table has 91 million structures.

    Example: the compounds [1, 4] of the blocks [B, Z] among the keys [A, B] give [-1, 1, -1, -1, -1]."""
    places = np.full(0, NO_PLACE, dtype=np.int32)
    for compounds, blocks in compound_batches:
        if not len(compounds):
            continue
        highest = int(compounds.max())
        if highest >= len(places):
            # A quarter more than needed: the file is sorted by compound id, so it grows batch after batch.
            grown = np.full(max(highest + 1, len(places) + len(places) // 4), NO_PLACE, dtype=np.int32)
            grown[: len(places)] = places
            places = grown
        places[compounds] = places_of_keys(sorted_keys, blocks)
    return places


def _placed(places: np.ndarray, compounds: np.ndarray) -> np.ndarray:
    """The structure places of `compounds` that have one."""
    found = places[compounds[compounds < len(places)]]
    return found[found != NO_PLACE]


def add_compound_counts(sums: np.ndarray, places: np.ndarray, compounds: np.ndarray) -> None:
    """Add to `sums` (one count a structure) one for each row of `compounds`, a compound id a row as a count file
    lists them, at the compound's structure. A compound with no structure counts nowhere.

    Example: the rows [1, 1, 3, 9] with the places [-1, 0, -1, 1] add 2 to the first structure and 1 to the second."""
    np.add(sums, np.bincount(_placed(places, compounds), minlength=len(sums)), out=sums, casting="unsafe")


def flag_compounds(flags: np.ndarray, places: np.ndarray, compounds: np.ndarray) -> None:
    """Set the flag of the structure of each of `compounds`.

    Example: the compounds [3] with the places [-1, 0, -1, 1] flag the second structure."""
    flags[_placed(places, compounds)] = True


def lotus_reference_counts(inchikeys: Sequence[str], references: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """The distinct references LOTUS gives each first block, from its rows (a structure's InChIKey and a reference
    that reports it in an organism): the blocks, sorted, and their counts. A reference that reports two
    stereoisomers of one structure, or one structure in two organisms, counts once.

    Example: the rows (A-1, r1), (A-2, r1), (A-1, r2) and (B-1, r1) give the blocks [A, B] with [2, 1]."""
    rows = pd.DataFrame(
        {"block": [key[:CONNECTIVITY_KEY_LENGTH] for key in inchikeys], "reference": list(references)}
    ).drop_duplicates()
    counts = rows.groupby("block").size()
    blocks = counts.index.to_numpy().astype(BLOCK_DTYPE)
    order = np.argsort(blocks, kind="stable")
    return blocks[order], counts.to_numpy()[order].astype(np.int32)


def counts_by_compound(compound_batches: Iterable[np.ndarray]) -> np.ndarray:
    """How many times each compound id occurs in `compound_batches`, as an array indexed by compound id. 32-bit
    counts: PubChem has 180 million compound ids, and no compound has two billion records.

    Example: the batches [1, 1, 3] and [3] give [0, 2, 0, 2].
    """
    counts = np.zeros(0, dtype=np.int32)
    for compounds in compound_batches:
        if not len(compounds):
            continue
        batch = np.bincount(compounds).astype(np.int32)
        if len(batch) > len(counts):
            counts = np.concatenate([counts, np.zeros(len(batch) - len(counts), dtype=np.int32)])
        counts[: len(batch)] += batch
    return counts


def sums_by_block(
    blocks: np.ndarray, compounds: np.ndarray, counts: Sequence[np.ndarray]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """The distinct first blocks, sorted, and for each of `counts` (arrays indexed by compound id) its sum over the
    block's compounds. `blocks[i]` is the first block of compound `compounds[i]`. A compound beyond a count's length
    counts 0.

    Example: blocks [B, A, B] of compounds [1, 2, 3] with the counts [0, 5, 1, 2] give A: 1 and B: 7.
    """
    order = np.argsort(blocks, kind="stable")
    sorted_blocks = blocks[order]
    sorted_compounds = compounds[order]
    del order
    starts = np.flatnonzero(np.concatenate([[True], sorted_blocks[1:] != sorted_blocks[:-1]]))
    sums = []
    for count in counts:
        known = sorted_compounds < len(count)
        values = np.where(known, count[np.where(known, sorted_compounds, 0)], 0)
        sums.append(np.add.reduceat(values, starts, dtype=np.int64))
    return sorted_blocks[starts], sums


def counts_of_keys(keys: Sequence[str], blocks: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The count of each of `keys` among the sorted `blocks`; 0 for a key that is no block.

    Example: the keys [B, C] among the blocks [A, B] with counts [1, 7] give [7, 0].
    """
    wanted = np.asarray(keys, dtype=BLOCK_DTYPE)
    places = np.minimum(np.searchsorted(blocks, wanted), len(blocks) - 1)
    return np.where(blocks[places] == wanted, counts[places], 0)


def substance_documentation(substances: np.ndarray, articles: np.ndarray) -> np.ndarray:
    return np.log1p(np.asarray(substances, dtype=np.float64)) + np.log1p(np.asarray(articles, dtype=np.float64))
