
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from pydantic import ConfigDict

from src.common.datamodels import FrozenModel

# A structure with fewer near isomers keeps the draw of `SameFormulaRivals` alone.
FEWEST_NEAR_ISOMERS = 2
# The near table's columns: each training structure's near isomers, nearest first (`place` 0 the nearest), each a
# row of `structures`; and the near isomers themselves.
RIVAL_COLUMNS = ["true_key", "place", "near", "tanimoto", "differing_bits"]
STRUCTURE_COLUMNS = ["key", "smiles", "connectivity_key", "source"]
# True rows compared at a time in `nearest_by_tanimoto`.
TRUE_ROWS_AT_A_TIME = 1024


class NearIsomerTable(FrozenModel):
    """A near table (`fingerprint near-isomers`): `rivals` (`RIVAL_COLUMNS`), `structures` (`STRUCTURE_COLUMNS`, a
    row each near isomer, `near` its place), their set bits as compressed rows (structure i's bits are
    `bit_indices[bit_starts[i] : bit_starts[i + 1]]`), the fingerprint's size, and what the build counted."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rivals: pd.DataFrame
    structures: pd.DataFrame
    bit_starts: np.ndarray
    bit_indices: np.ndarray
    fingerprint_size: int
    about: dict


def nearest_by_tanimoto(
    true_bits: np.ndarray, nominee_bits: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, kept = len(true_bits), min(count, len(nominee_bits))
    places = np.full((rows, count), -1, dtype=np.int64)
    tanimoto = np.zeros((rows, count), dtype=np.float32)
    differing = np.zeros((rows, count), dtype=np.int32)
    if rows == 0 or kept == 0:
        return places, tanimoto, differing
    nominees = torch.as_tensor(np.asarray(nominee_bits), dtype=torch.float32)
    nominee_counts = nominees.sum(dim=1)
    for start in range(0, rows, TRUE_ROWS_AT_A_TIME):
        trues = torch.as_tensor(np.asarray(true_bits[start : start + TRUE_ROWS_AT_A_TIME]), dtype=torch.float32)
        shared = trues @ nominees.T
        either = trues.sum(dim=1, keepdim=True) + nominee_counts[None, :]
        apart = either - 2 * shared
        similarity = (shared / (either - shared).clamp_min(1.0)).masked_fill(apart == 0, -1.0)
        values, found = similarity.topk(kept, dim=1)
        found_apart = apart.gather(1, found)
        real = values >= 0
        block = slice(start, start + len(trues))
        places[block, :kept] = torch.where(real, found, -1).numpy()
        tanimoto[block, :kept] = torch.where(real, values, 0.0).numpy()
        differing[block, :kept] = torch.where(real, found_apart, 0.0).round().int().numpy()
    return places, tanimoto, differing


def kept_near_isomers(
    candidates: Sequence[int],
    true_connectivity_key: str | None,
    connectivity_keys: Sequence[str | None] | Mapping[int, str | None],
    forbidden_connectivity_keys: set[str],
    count: int,
) -> list[int]:
    """The first `count` of `candidates` (places into `connectivity_keys`, nearest first) that may be shown as a wrong
    structure: none of the true structure's connectivity key, none without a key, and none of a forbidden one (a
    validation or tuning structure's, so that no tautomer of one is shown either).

    Example: candidates 0, 1, 2, 3 with keys A (the true one), B, C (a tuning structure's) and D: 1 and 3."""
    kept = []
    for candidate in candidates:
        key = connectivity_keys[candidate]
        if key is None or key == true_connectivity_key or key in forbidden_connectivity_keys:
            continue
        kept.append(int(candidate))
        if len(kept) == count:
            break
    return kept


def dense_bits(bit_starts: np.ndarray, bit_indices: np.ndarray, rows: np.ndarray, size: int) -> np.ndarray:
    """The bits (len(rows), size) of `rows`, from compressed rows of set bits (`NearIsomerTable`)."""
    found = np.zeros((len(rows), size), dtype=bool)
    for position, row in enumerate(np.asarray(rows)):
        found[position, bit_indices[bit_starts[row] : bit_starts[row + 1]]] = True
    return found


def compressed_bits(set_bits: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compressed rows (starts, indices) of each structure's set bits (`NearIsomerTable`)."""
    lengths = np.array([len(bits) for bits in set_bits], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    indices = np.concatenate([np.asarray(bits, dtype=np.int16) for bits in set_bits]) if len(set_bits) else []
    return starts, np.asarray(indices, dtype=np.int16)


class NearIsomerRivals:
    """For each of a trainer's structures (codes), its near isomers from a near table, on the device, and their draw.
    A near isomer that is itself one of the trainer's structures carries that code, so that it is kept once when the
    draw of `SameFormulaRivals` draws it too."""

    def __init__(self, table: NearIsomerTable, structure_keys: Sequence[str], device: torch.device):
        """`structure_keys`: the trainer's structure of each code (`inchikey14`). A code the table does not name has
        no near isomer; a near isomer is identified by its `inchikey14` among `structure_keys`."""
        self.size = table.fingerprint_size
        self.device = device
        # The table's content hash, for the training's identity (`NearIsomerTableRepository`).
        self.content_hash = table.about.get("sha256")
        code_of = {str(key): code for code, key in enumerate(structure_keys)}
        rivals = table.rivals
        width = int(rivals["place"].max()) + 1 if len(rivals) else 1
        places = np.full((len(structure_keys), width), -1, dtype=np.int64)
        codes = rivals["true_key"].astype(str).map(code_of)
        named = codes.notna().to_numpy()
        places[codes[named].astype(np.int64).to_numpy(), rivals["place"].to_numpy()[named]] = rivals["near"].to_numpy()[
            named
        ]
        self.places = places
        self.counts = (places >= 0).sum(axis=1)
        near_codes = np.array(table.structures["key"].astype(str).map(code_of).fillna(-1).astype(np.int64))
        self._places_t = torch.as_tensor(places, device=device)
        self._counts_t = torch.as_tensor(self.counts, device=device)
        self._near_codes_t = torch.as_tensor(near_codes, device=device)
        self._starts_t = torch.as_tensor(table.bit_starts, dtype=torch.long, device=device)
        self._indices_t = torch.as_tensor(table.bit_indices.astype(np.int64), device=device)

    def structures_with_near(self, structures: np.ndarray) -> int:
        """How many of `structures` (distinct codes) have at least `FEWEST_NEAR_ISOMERS` near isomers."""
        return int((self.counts[np.unique(structures)] >= FEWEST_NEAR_ISOMERS).sum())

    def has_near(self, structures: torch.Tensor) -> torch.Tensor:
        """Whether each of `structures` (codes on the device) draws near isomers: at least `FEWEST_NEAR_ISOMERS`."""
        return self._counts_t[structures] >= FEWEST_NEAR_ISOMERS

    def draw(
        self, structures: torch.Tensor, count: int, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Up to `count` near isomers of each of `structures` (codes on the device), drawn without repeat: their bits
        (rows, `count`, size; bool), which are kept, and each one's trainer code (-1 for none or not kept)."""
        places = self._places_t[structures]
        if places.shape[1] < count:
            places = torch.nn.functional.pad(places, (0, count - places.shape[1]), value=-1)
        order = torch.rand(places.shape, device=self.device, generator=generator).masked_fill(places < 0, -1.0)
        chosen = places.gather(1, order.topk(count, dim=1).indices)
        kept = chosen >= 0
        near = chosen.clamp_min(0)
        bits = self.dense(near) & kept[..., None]
        return bits, kept, self._near_codes_t[near].masked_fill(~kept, -1)

    def dense(self, near: torch.Tensor) -> torch.Tensor:
        """The bits (`near`'s shape, size; bool) of the near isomers `near` (rows of the table's `structures`)."""
        flat = near.reshape(-1)
        starts = self._starts_t[flat]
        lengths = self._starts_t[flat + 1] - starts
        rows = torch.repeat_interleave(torch.arange(len(flat), device=self.device), lengths)
        offsets = torch.arange(len(rows), device=self.device) - torch.repeat_interleave(
            lengths.cumsum(0) - lengths, lengths
        )
        bits = torch.zeros((len(flat), self.size), dtype=torch.bool, device=self.device)
        bits[rows, self._indices_t[starts[rows] + offsets]] = True
        return bits.reshape(*near.shape, self.size)


def kept_at_most(kept: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    """`kept` (rows, places; bool) with at most `count` kept places left in each row, chosen at random among the kept.

    Example: a row (True, True, False, True) and `count` 2 keeps two of places 0, 1 and 3."""
    if count >= kept.shape[1]:
        return kept
    order = torch.rand(kept.shape, device=kept.device, generator=generator).masked_fill(~kept, -1.0)
    chosen = torch.zeros_like(kept).scatter(1, order.topk(count, dim=1).indices, True)
    return kept & chosen
