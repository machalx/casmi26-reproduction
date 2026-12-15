
import numpy as np
import torch

# The value a key takes for a bit that is not to be shown: above every drawn key, which lies in [0, 1).
_NOT_SHOWN = 2.0


def dense_bits(set_positions: torch.Tensor, size: int) -> torch.Tensor:
    """Rows of bits (rows, `size`, bool) from rows of set positions (`StructureFingerprinter.set_bits`: padded with
    `size`). Example with size 4: [[1, 3], [2, 4]] gives [[F, T, F, T], [F, F, T, F]]."""
    found = torch.zeros((len(set_positions), size + 1), dtype=torch.bool, device=set_positions.device)
    found.scatter_(1, set_positions.long(), True)
    return found[:, :size]


def shown_mask(shown_positions: torch.Tensor, size: int) -> torch.Tensor:
    """Which of `size` bits each row shows (rows, `size`, bool), from its padded positions (-1 after the last)."""
    places = torch.where(shown_positions >= 0, shown_positions, torch.full_like(shown_positions, size))
    return dense_bits(places, size)


def first_positions(shown: torch.Tensor, keys: torch.Tensor, limit: int) -> torch.Tensor:
    """The positions of each row's bits in `shown` in the order of their `keys` (lowest first), at most `limit` of
    them, padded with -1 (rows, the most any row shows, at most `limit`)."""
    width = min(int(shown.sum(dim=1).max()) if len(shown) else 0, limit)
    if width == 0:
        return torch.full((len(shown), 0), -1, dtype=torch.long, device=shown.device)
    ordered = torch.where(shown, keys.float(), torch.full_like(keys, _NOT_SHOWN, dtype=torch.float32))
    values, order = torch.topk(ordered, width, dim=1, largest=False, sorted=True)
    return torch.where(values < _NOT_SHOWN, order, torch.full_like(order, -1))


def drawn_shown(
    bits: torch.Tensor, shares: torch.Tensor, limit: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """The bits a training example is shown: each set bit of a row of `bits` (rows, size, bool) with the chance of
    that row's `shares`, at most `limit` of them (the first of the draw), as padded positions."""
    keys = torch.rand(bits.shape, device=bits.device, generator=generator)
    return first_positions(bits & (keys < shares[:, None]), keys, limit)


def fixed_orders(halves: int, size: int, seed: int) -> np.ndarray:
    """`halves` orders of the `size` bit positions, drawn once by `seed`: row h holds each position's place in the h-th
    order (`half_shown`'s keys)."""
    randomness = np.random.default_rng(seed)
    found = np.empty((halves, size), dtype=np.int64)
    for half in range(halves):
        found[half, randomness.permutation(size)] = np.arange(size)
    return found


def half_shown(bits: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    """The fixed half of each row's set bits (rows, size, bool) that a reading shows: the first half (rounded down) of
    them in the order whose place of each position is `places` (size,), as padded positions. A structure of one bit
    shows none."""
    counts = bits.sum(dim=1) // 2
    width = int(counts.max()) if len(bits) else 0
    if width == 0:
        return torch.full((len(bits), 0), -1, dtype=torch.long, device=bits.device)
    ordered = torch.where(bits, places[None, :].expand_as(bits), torch.full_like(bits, len(places), dtype=torch.long))
    _, order = torch.sort(ordered, dim=1, stable=True)
    order = order[:, :width]
    kept = torch.arange(width, device=bits.device)[None, :] < counts[:, None]
    return torch.where(kept, order, torch.full_like(order, -1))
