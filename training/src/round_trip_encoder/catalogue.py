
import numpy as np
import torch

# The bands of differing bits between a wrong structure and the true one (section 3): 1 to 8, 9 to 16, 17 to 32, 33
# and more.
BAND_EDGES = (8, 16, 32)
BAND_NAMES = ("1-8", "9-16", "17-32", "33+")


def differing_bit_band(differing: np.ndarray) -> np.ndarray:
    """Each count of differing bits' band (0 to 3). Example: 8 is band 0, 9 band 1, 33 band 3."""
    return np.searchsorted(np.asarray(BAND_EDGES), np.asarray(differing), side="left")


def compressed_set_bits(set_bits: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compressed rows (starts, indices) of each structure's set bits."""
    lengths = np.array([len(bits) for bits in set_bits], dtype=np.int64)
    starts = np.zeros(len(set_bits) + 1, dtype=np.int64)
    np.cumsum(lengths, out=starts[1:])
    indices = np.concatenate([np.asarray(bits, dtype=np.int16) for bits in set_bits]) if set_bits else []
    return starts, np.asarray(indices, dtype=np.int16)


class StructureCatalogue:
    """The catalogue's bits and formulas on `device`."""

    def __init__(
        self,
        bit_starts: np.ndarray,
        bit_indices: np.ndarray,
        formula_ids: np.ndarray,
        formula_counts: np.ndarray,
        fingerprint_size: int,
        device: torch.device,
    ):
        """`formula_ids`: each structure's formula, a row of `formula_counts` (formulas by `FORMULA_COLUMNS`)."""
        self.device = device
        self.size = fingerprint_size
        self.starts = torch.as_tensor(np.asarray(bit_starts, dtype=np.int64), device=device)
        # int32 on the device (part 2's rows double the catalogue); read back as int64 a batch at a time.
        self.indices = torch.as_tensor(np.asarray(bit_indices).astype(np.int32), device=device)
        self.formula_ids = torch.as_tensor(np.array(formula_ids, dtype=np.int64), device=device)
        self.formula_counts = torch.as_tensor(np.asarray(formula_counts, dtype=np.float32), device=device)

    def __len__(self) -> int:
        return len(self.formula_ids)

    def bag_inputs(self, structures: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """For `structures` (catalogue places, flat): their set bits as one flat list, each one's offset in it and
        each one's count, as `StructureSide` reads them."""
        starts = self.starts[structures]
        counts = self.starts[structures + 1] - starts
        offsets = torch.zeros_like(counts)
        if len(counts) > 1:
            offsets[1:] = counts.cumsum(0)[:-1]
        within = torch.arange(int(counts.sum()), device=self.device) - torch.repeat_interleave(offsets, counts)
        flat = self.indices[torch.repeat_interleave(starts, counts) + within].long()
        return flat, offsets, counts

    def dense_bits(self, structures: torch.Tensor) -> torch.Tensor:
        """The bits (len(structures), size) of `structures` (flat), as floats of 0 and 1."""
        flat, _, counts = self.bag_inputs(structures)
        rows = torch.repeat_interleave(torch.arange(len(structures), device=self.device), counts)
        found = torch.zeros((len(structures), self.size), device=self.device)
        found[rows, flat] = 1.0
        return found

    def counts_of(self, structures: torch.Tensor) -> torch.Tensor:
        """The formula counts (len(structures), `FORMULA_COLUMNS`) of `structures`."""
        return self.formula_counts[self.formula_ids[structures]]
