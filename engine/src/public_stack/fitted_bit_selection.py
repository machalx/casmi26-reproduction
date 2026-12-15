
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from src.chem.fingerprint import StructureFingerprinter
from src.public_stack.selected_fingerprint import FIRST_BLOCK_BITS, FIRST_BLOCK_RADIUS, RAW_BITS, SelectedFingerprint


@lru_cache(maxsize=1)
def _full_layout() -> SelectedFingerprint:
    return SelectedFingerprint(np.arange(RAW_BITS))


def pack_structures(smiles: Sequence[str], *, morgan: StructureFingerprinter | None = None) -> np.ndarray:
    """One raw packed fingerprint per structure, optionally reading radius-two bits from the lookup's cache."""
    if morgan is not None and (morgan.radius, morgan.size) != (FIRST_BLOCK_RADIUS, FIRST_BLOCK_BITS):
        raise ValueError("The fingerprint first block needs radius-two Morgan with 4,096 positions")
    packed = np.empty((len(smiles), (RAW_BITS + 7) // 8), dtype=np.uint8)
    layout = _full_layout()
    morgan_bits = morgan.on_bits(smiles) if morgan is not None else (None,) * len(smiles)
    for i, (structure, on_bits) in enumerate(zip(smiles, morgan_bits, strict=True)):
        first_block = None
        if on_bits is not None:
            first_block = np.zeros(FIRST_BLOCK_BITS, dtype=np.uint8)
            first_block[on_bits] = 1
        bits = layout.raw_bits(structure, first_block=first_block)
        if bits is None:
            raise ValueError(f"Cannot calculate all seven fingerprints for {structure!r}")
        packed[i] = np.packbits(bits)
    return packed


def frequent_positions(packed_fit: np.ndarray) -> np.ndarray:
    """Keep raw positions set in 0.5% to 99.5% of the supplied distinct fit structures, inclusive."""
    if packed_fit.ndim != 2 or packed_fit.shape[1] != (RAW_BITS + 7) // 8 or packed_fit.dtype != np.uint8:
        raise ValueError("Expected packed raw seven-block fingerprints")
    if len(packed_fit) == 0:
        raise ValueError("Bit selection needs training structures")
    counts = np.zeros(RAW_BITS, dtype=np.int64)
    for start in range(0, len(packed_fit), 512):
        bits = np.unpackbits(packed_fit[start : start + 512], axis=1, count=RAW_BITS)
        counts += bits.sum(axis=0, dtype=np.int64)
    selected = np.flatnonzero((counts * 200 >= len(packed_fit)) & (counts * 200 <= 199 * len(packed_fit)))
    if not len(selected):
        raise ValueError("No fingerprint bit met the fit frequency limits")
    return selected


def selected_set_bits(packed: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """The fit trainer reads positions in the selected layout, padded by its width."""
    chunks = []
    for start in range(0, len(packed), 512):
        bits = np.unpackbits(packed[start : start + 512], axis=1, count=RAW_BITS)[:, selected]
        chunks.extend(np.flatnonzero(row).astype(np.uint16) for row in bits)
    padded = np.full((len(chunks), max(map(len, chunks), default=0)), len(selected), dtype=np.uint16)
    for i, row in enumerate(chunks):
        padded[i, : len(row)] = row
    return padded
