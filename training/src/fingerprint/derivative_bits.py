
from collections.abc import Sequence

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator

# The count of a structure RDKit can't read.
UNREADABLE = -1


def sparse_morgan_bits(
    smiles: Sequence[str], radius: int = 2, size: int = 4096
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For `smiles`: each structure's count of set bits (int16, `UNREADABLE` for one RDKit can't read), the offsets
    of its bits in the flat array (int64, one more than the structures, from 0) and the flat array of bit numbers
    (uint16, ascending within a structure)."""
    if size > np.iinfo(np.uint16).max + 1:
        raise ValueError(f"{size} bits do not fit the uint16 bit numbers")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=size)
    counts = np.zeros(len(smiles), dtype=np.int16)
    found: list[np.ndarray] = []
    with rdBase.BlockLogs():
        for row, text in enumerate(smiles):
            molecule = Chem.MolFromSmiles(text)
            if molecule is None or molecule.GetNumAtoms() == 0:
                counts[row] = UNREADABLE
                continue
            on_bits = np.fromiter(generator.GetFingerprint(molecule).GetOnBits(), dtype=np.uint16)
            counts[row] = len(on_bits)
            found.append(on_bits)
    offsets = np.zeros(len(smiles) + 1, dtype=np.int64)
    np.cumsum(np.maximum(counts, 0), out=offsets[1:])
    bits = np.concatenate(found) if found else np.zeros(0, dtype=np.uint16)
    return counts, offsets, bits
