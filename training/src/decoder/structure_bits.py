
from collections.abc import Sequence

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


def structure_bits(
    smiles: Sequence[str], places: int = 128, radius: int = 2, size: int = 4096
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """For each of `smiles`: its set bits (a row of `places`, int16, ascending, -1 after the last; the highest dropped
    when it has more), how many bits it has in all, and its formula. A structure RDKit can't read has no bit and the
    formula ""."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=size)
    bits = np.full((len(smiles), places), -1, dtype=np.int16)
    counts = np.zeros(len(smiles), dtype=np.int16)
    formulas = []
    for row, text in enumerate(smiles):
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(text)
        if molecule is None or molecule.GetNumAtoms() == 0:
            formulas.append("")
            continue
        on = sorted(generator.GetFingerprint(molecule).GetOnBits())
        counts[row] = len(on)
        bits[row, : min(len(on), places)] = on[:places]
        formulas.append(CalcMolFormula(molecule))
    return bits, counts, formulas
