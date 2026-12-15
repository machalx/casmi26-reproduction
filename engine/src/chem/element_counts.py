"""How many atoms of each element a structure has, hydrogens included."""

from collections import Counter

from rdkit import Chem, rdBase


def element_counts(smiles: str) -> dict[str, int] | None:
    """The atoms of `smiles` by element, implicit hydrogens counted, or None when RDKit can't read it.

    Ethanol `CCO`: {"C": 2, "O": 1, "H": 6}.
    """
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None
    counts: Counter[str] = Counter()
    for atom in molecule.GetAtoms():
        counts[atom.GetSymbol()] += 1
        counts["H"] += atom.GetTotalNumHs()
    return {element: count for element, count in counts.items() if count}
