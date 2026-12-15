
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors


def exact_mass(smiles: str) -> float | None:
    """The monoisotopic mass of `smiles` in Da, or None when RDKit can't read it. Quercetin: 302.042653."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None
    return Descriptors.ExactMolWt(molecule)
