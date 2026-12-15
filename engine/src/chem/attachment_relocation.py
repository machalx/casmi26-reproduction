"""Move one non-ring attachment within a connected molecule."""

from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.chem.fragment_crossover import parent_drawing


def attachment_relocations(smiles: str) -> set[str]:
    """Return sanitized, formula-preserving placements of one existing attached piece."""
    drawing = parent_drawing(smiles)
    if drawing is None:
        return set()
    canonical, formula = drawing
    original = Chem.MolFromSmiles(canonical)
    products = set()
    with rdBase.BlockLogs():
        for bond in original.GetBonds():
            if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            cut = Chem.RWMol(original)
            cut.RemoveBond(left, right)
            pieces = Chem.GetMolFrags(cut)
            for old, keep in ((left, right), (right, left)):
                anchor = next(part for part in pieces if old in part)
                for new in anchor:
                    if new == old or original.GetAtomWithIdx(new).GetTotalNumHs() == 0:
                        continue
                    candidate = Chem.RWMol(cut)
                    candidate.AddBond(keep, new, Chem.BondType.SINGLE)
                    if Chem.SanitizeMol(candidate, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
                        continue
                    if CalcMolFormula(candidate) == formula:
                        products.add(Chem.MolToSmiles(candidate))
    products.discard(canonical)
    return products
