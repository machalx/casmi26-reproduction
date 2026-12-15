
import numpy as np
from rdkit import Chem

from src.graph.datamodels import StructureGraph

ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se")
_ELEMENT_INDEX = {element: index for index, element in enumerate(ELEMENTS)}
_OTHER_ELEMENT = len(ELEMENTS)
# Each atom feature's number of values; the last value of each catches whatever is larger or unknown.
ATOM_FEATURE_SIZES = (
    len(ELEMENTS) + 1,  # the element
    5,  # the formal charge, from -2 to +2
    2,  # aromatic
    5,  # hydrogens, 0 to 4
    6,  # heavy neighbours, 0 to 5
    2,  # in a ring
)
# 0 is no bond; then single, double, triple, aromatic and any other.
BOND_KINDS = 6
_BOND_CODES = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}
# Distances above this share one value, and two atoms of different pieces (a salt) one more.
MAX_DISTANCE = 8
DISTANCE_VALUES = MAX_DISTANCE + 2


def bond_code(bond: Chem.Bond) -> int:
    return _BOND_CODES.get(bond.GetBondType(), BOND_KINDS - 1)


def structure_graph(molecule: Chem.Mol) -> StructureGraph:
    """The graph of `molecule`'s heavy atoms, in RDKit's atom order."""
    element_index = _ELEMENT_INDEX.get
    other_element = _OTHER_ELEMENT
    atom_features = np.array(
        [
            (
                element_index(atom.GetSymbol(), other_element),
                max(-2, min(2, atom.GetFormalCharge())) + 2,
                int(atom.GetIsAromatic()),
                min(atom.GetTotalNumHs(), 4),
                min(atom.GetDegree(), 5),
                int(atom.IsInRing()),
            )
            for atom in molecule.GetAtoms()
        ],
        dtype=np.int64,
    ).reshape(-1, len(ATOM_FEATURE_SIZES))
    bonds = list(molecule.GetBonds())
    get_bond_code = _BOND_CODES.get
    other_bond = BOND_KINDS - 1
    bond_atoms = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in bonds], dtype=np.int64).reshape(-1, 2)
    bond_codes = np.array([get_bond_code(b.GetBondType(), other_bond) for b in bonds], dtype=np.int64)
    bond_rings = np.array([int(b.IsInRing()) for b in bonds], dtype=np.int64)
    distances = Chem.GetDistanceMatrix(molecule)
    unreachable = distances >= 1e7
    distances = np.minimum(distances, MAX_DISTANCE).astype(np.int64)
    distances[unreachable] = MAX_DISTANCE + 1
    return StructureGraph(
        atom_features=atom_features,
        bond_atoms=bond_atoms,
        bond_codes=bond_codes,
        bond_rings=bond_rings,
        distances=distances,
    )
