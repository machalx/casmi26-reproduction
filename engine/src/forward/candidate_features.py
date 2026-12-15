
import numpy as np
from pydantic import ConfigDict
from rdkit import Chem, rdBase

from src.chem.datamodels import FragmentSet
from src.chem.structure_fragments import fragment_set_of, two_bond_fragment_set
from src.common.datamodels import FrozenModel
from src.graph.datamodels import StructureGraph
from src.graph.features import ELEMENTS, structure_graph

# A fragment's formula as the generator reads it: its counts of these elements, of other heavy atoms and of hydrogens,
# each over 10, its mass over 500 and whether one or two bonds cut it out.
FORMULA_ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I")
if ELEMENTS[: len(FORMULA_ELEMENTS)] != FORMULA_ELEMENTS:
    raise RuntimeError("FORMULA_ELEMENTS must remain a prefix of graph ELEMENTS")
FORMULA_FEATURES = len(FORMULA_ELEMENTS) + 1 + 1 + 1 + 2
MAX_ATOMS = 96


class CandidateFeatures(FrozenModel):
    """One structure's graph and fragment set, with what each fragment's state is built from."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    graph: StructureGraph
    fragments: FragmentSet
    formula: np.ndarray  # [F, FORMULA_FEATURES]
    # For each fragment's up to two cut bonds: the end inside the fragment, the end outside, the bond's kind and ring.
    cut_kept: np.ndarray  # [F, 2], -1 after the last cut bond
    cut_lost: np.ndarray
    cut_codes: np.ndarray
    cut_rings: np.ndarray


def fragment_element_counts(features: CandidateFeatures, elements: tuple[str, ...]) -> np.ndarray:
    """Each fragment's count of `elements` (of `FORMULA_ELEMENTS`), read back from its formula features.
    Example: `("C", "N", "O")` for a fragment C15H9O7 gives (15, 0, 7)."""
    columns = [FORMULA_ELEMENTS.index(element) for element in elements]
    return np.rint(features.formula[:, columns] * 10.0).astype(np.int64)


def molecule_element_counts(molecule: Chem.Mol, fragments: FragmentSet, elements: tuple[str, ...]) -> np.ndarray:
    """Each fragment's count of `elements`, from the parsed molecule its fragment set was made of: what
    `fragment_element_counts` reads back from the features, for a caller that has none yet (a synthetic record)."""
    symbols = np.array([atom.GetSymbol() for atom in molecule.GetAtoms()], dtype=object)
    of_element = np.stack([symbols == element for element in elements], axis=1).astype(np.int64)
    return fragments.members.astype(np.int64) @ of_element


def candidate_features(
    smiles: str, max_bonds: int = 2, max_atoms: int = MAX_ATOMS, tree_fragments: bool = False
) -> CandidateFeatures | None:
    """None for a structure RDKit can't read, without a fragment, or of more than `max_atoms` heavy atoms. With
    `tree_fragments` the fragment set is cut from one spanning tree (`two_bond_fragment_set`): the same features,
    for two bonds only."""
    if tree_fragments and max_bonds != 2:
        raise ValueError(f"the tree cut gives the fragments of two bonds, not of {max_bonds}")
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or not 0 < molecule.GetNumAtoms() <= max_atoms:
        return None
    if tree_fragments:
        fragments = two_bond_fragment_set(molecule, max_atoms)
    else:
        fragments = fragment_set_of(molecule, max_bonds, max_atoms)
    if fragments is None or fragments.fragment_count == 0:
        return None
    return features_of(molecule, fragments)


def features_of(molecule: Chem.Mol, fragments: FragmentSet) -> CandidateFeatures:
    """The features of `molecule` with its fragment set (made from the same SMILES, so in the same atom order)."""
    graph = structure_graph(molecule)
    other_col = len(FORMULA_ELEMENTS)
    atom_count = graph.atom_count
    elements = np.zeros((atom_count, other_col + 1), dtype=np.float64)
    if atom_count:
        elements[np.arange(atom_count), np.minimum(graph.atom_features[:, 0], other_col)] = 1.0
    members = fragments.members.astype(np.float64)
    broken = fragments.bonds_broken
    formula = np.concatenate(
        [
            members @ elements / 10.0,
            fragments.hydrogens[:, None] / 10.0,
            fragments.masses[:, None] / 500.0,
            np.stack([broken == 1, broken == 2], axis=1),
        ],
        axis=1,
    ).astype(np.float32)
    cut = fragments.cut_bonds
    if len(cut):
        present = cut >= 0
        safe = np.where(present, cut, 0)
        begins = graph.bond_atoms[safe, 0]
        ends = graph.bond_atoms[safe, 1]
        rows = np.arange(len(cut))[:, None]
        begin_inside = fragments.members[rows, begins]
        cut_kept = np.where(present, np.where(begin_inside, begins, ends), -1)
        cut_lost = np.where(present, np.where(begin_inside, ends, begins), -1)
        cut_codes = np.where(present, graph.bond_codes[safe], 0)
        cut_rings = np.where(present, graph.bond_rings[safe], 0)
    else:
        empty = np.zeros(cut.shape, dtype=np.int64)
        cut_kept = np.full(cut.shape, -1, dtype=np.int64)
        cut_lost = np.full(cut.shape, -1, dtype=np.int64)
        cut_codes = empty
        cut_rings = empty.copy()
    return CandidateFeatures(
        graph=graph,
        fragments=fragments,
        formula=formula,
        cut_kept=cut_kept,
        cut_lost=cut_lost,
        cut_codes=cut_codes,
        cut_rings=cut_rings,
    )
