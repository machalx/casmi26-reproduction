
from itertools import combinations

import numpy as np
from rdkit import Chem, rdBase

from src.chem.adduct import ELECTRON, HYDROGEN, POTASSIUM, PROTON, SODIUM
from src.chem.datamodels import FragmentSet

# What an adduct leaves on a fragment as its charge, as a mass. A proton for the ions that are a protonated molecule
# or fall back to one (ammonium loses ammonia, the water losses are fragments already); the metal for a metal
# adduct, which stays on the fragment; a proton taken away for the negative ions (formate loses formic acid,
# chloride loses hydrogen chloride). An adduct that is not here gives no fragment ions.
CHARGE_CARRIER = {
    "[M+H]+": PROTON,
    "[M+NH4]+": PROTON,
    "[M-H2O+H]+": PROTON,
    "[M-2H2O+H]+": PROTON,
    "[M+Na]+": SODIUM - ELECTRON,
    "[M+K]+": POTASSIUM - ELECTRON,
    "[M-H]-": -PROTON,
    "[M-H2O-H]-": -PROTON,
    "[M+CH2O2-H]-": -PROTON,
    "[M+Cl]-": -PROTON,
}
# Masses nearer than this are one fragment mass.
MASS_DECIMALS = 5
# numpy sums an array of up to this many numbers in 8 running sums (`_numpy_sums`); a longer one it splits in halves.
NUMPY_PAIRWISE_BLOCK = 128


def structure_fragments(smiles: str, max_bonds: int = 2) -> tuple[np.ndarray, np.ndarray] | None:
    """The distinct neutral masses of the fragments of `smiles` that up to `max_bonds` broken bonds cut out, by
    increasing mass, and for each the fewest bonds that give it; the whole structure is there at 0 bonds. None for a
    structure RDKit can't read.

    Example: propan-1-ol with one bond gives 7 masses: OH 17.00274, CH3 15.02348, CH2OH 31.01839, CH3CH2 29.03913,
    CH2CH2OH 45.03404, CH3CH2CH2 43.05478 at 1 bond, and the whole 60.05751 at 0.
    """
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None
    atom_masses, _ = _atom_masses(molecule)
    fewest = _fragments_by_members(molecule, max_bonds)
    atom_count = molecule.GetNumAtoms()
    whole = (1 << atom_count) - 1
    members = [whole, *fewest]
    masses = np.array(
        [atom_masses[[atom for atom in range(atom_count) if (bits >> atom) & 1]].sum() for bits in members]
    )
    costs = np.array([0, *(len(cut) for cut in fewest.values())], dtype=np.int8)
    return _distinct_masses(masses, costs)


def two_bond_structure_fragments(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    """`structure_fragments(smiles, 2)` to the last bit, from one spanning tree instead of every pair of bonds (about     17 times faster: 0.45 ms against 7.5 ms on PubChem's window structures)."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None
    atom_masses, _ = _atom_masses(molecule)
    atom_count = molecule.GetNumAtoms()
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()]
    fewest = _pieces_by_one_or_two_bonds(atom_count, bonds)
    members = [(1 << atom_count) - 1, *fewest]
    costs = np.array([0, *fewest.values()], dtype=np.int8)
    return _distinct_masses(_member_masses(members, atom_masses), costs)


def two_bond_pieces(molecule: Chem.Mol) -> dict[int, int]:
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()]
    return _pieces_by_one_or_two_bonds(molecule.GetNumAtoms(), bonds)


def two_bond_piece_masses(molecule: Chem.Mol) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Atom masks, boundary cut counts and neutral masses before grouping isobaric pieces."""
    pieces = two_bond_pieces(molecule)
    masks = list(pieces)
    masses, _ = _atom_masses(molecule)
    return masks, np.array(list(pieces.values()), dtype=np.int8), _member_masses(masks, masses)


def _pieces_by_one_or_two_bonds(atom_count: int, bonds: list[tuple[int, int]]) -> dict[int, int]:
    """Each piece one or two broken bonds cut out, as a bit a member atom, with the fewest bonds that cut it: the     pieces of `_fragments_by_members(molecule, 2)` with the length of each one's cut."""
    neighbours: list[list[tuple[int, int]]] = [[] for _ in range(atom_count)]
    for index, (begin, end) in enumerate(bonds):
        neighbours[begin].append((end, index))
        neighbours[end].append((begin, index))
    parent_bond = [-1] * atom_count
    part_of = [-1] * atom_count
    parts: list[int] = []
    found: list[int] = []
    for root in range(atom_count):
        if part_of[root] >= 0:
            continue
        part = len(parts)
        part_of[root] = part
        stack, mask = [root], 0
        while stack:
            atom = stack.pop()
            found.append(atom)
            mask |= 1 << atom
            for other, index in neighbours[atom]:
                if part_of[other] < 0:
                    part_of[other] = part
                    parent_bond[other] = index
                    stack.append(other)
        parts.append(mask)
    tree_bonds = {index for index in parent_bond if index >= 0}
    # The exclusive or of the bits of the bonds off the tree at each atom, then over its subtree: a tree bond's label
    # is its lower atom's, since a bond off the tree with both ends below it is counted twice and cancels.
    label_below = [0] * atom_count
    subtree = [1 << atom for atom in range(atom_count)]
    off_tree_bits = 0
    groups: dict[int, tuple[list[int], list[int]]] = {}
    for index, (begin, end) in enumerate(bonds):
        if index not in tree_bonds:
            bit = 1 << off_tree_bits
            off_tree_bits += 1
            label_below[begin] ^= bit
            label_below[end] ^= bit
            groups[bit] = ([], [index])
    bridges: list[int] = []
    # A child is found after its parent, so the reverse order reaches every child before its parent.
    for atom in reversed(found):
        index = parent_bond[atom]
        if index < 0:
            continue
        begin, end = bonds[index]
        parent = end if begin == atom else begin
        label_below[parent] ^= label_below[atom]
        subtree[parent] |= subtree[atom]
        if label_below[atom] == 0:
            bridges.append(atom)
        else:
            groups.setdefault(label_below[atom], ([], []))[0].append(atom)
    fewest: dict[int, int] = {}
    for child in bridges:
        fewest[subtree[child]] = 1
        fewest[parts[part_of[child]] & ~subtree[child]] = 1
    for first in range(len(bridges)):
        for second in range(first + 1, len(bridges)):
            one, other = bridges[first], bridges[second]
            if part_of[one] != part_of[other]:
                continue
            fewest.setdefault(_between(subtree[one], subtree[other], parts[part_of[one]]), 2)
    for children, off_tree in groups.values():
        if len(children) + len(off_tree) < 2:
            continue
        part = parts[part_of[children[0]]]
        for first, child in enumerate(children):
            if off_tree:
                fewest.setdefault(subtree[child], 2)
                fewest.setdefault(part & ~subtree[child], 2)
            for other in children[first + 1 :]:
                piece = _cut_pair_piece(subtree[child], subtree[other])
                fewest.setdefault(piece, 2)
                fewest.setdefault(part & ~piece, 2)
    return fewest


def _between(below_one: int, below_other: int, part: int) -> int:
    """The piece between two bridges of a part, given the subtrees below them: the one that touches both."""
    if below_one & below_other == below_other:
        return below_one & ~below_other
    if below_one & below_other == below_one:
        return below_other & ~below_one
    return part & ~below_one & ~below_other


def _cut_pair_piece(below_one: int, below_other: int) -> int:
    """One of the two pieces two tree bonds of equal label cut out, given the subtrees below them: the ring between
    them when one subtree holds the other, else both subtrees (the bonds off the tree join them, and nothing else)."""
    if below_one & below_other == below_other:
        return below_one & ~below_other
    if below_one & below_other == below_one:
        return below_other & ~below_one
    return below_one | below_other


def _member_masses(members: list[int], atom_masses: np.ndarray) -> np.ndarray:
    """Each member set's mass as `atom_masses[atoms].sum()` gives it (the atoms in increasing order), bit for bit."""
    atom_count = len(atom_masses)
    width = (atom_count + 7) // 8
    packed = np.frombuffer(b"".join(bits.to_bytes(width, "little") for bits in members), dtype=np.uint8)
    matrix = np.unpackbits(packed.reshape(len(members), width), axis=1, bitorder="little")[:, :atom_count] == 1
    sizes = matrix.sum(axis=1)
    rows, atoms = np.nonzero(matrix)
    # Each set's atoms' masses moved to the left, in increasing order of atom.
    compressed = np.zeros((len(members), int(sizes.max()) if len(members) else 0))
    compressed[rows, (np.cumsum(matrix, axis=1) - 1)[rows, atoms]] = atom_masses[atoms]
    masses = np.empty(len(members))
    for size in np.unique(sizes).tolist():
        chosen = sizes == size
        if size <= NUMPY_PAIRWISE_BLOCK:
            masses[chosen] = _numpy_sums(compressed[chosen, :size])
        else:
            masses[chosen] = [row.sum() for row in compressed[chosen, :size]]
    return masses


def _numpy_sums(values: np.ndarray) -> np.ndarray:
    """Each row's sum as numpy sums an array of up to `NUMPY_PAIRWISE_BLOCK` numbers (its pairwise sum): under 8 one
    after the other, else 8 running sums joined in pairs and the rest added after. The same additions in the same
    order, so the same bits (tested against `np.sum`)."""
    count = values.shape[1]
    if count < 8:
        sums = values[:, 0].copy()
        for column in range(1, count):
            sums = sums + values[:, column]
        return sums
    running = values[:, :8].copy()
    column = 8
    while column < count - count % 8:
        running += values[:, column : column + 8]
        column += 8
    sums = ((running[:, 0] + running[:, 1]) + (running[:, 2] + running[:, 3])) + (
        (running[:, 4] + running[:, 5]) + (running[:, 6] + running[:, 7])
    )
    for rest in range(column, count):
        sums = sums + values[:, rest]
    return sums


def fragment_set(smiles: str, max_bonds: int = 2, max_atoms: int | None = None) -> FragmentSet | None:
    """Every fragment of `smiles` that up to `max_bonds` broken bonds cut out, each with its atoms, its cut bonds,
    its hydrogens and its neutral mass, in the order found. None for a structure RDKit can't read, without heavy
    atoms, or of more than `max_atoms` heavy atoms.

    Example: isoquercitrin has 26 fragments by one bond and 204 by one or two; its aglycone, cut off by the bond from
    the sugar's carbon to the bridging oxygen, is C15H9O7, 301.0348 Da.
    """
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return fragment_set_of(molecule, max_bonds, max_atoms)


def fragment_set_of(molecule: Chem.Mol, max_bonds: int = 2, max_atoms: int | None = None) -> FragmentSet | None:
    """`fragment_set` on an already-parsed molecule (avoids re-parsing SMILES)."""
    atom_count = molecule.GetNumAtoms()
    if atom_count == 0 or (max_atoms is not None and atom_count > max_atoms):
        return None
    atom_masses, atom_hydrogens = _atom_masses(molecule)
    fewest = _fragments_by_members(molecule, max_bonds)
    members = np.zeros((len(fewest), atom_count), dtype=bool)
    cut_bonds = np.full((len(fewest), max(2, max_bonds)), -1, dtype=np.int64)
    for row, (bits, cut) in enumerate(fewest.items()):
        members[row] = [(bits >> atom) & 1 for atom in range(atom_count)]
        cut_bonds[row, : len(cut)] = cut
    return FragmentSet(
        atom_count=atom_count,
        hydrogen_count=int(atom_hydrogens.sum()),
        whole_mass=float(atom_masses.sum()),
        members=members,
        cut_bonds=cut_bonds,
        hydrogens=members.astype(np.int64) @ atom_hydrogens,
        masses=members.astype(np.float64) @ atom_masses,
    )


def two_bond_fragment_set(molecule: Chem.Mol, max_atoms: int | None = None) -> FragmentSet | None:
    atom_count = molecule.GetNumAtoms()
    if atom_count == 0 or (max_atoms is not None and atom_count > max_atoms):
        return None
    atom_masses, atom_hydrogens = _atom_masses(molecule)
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()]
    pieces = list(_pieces_by_one_or_two_bonds(atom_count, bonds))
    members = np.zeros((0, atom_count), dtype=bool)
    cut_bonds = np.full((0, 2), -1, dtype=np.int64)
    if pieces:
        width = (atom_count + 7) // 8
        packed = np.frombuffer(b"".join(bits.to_bytes(width, "little") for bits in pieces), dtype=np.uint8)
        found = np.unpackbits(packed.reshape(len(pieces), width), axis=1, bitorder="little")[:, :atom_count] == 1
        ends = np.array(bonds, dtype=np.int64)
        crossing = found[:, ends[:, 0]] != found[:, ends[:, 1]]
        broken = crossing.sum(axis=1)
        if not ((broken >= 1) & (broken <= 2)).all():
            raise ValueError("a piece of one or two bonds has another number of bonds to the rest")
        # Each piece's boundary in increasing order of bond: the first crossing bond, then the last when two cross.
        first = crossing.argmax(axis=1)
        last = crossing.shape[1] - 1 - crossing[:, ::-1].argmax(axis=1)
        cut = np.stack([first, np.where(broken == 2, last, -1)], axis=1).astype(np.int64)
        order = np.lexsort((found.argmax(axis=1), cut[:, 1], cut[:, 0], broken))
        members, cut_bonds = found[order], cut[order]
    return FragmentSet(
        atom_count=atom_count,
        hydrogen_count=int(atom_hydrogens.sum()),
        whole_mass=float(atom_masses.sum()),
        members=members,
        cut_bonds=cut_bonds,
        hydrogens=members.astype(np.int64) @ atom_hydrogens,
        masses=members.astype(np.float64) @ atom_masses,
    )


def _atom_masses(molecule: Chem.Mol) -> tuple[np.ndarray, np.ndarray]:
    """Each heavy atom's mass with its hydrogens, and its hydrogens."""
    table = Chem.GetPeriodicTable()
    hydrogens = np.array([atom.GetTotalNumHs() for atom in molecule.GetAtoms()], dtype=np.int64)
    masses = (
        np.array([table.GetMostCommonIsotopeMass(atom.GetAtomicNum()) for atom in molecule.GetAtoms()])
        + hydrogens * HYDROGEN
    )
    return masses, hydrogens


def _fragments_by_members(molecule: Chem.Mol, max_bonds: int) -> dict[int, tuple[int, ...]]:
    """Each fragment, as a bit a member atom, with the bonds that cut it out by the fewest found, up to
    `max_bonds`; the whole structure is not among them."""
    atom_count = molecule.GetNumAtoms()
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()]
    fewest: dict[int, tuple[int, ...]] = {}
    for broken_count in range(1, max_bonds + 1):
        for broken in combinations(range(len(bonds)), broken_count):
            for members in _components(atom_count, bonds, set(broken)):
                # The broken bonds that leave this component: every other bond lies inside one component.
                cut = tuple(
                    index
                    for index in broken
                    if ((members >> bonds[index][0]) & 1) != ((members >> bonds[index][1]) & 1)
                )
                if cut and len(cut) < len(fewest.get(members, range(max_bonds + 1))):
                    fewest[members] = cut
    return fewest


def _components(atom_count: int, bonds: list[tuple[int, int]], broken: set[int]) -> list[int]:
    """The connected pieces of the structure without the bonds `broken`, each as a bit a member atom; none when the
    structure stays in one piece."""
    parent = list(range(atom_count))

    def root(atom: int) -> int:
        while parent[atom] != atom:
            parent[atom] = parent[parent[atom]]
            atom = parent[atom]
        return atom

    for index, (begin, end) in enumerate(bonds):
        if index not in broken:
            begin_root, end_root = root(begin), root(end)
            if begin_root != end_root:
                parent[begin_root] = end_root
    pieces: dict[int, int] = {}
    for atom in range(atom_count):
        piece = root(atom)
        pieces[piece] = pieces.get(piece, 0) | (1 << atom)
    return [] if len(pieces) == 1 else list(pieces.values())


def _distinct_masses(masses: np.ndarray, costs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One entry a distinct mass, with the smallest of its costs, by increasing mass."""
    rounded = np.round(masses, MASS_DECIMALS)
    order = np.lexsort((costs, rounded))
    rounded, costs = rounded[order], costs[order]
    first = np.ones(len(rounded), dtype=bool)
    first[1:] = rounded[1:] != rounded[:-1]
    return rounded[first], costs[first]


def fragment_ions(masses: np.ndarray, costs: np.ndarray, adduct: str, hydrogens: int) -> list[np.ndarray] | None:
    """The m/z of the fragment ions under `adduct`, sorted, one array for each number of bonds broken (the index):
    a fragment's mass plus the adduct's charge carrier, with up to `hydrogens` hydrogens gained or lost; the whole
    structure moves none. None for an adduct without a charge carrier here.

    Example: isoquercitrin's aglycone, one bond broken, is 301.0348 Da; as `[M+H]+` with one hydrogen gained it is
    seen at 301.0348 + 1.0073 + 1.0078 = 303.0499.
    """
    carrier = CHARGE_CARRIER.get(adduct)
    if carrier is None:
        return None
    shifts = np.arange(-hydrogens, hydrogens + 1) * HYDROGEN
    ions = []
    for cost in range(int(costs.max()) + 1):
        of_cost = masses[costs == cost]
        moved = shifts if cost > 0 else np.zeros(1)
        ions.append(np.sort((of_cost[:, None] + carrier + moved[None, :]).ravel()))
    return ions
