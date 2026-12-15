"""Join pieces of two candidate structures across a single bond, preserving their formula.

An n-propoxy fluorobenzene and an isopropoxy fluorobenzene can supply different propyl groups and different
positions of the fluorine. Cutting each ether gives two additional combinations when both halves differ.
"""

from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from functools import lru_cache
from itertools import product
from typing import Literal, NamedTuple

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.chem.connectivity_key import ConnectivityKeyer

type FragmentPair = tuple[str, str]
type Partition = tuple[str, str, str]
CrossoverPairType = Literal["beamxpool", "poolxpool", "beamxbeam", "other"]


class CrossedProduct(NamedTuple):
    """One crossover product with exact donor-source provenance."""

    smiles: str
    pair_type: CrossoverPairType
    min_beam_rank: int
    min_pool_rank: int
    frag_balance: float
    donor_sum_rank: int


@lru_cache(maxsize=4096)
def parent_drawing(smiles: str) -> tuple[str, str] | None:
    """Return a single connected parent's stereo-free drawing and molecular formula."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or not molecule.GetNumHeavyAtoms() or len(Chem.GetMolFrags(molecule)) != 1:
        return None
    if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
        return None
    Chem.RemoveStereochemistry(molecule)
    return Chem.MolToSmiles(molecule), CalcMolFormula(molecule)


def _parents(smiles: Iterable[str]) -> list[tuple[str, str]]:
    return list(dict.fromkeys(parent for s in smiles if (parent := parent_drawing(s)) is not None))


@lru_cache(maxsize=1500)
def _cuts(smiles: str) -> tuple[tuple[FragmentPair, FragmentPair], ...]:
    molecule = Chem.MolFromSmiles(smiles)
    result = set()
    for bond in molecule.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        cut = Chem.FragmentOnBonds(molecule, [bond.GetIdx()], dummyLabels=[(0, 0)])
        first, second = Chem.GetMolFrags(cut, asMols=True)
        if min(first.GetNumHeavyAtoms(), second.GetNumHeavyAtoms()) < 3:
            continue
        left, right = sorted((CalcMolFormula(part), Chem.MolToSmiles(part)) for part in (first, second))
        result.add((left, right))
    return tuple(sorted(result))


@lru_cache(maxsize=4096)
def anchored_cuts(smiles: str) -> tuple[FragmentPair, ...]:
    """Each one-bond piece of `anchored_pieces` with the other side of its cut, the rest, both with the attachment
    marked, sorted. A piece cut off at two places that look alike from its side comes once with each rest.

    Example: `CC(=O)Nc1ccc(OCCN(C)C)cc1` (16 heavy atoms) cut at the ether's `O-C` bond gives the piece
    `*Oc1ccc(NC(C)=O)cc1` (11 atoms) with the rest `*CCN(C)C`; the rest is no piece of its own (5 atoms, under 8)."""
    parent = parent_drawing(smiles)
    if parent is None:
        return ()
    drawing = parent[0]
    size = Chem.MolFromSmiles(drawing).GetNumHeavyAtoms()
    pairs = set()
    for (_, left), (_, right) in _cuts(drawing):
        for piece, rest in ((left, right), (right, left)):
            if max(8, 0.30 * size) <= Chem.MolFromSmiles(piece).GetNumHeavyAtoms() <= 0.75 * size:
                pairs.add((piece, rest))
    return tuple(sorted(pairs))


@lru_cache(maxsize=4096)
def anchored_pieces(smiles: str) -> frozenset[str]:
    """One-bond pieces with the attachment marked, at least eight heavy atoms and 30 to 75% of their parent."""
    return frozenset(piece for piece, _ in anchored_cuts(smiles))


def _ordered_pairs_with_ranks(
    parents: Sequence[tuple[str, str]],
) -> list[tuple[FragmentPair, tuple[int, int]]]:
    # A dummy atom marks the original attachment site. Its formula includes the hydrogens of the attached piece.
    by_partition: dict[Partition, tuple[dict[str, set[int]], dict[str, set[int]]]] = {}
    originals: set[FragmentPair] = set()
    for rank, (smiles, formula) in enumerate(parents, 1):
        for (first_formula, left), (second_formula, right) in _cuts(smiles):
            lefts, rights = by_partition.setdefault(
                (formula, first_formula, second_formula), (defaultdict(set), defaultdict(set))
            )
            lefts[left].add(rank)
            rights[right].add(rank)
            if first_formula == second_formula:
                lefts[right].add(rank)
                rights[left].add(rank)
            originals.add(tuple(sorted((left, right))))

    priorities: dict[FragmentPair, tuple[int, int]] = {}
    best_ab: dict[FragmentPair, tuple[int, int]] = {}
    for lefts, rights in by_partition.values():
        left_donors = [(piece, sorted(ranks)[:2]) for piece, ranks in lefts.items()]
        right_donors = [(piece, sorted(ranks)[:2]) for piece, ranks in rights.items()]
        for (left, left_ranks), (right, right_ranks) in product(left_donors, right_donors):
            pair = tuple(sorted((left, right)))
            if pair in originals:
                continue
            # Two ranks per piece suffice. If both have the same best donor, either one's runner-up can pair with it.
            best = min((((a + b, max(a, b)), (a, b)) for a in left_ranks for b in right_ranks if a != b), default=None)
            if best is None:
                continue
            priority, ab = best
            if pair not in priorities or priority < priorities[pair]:
                priorities[pair] = priority
                best_ab[pair] = ab
    ordered = sorted(priorities, key=lambda pair: (*priorities[pair], pair))
    return [(pair, best_ab[pair]) for pair in ordered]


def _ordered_pairs(parents: Sequence[tuple[str, str]]) -> list[FragmentPair]:
    return [pair for pair, _ in _ordered_pairs_with_ranks(parents)]


@lru_cache(maxsize=4096)
def _attachment(smiles: str) -> tuple[Chem.Mol, int, int]:
    molecule = Chem.MolFromSmiles(smiles)
    (dummy,) = [a for a in molecule.GetAtoms() if a.GetAtomicNum() == 0]
    return molecule, dummy.GetIdx(), dummy.GetNeighbors()[0].GetIdx()


def _joined(left: str, right: str) -> str | None:
    first, star1, site1 = _attachment(left)
    second, star2, site2 = _attachment(right)
    offset = first.GetNumAtoms()
    molecule = Chem.RWMol(Chem.CombineMols(first, second))
    molecule.AddBond(site1, offset + site2, Chem.BondType.SINGLE)
    molecule.RemoveAtom(offset + star2)
    molecule.RemoveAtom(star1)
    try:
        Chem.SanitizeMol(molecule)
    except ValueError:
        return None
    return Chem.MolToSmiles(molecule)


def _pair_type_for(
    sa: str,
    sb: str,
    beam_rank_map: dict[str, int],
    pool_rank_map: dict[str, int],
) -> CrossoverPairType:
    a_b, a_p = sa in beam_rank_map, sa in pool_rank_map
    b_b, b_p = sb in beam_rank_map, sb in pool_rank_map
    if (a_b and b_p) or (a_p and b_b):
        return "beamxpool"
    if a_b and b_b:
        return "beamxbeam"
    if a_p and b_p:
        return "poolxpool"
    return "other"


def crossed_structures_traced(
    written: Sequence[str], ranked: Sequence[str], formulas: Collection[str], keyer: ConnectivityKeyer
) -> Iterator[CrossedProduct]:
    """New, scored-key-distinct products with exact donor provenance (`pair_type`, donor ranks, fragment balance)."""
    written_parents = _parents(written)
    ranked_parents = _parents(ranked)
    beam_rank_map: dict[str, int] = {}
    for idx, (canon, _) in enumerate(written_parents, start=1):
        beam_rank_map.setdefault(canon, idx)
    pool_rank_map: dict[str, int] = {}
    for idx, (canon, _) in enumerate(ranked_parents, start=1):
        pool_rank_map.setdefault(canon, idx)

    sources = (written_parents, ranked_parents)
    interleaved = (source[i] for i in range(max(map(len, sources), default=0)) for source in sources if i < len(source))
    mixed = list(dict.fromkeys(interleaved))
    seen = {keyer.key(smiles) for smiles, _ in mixed}
    eligible = [parent for parent in mixed if parent[1] in formulas]
    for (left, right), (a_rank, b_rank) in _ordered_pairs_with_ranks(eligible):
        smiles = _joined(left, right)
        if smiles is None:
            continue
        key = keyer.key(smiles)
        if key is not None and key not in seen:
            seen.add(key)
            sa, _ = eligible[a_rank - 1]
            sb, _ = eligible[b_rank - 1]
            left_mol, _, _ = _attachment(left)
            right_mol, _, _ = _attachment(right)
            l_ha = sum(1 for atom in left_mol.GetAtoms() if atom.GetAtomicNum() > 1)
            r_ha = sum(1 for atom in right_mol.GetAtoms() if atom.GetAtomicNum() > 1)
            tot_ha = max(1, l_ha + r_ha)
            beam_ranks = [r for s in (sa, sb) if (r := beam_rank_map.get(s)) is not None]
            pool_ranks = [r for s in (sa, sb) if (r := pool_rank_map.get(s)) is not None]
            yield CrossedProduct(
                smiles=smiles,
                pair_type=_pair_type_for(sa, sb, beam_rank_map, pool_rank_map),
                min_beam_rank=min(beam_ranks) if beam_ranks else 99,
                min_pool_rank=min(pool_ranks) if pool_ranks else 99,
                frag_balance=float(min(l_ha, r_ha) / tot_ha),
                donor_sum_rank=int(a_rank + b_rank),
            )


def crossed_structures(
    written: Sequence[str], ranked: Sequence[str], formulas: Collection[str], keyer: ConnectivityKeyer
) -> Iterator[str]:
    """New, scored-key-distinct products, ordered by the two donors' ranks and then by the marked fragments.

    Alternate the writer's and whole ranking's parents, starting with the writer. Only parents of an offered
    formula can donate. Products equivalent to any input parent are skipped, including parents of other formulas.
    The caller can stop after its candidate budget is filled.
    """
    for product_item in crossed_structures_traced(written, ranked, formulas, keyer):
        yield product_item.smiles
