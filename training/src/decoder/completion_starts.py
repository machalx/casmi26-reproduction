
from collections import defaultdict
from collections.abc import Collection, Sequence
from functools import lru_cache

from rdkit import Chem, rdBase
from rdkit.Chem import rdmolops

from src.chem.fragment_crossover import anchored_pieces, parent_drawing
from src.common.datamodels import FrozenModel
from src.decoder.datamodels import FormulaHypothesis
from src.decoder.structure_tokens import NO_ELEMENT, TOKEN_PATTERN, structure_description, token_element


SMALLEST_START = 8
SMALLEST_SHARE = 0.30
LARGEST_SHARE = 0.75
SMALLEST_REST = 3
BRANCH_OPEN, BRANCH_CLOSE, SINGLE_BOND = "(", ")", "-"


class CompletionStart(FrozenModel):
    """A beginning of a structure's spelling that is a whole piece of it."""

    # How many of the structure's tokens it holds.
    length: int
    # The heavy atoms it holds, and the structure's.
    heavy_atoms: int
    structure_heavy_atoms: int

    @property
    def share(self) -> float:
        return self.heavy_atoms / self.structure_heavy_atoms

    @property
    def eligible(self) -> bool:
        rest = self.structure_heavy_atoms - self.heavy_atoms
        smallest = max(SMALLEST_START, SMALLEST_SHARE * self.structure_heavy_atoms)
        return smallest <= self.heavy_atoms <= LARGEST_SHARE * self.structure_heavy_atoms and rest >= SMALLEST_REST


def _is_ring_token(token: str) -> bool:
    return token.isdigit() or token.startswith("%")


def _is_atom(token: str) -> bool:
    return token_element(token) != NO_ELEMENT


def completion_starts(tokens: Sequence[str]) -> list[CompletionStart]:
    """Every start of the spelling `tokens`, the shortest first.

    Example: `CC(=O)Oc1ccccc1` (phenyl acetate) has the starts `C`, `CC(=O)` and `CC(=O)O`. `CC` is none (the next
    token opens a branch) and neither is `CC(=O)Oc` (the next token is the ring digit of its last atom)."""
    total = sum(_is_atom(token) for token in tokens)
    starts = []
    depth = heavy = 0
    open_rings: set[str] = set()
    for place, token in enumerate(tokens[:-1]):
        if token == BRANCH_OPEN:
            depth += 1
        elif token == BRANCH_CLOSE:
            depth -= 1
        elif _is_ring_token(token):
            # A ring digit opens a ring the first time and closes it the second.
            open_rings.symmetric_difference_update({token})
        elif _is_atom(token):
            heavy += 1
        else:
            # After a bond token the next atom belongs to what is written so far.
            continue
        following = tokens[place + 1]
        if depth or open_rings or not (following == SINGLE_BOND or _is_atom(following)):
            continue
        starts.append(CompletionStart(length=place + 1, heavy_atoms=heavy, structure_heavy_atoms=total))
    return starts


def start_piece(tokens: Sequence[str], length: int) -> str | None:
    """The start of `length` tokens as a structure with its attachment marked by `*`, spelled as `anchored_pieces`
    spells a piece; None when RDKit can't read it.

    Example: the start `CC(=O)O` of phenyl acetate is `*OC(C)=O`."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles("".join(tokens[:length]) + "*")
    return Chem.MolToSmiles(molecule) if molecule is not None else None


def voted_starts(
    spellings: Sequence[tuple[str, Sequence[str]]], formulas: Collection[str] | None = None
) -> list[tuple[str, tuple[str, ...], int]]:
    """The eligible starts of a molecule's written structures, the most voted first."""
    votes: dict[tuple[str, tuple[str, ...]], int] = defaultdict(int)
    first_voter: dict[tuple[str, tuple[str, ...]], int] = {}
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for place, (formula, tokens) in enumerate(spellings):
        spelling = (formula, tuple(tokens))
        if spelling in seen or (formulas is not None and formula not in formulas):
            continue
        seen.add(spelling)
        for start in completion_starts(tokens):
            if start.eligible:
                key = (formula, spelling[1][: start.length])
                votes[key] += 1
                first_voter.setdefault(key, place)
    ordered = sorted(votes, key=lambda key: (-votes[key], first_voter[key], -len(key[1]), key[1]))
    return [(formula, start, votes[(formula, start)]) for formula, start in ordered]


def apart_starts(
    voted: Sequence[tuple[str, tuple[str, ...], int]], count: int
) -> list[tuple[str, tuple[str, ...], int]]:
    """The first `count` of `voted` (`voted_starts`' rows) of which none is the beginning of another of the same
    formula: a search from `COC(=O)c1ccccc1` already covers every structure that begins `COC(=O)c1ccccc1N`."""
    chosen: list[tuple[str, tuple[str, ...], int]] = []
    for formula, start, votes in voted:
        nested = any(
            formula == other and (start[: len(taken)] == taken or taken[: len(start)] == start)
            for other, taken, _ in chosen
        )
        if not nested:
            chosen.append((formula, start, votes))
        if len(chosen) == count:
            break
    return chosen


@lru_cache(maxsize=65536)
def piece_first_start(piece: str) -> tuple[str, ...] | None:
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(piece)
        if molecule is None:
            return None
        marks = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0]
        if len(marks) != 1 or molecule.GetAtomWithIdx(marks[0]).GetDegree() != 1:
            return None
        mark = marks[0]
        attachment = molecule.GetAtomWithIdx(mark).GetNeighbors()[0].GetIdx()
        distance = rdmolops.GetDistanceMatrix(molecule)[attachment]
        ranks = list(Chem.CanonicalRankAtoms(molecule, breakTies=True))
        atoms = [index for index in range(molecule.GetNumAtoms()) if index != mark]
        renumbered = Chem.RenumberAtoms(molecule, [*sorted(atoms, key=lambda i: (-distance[i], ranks[i])), mark])
        canonical = Chem.MolToSmiles(molecule)
        for root in range(renumbered.GetNumAtoms() - 1):
            text = Chem.MolToSmiles(renumbered, canonical=False, rootedAtAtom=root)
            if not text.endswith("*") or text.endswith("(*)"):
                continue
            tokens = tuple(TOKEN_PATTERN.findall(text[:-1]))
            # The spelling must read back as the piece, token by token.
            if "".join(tokens) == text[:-1] and start_piece(tokens, len(tokens)) == canonical:
                return tokens
    return None


class PieceFirstSpelling(FrozenModel):

    # The whole spelling, and how many of its first tokens are the piece: the start.
    tokens: tuple[str, ...]
    start_length: int


def _rest_from_its_mark(rest: str, after_aromatic: bool) -> tuple[str, ...] | None:
    """The tokens of `rest` (a marked piece) as RDKit spells it from the atom its mark hangs on, the mark left out;
    with a single bond `-` first when that atom is aromatic and so is the atom it will follow (`c1ccccc1-c1ccccc1`:
    without the bond symbol the two rings would read as joined by an aromatic bond)."""
    molecule = Chem.MolFromSmiles(rest)
    if molecule is None:
        return None
    marks = [atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(marks) != 1 or marks[0].GetDegree() != 1:
        return None
    text = Chem.MolToSmiles(molecule, rootedAtAtom=marks[0].GetIdx())
    if not text.startswith("*") or text.startswith("*("):
        return None
    text = (SINGLE_BOND if after_aromatic and marks[0].GetNeighbors()[0].GetIsAromatic() else "") + text[1:]
    tokens = tuple(TOKEN_PATTERN.findall(text))
    return tokens if "".join(tokens) == text else None


def piece_first_spelling(structure: str, piece: str, rest: str) -> PieceFirstSpelling | None:
    with rdBase.BlockLogs():
        start = piece_first_start(piece)
        if start is None:
            return None
        marked = Chem.MolFromSmiles(piece)
        attachment = next(atom for atom in marked.GetAtoms() if atom.GetAtomicNum() == 0).GetNeighbors()[0]
        rest_tokens = _rest_from_its_mark(rest, attachment.GetIsAromatic())
        if rest_tokens is None:
            return None
        tokens = (*start, *rest_tokens)
        written = structure_description("".join(tokens))
        if written is None or written.smiles != structure:
            return None
        if not any(found.length == len(start) for found in completion_starts(tokens)):
            return None
    return PieceFirstSpelling(tokens=tokens, start_length=len(start))


def piece_fits(piece: str, formula: FormulaHypothesis) -> bool:
    """Whether a structure of `formula` can begin with `piece` (a marked piece): the formula has the piece's heavy
    atoms, element by element, and its hydrogens, and leaves the rest at least `SMALLEST_REST` heavy atoms. What is
    left may still make no structure; the search then finishes nothing.

    Example: `*c1ccccc1C(=O)OC` (C8H7O2 and the mark) fits C17H17NO4 and not C9H10O2, which leaves one atom."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(piece)
    if molecule is None:
        return False
    counts: dict[str, int] = defaultdict(int)
    hydrogens = 0
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum():
            counts[atom.GetSymbol()] += 1
            hydrogens += atom.GetTotalNumHs()
    offered = formula.element_counts
    left = sum(offered.values()) - sum(counts.values())
    return (
        all(offered.get(symbol, 0) >= count for symbol, count in counts.items())
        and hydrogens <= formula.hydrogens
        and left >= SMALLEST_REST
    )


def voted_pieces(drawings: Sequence[str], formulas: Collection[str]) -> list[tuple[str, str, int]]:
    """The pieces of a molecule's written structures (`anchored_pieces`: any side of a cut, not only a beginning of
    the spelling), the most voted first: the report's vote. `drawings` are SMILES in the writer's order; only those
    of `formulas` vote, once each. One row a piece: the piece, the formula of its first voter and its votes. Ties go
    to the piece whose first voter the writer ranked higher, then to the spelling."""
    votes: dict[str, int] = defaultdict(int)
    first_voter: dict[str, tuple[int, str]] = {}
    seen = set()
    for place, smiles in enumerate(drawings):
        parent = parent_drawing(smiles)
        if parent is None or parent in seen or parent[1] not in formulas:
            continue
        seen.add(parent)
        for piece in anchored_pieces(parent[0]):
            votes[piece] += 1
            first_voter.setdefault(piece, (place, parent[1]))
    ordered = sorted(votes, key=lambda piece: (-votes[piece], first_voter[piece][0], piece))
    return [(piece, first_voter[piece][1], votes[piece]) for piece in ordered]
