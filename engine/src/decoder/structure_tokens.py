
import re
from collections.abc import Iterable, Sequence

from rdkit import Chem, rdBase

from src.common.datamodels import FrozenModel

# A bracket atom, a two-letter halogen, a two-digit ring closure, a plain atom, a ring digit, or a bond or branch.
TOKEN_PATTERN = re.compile(r"(\[[^\]]+\]|Br|Cl|%\d{2}|[BCNOSPFIbcnosp]|\d|\(|\)|=|#|-|\+|\.|:|~|\*|/|\\)")
BRACKET_ELEMENT_PATTERN = re.compile(r"\[\d*([A-Z][a-z]?|[a-z]{1,2})")
# The elements the formula's budget counts one by one; every other heavy atom is counted as `other`, the last place.
BUDGET_ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I")
OTHER_ELEMENT = len(BUDGET_ELEMENTS)
# A token that adds no heavy atom: a bond, a branch, a ring closure, a bare hydrogen.
NO_ELEMENT = -1
PADDING_TOKEN, START_TOKEN, END_TOKEN, UNKNOWN_TOKEN = 0, 1, 2, 3
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")


class StructureDescription(FrozenModel):
    """What the decoder reads and writes of one structure."""

    # The canonical SMILES without stereo, and its tokens.
    smiles: str
    tokens: tuple[str, ...]
    # The heavy atoms by element, in the order of `BUDGET_ELEMENTS` with `other` last, and the hydrogens.
    heavy_atoms: tuple[int, ...]
    hydrogens: int


def token_element(token: str) -> int:
    """The place in the budget of the heavy atom `token` adds, or `NO_ELEMENT`.

    Example: `C` and `c` give 0 (carbon), `[nH]` gives 1 (nitrogen), `Cl` gives 6, `[Se]` gives 9 (other), and `(`,
    `=`, `1` and `[H]` give -1.
    """
    if token.startswith("["):
        match = BRACKET_ELEMENT_PATTERN.match(token)
        symbol = match.group(1) if match else "?"
    elif token in ("Br", "Cl") or token.isalpha():
        symbol = token
    else:
        return NO_ELEMENT
    symbol = symbol.capitalize() if symbol.islower() else symbol
    if symbol == "H":
        return NO_ELEMENT
    return BUDGET_ELEMENTS.index(symbol) if symbol in BUDGET_ELEMENTS else OTHER_ELEMENT


def structure_description(smiles: str) -> StructureDescription | None:
    """The description of the structure `smiles`, or None when RDKit can't read it or its tokens don't add up to its
    atoms (a structure the tokens can't spell)."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        flat_smiles = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)
        molecule = Chem.MolFromSmiles(flat_smiles)
    if molecule is None:
        return None
    heavy_atoms = [0] * (len(BUDGET_ELEMENTS) + 1)
    hydrogens = 0
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol == "H":
            hydrogens += 1
            continue
        heavy_atoms[BUDGET_ELEMENTS.index(symbol) if symbol in BUDGET_ELEMENTS else OTHER_ELEMENT] += 1
        hydrogens += atom.GetTotalNumHs()
    tokens = tuple(TOKEN_PATTERN.findall(flat_smiles))
    written = [0] * len(heavy_atoms)
    for token in tokens:
        element = token_element(token)
        if element != NO_ELEMENT:
            written[element] += 1
    if written != heavy_atoms or "".join(tokens) != flat_smiles:
        return None
    return StructureDescription(smiles=flat_smiles, tokens=tokens, heavy_atoms=tuple(heavy_atoms), hydrogens=hydrogens)


def structure_descriptions(smiles: Sequence[str]) -> list[StructureDescription | None]:
    """`structure_description` of each of `smiles`: what a worker process is given to do."""
    return [structure_description(structure_smiles) for structure_smiles in smiles]


class StructureVocabulary:
    """The tokens a decoder knows, each with a number: the four special ones first."""

    def __init__(self, tokens: Sequence[str]):
        if tuple(tokens[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError(f"a vocabulary starts with {SPECIAL_TOKENS}")
        self.tokens = tuple(tokens)
        self._numbers = {token: number for number, token in enumerate(self.tokens)}

    @classmethod
    def of(cls, descriptions: Iterable[StructureDescription | None]) -> "StructureVocabulary":
        """The vocabulary of every token in `descriptions`, in the order first met."""
        tokens = dict.fromkeys(SPECIAL_TOKENS)
        for description in descriptions:
            if description is not None:
                tokens.update(dict.fromkeys(description.tokens))
        return cls(tuple(tokens))

    @classmethod
    def of_tokens(cls, tokens: Iterable[str]) -> "StructureVocabulary":
        """The vocabulary of every token of `tokens`, in the order first met: `of` for tokens already split."""
        return cls(tuple(dict.fromkeys([*SPECIAL_TOKENS, *tokens])))

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def token_elements(self) -> list[int]:
        """`token_element` of each token; the special ones add no atom."""
        return [NO_ELEMENT] * len(SPECIAL_TOKENS) + [
            token_element(token) for token in self.tokens[len(SPECIAL_TOKENS) :]
        ]

    def numbers(self, description: StructureDescription) -> list[int]:
        """The structure as the decoder's sequence: the start, its tokens' numbers (`UNKNOWN_TOKEN` for one the
        vocabulary lacks), the end."""
        return [
            START_TOKEN,
            *(self._numbers.get(token, UNKNOWN_TOKEN) for token in description.tokens),
            END_TOKEN,
        ]
