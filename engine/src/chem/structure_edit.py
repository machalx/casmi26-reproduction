
from collections.abc import Sequence

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from src.chem.adduct import ATOM_MASSES
from src.common.datamodels import FrozenModel

INCHIKEY_BLOCK = 14
# Sugar rings as they are attached to an oxygen, without stereochemistry: the scorer's key ignores it, so one ring
# stands for glucose, galactose and mannose alike.
HEXOSE, DEOXYHEXOSE, PENTOSE = "C1OC(CO)C(O)C(O)C1O", "C1OC(C)C(O)C(O)C1O", "C1OCC(O)C(O)C1O"
HEXOSE_ATOMS = {"C": 6, "H": 10, "O": 5}
DEOXYHEXOSE_ATOMS = {"C": 6, "H": 10, "O": 4}
PENTOSE_ATOMS = {"C": 5, "H": 8, "O": 4}


class StructureEdit(FrozenModel):
    """One kind of edit: what it does, as a reaction on one structure, and the atoms it adds."""

    name: str
    # An RDKit reaction SMARTS with one reactant and one product.
    reaction: str
    # The atoms the product has more than the parent, negative when fewer: {"O": 1} for a hydroxyl in place of a
    # hydrogen.
    atom_change: dict[str, int]

    @property
    def mass_change(self) -> float:
        """The product's mass less the parent's, in Da. Adding a hydroxyl: +15.994915."""
        return sum(ATOM_MASSES[element] * count for element, count in self.atom_change.items())


def _removed(atoms: dict[str, int]) -> dict[str, int]:
    return {element: -count for element, count in atoms.items()}


STRUCTURE_EDITS = (
    StructureEdit(name="add a hydroxyl", reaction="[C,c;!H0:1]>>[*:1]O", atom_change={"O": 1}),
    StructureEdit(name="remove a hydroxyl", reaction="[C,c:1][OX2H1]>>[*:1]", atom_change={"O": -1}),
    StructureEdit(
        name="add a methyl to an oxygen or a nitrogen",
        reaction="[OX2H1,NX3;!H0:1]>>[*:1]C",
        atom_change={"C": 1, "H": 2},
    ),
    StructureEdit(name="add a methyl to a ring carbon", reaction="[cH:1]>>[c:1]C", atom_change={"C": 1, "H": 2}),
    StructureEdit(name="remove a methyl", reaction="[O,N,c,C:1][CH3]>>[*:1]", atom_change={"C": -1, "H": -2}),
    StructureEdit(name="saturate a double bond", reaction="[C:1]=[C:2]>>[C:1][C:2]", atom_change={"H": 2}),
    StructureEdit(name="make a double bond", reaction="[CX4;!H0:1][CX4;!H0:2]>>[C:1]=[C:2]", atom_change={"H": -2}),
    StructureEdit(name="reduce a carbonyl to an alcohol", reaction="[C:1]=[O:2]>>[C:1][O:2]", atom_change={"H": 2}),
    StructureEdit(
        name="oxidize an alcohol to a carbonyl",
        reaction="[CX4;!H0:1][OX2H1:2]>>[C:1]=[O:2]",
        atom_change={"H": -2},
    ),
    StructureEdit(name="add a hexose", reaction=f"[OX2H1:1]>>[O:1]{HEXOSE}", atom_change=HEXOSE_ATOMS),
    StructureEdit(
        name="remove a hexose",
        reaction="[O:1][CH]1O[CH](CO)[CH](O)[CH](O)[CH]1O>>[O:1]",
        atom_change=_removed(HEXOSE_ATOMS),
    ),
    StructureEdit(name="add a deoxyhexose", reaction=f"[OX2H1:1]>>[O:1]{DEOXYHEXOSE}", atom_change=DEOXYHEXOSE_ATOMS),
    StructureEdit(
        name="remove a deoxyhexose",
        reaction="[O:1][CH]1O[CH](C)[CH](O)[CH](O)[CH]1O>>[O:1]",
        atom_change=_removed(DEOXYHEXOSE_ATOMS),
    ),
    StructureEdit(name="add a pentose", reaction=f"[OX2H1:1]>>[O:1]{PENTOSE}", atom_change=PENTOSE_ATOMS),
    StructureEdit(
        name="remove a pentose",
        reaction="[O:1][CH]1OC[CH](O)[CH](O)[CH]1O>>[O:1]",
        atom_change=_removed(PENTOSE_ATOMS),
    ),
)


# The moves whose product may be aromatic where the parent was not (a ring made aromatic by a new double bond): their
# inverse is also run on the product's Kekulé form.
KEKULE_INVERSES = frozenset({"make a double bond"})
# A sugar the "remove" moves take off whatever hangs on its ring: a uronic acid among them (glucuronides).
URONIC_ACID = "C1OC(C(=O)O)C(O)C(O)C1O"
# For each move, a reaction that makes from a product every structure the move could have made it from, and may make

# are the opposite move's reaction; "remove a methyl" puts a methyl on any O, N, c or C with a hydrogen (no move adds
# one to a chain carbon), and "saturate a double bond" and "reduce a carbonyl to an alcohol" make the double bond
# without asking for an sp3 carbon. "Remove a deoxyhexose" and "remove a pentose" also take a hexose (and a pentose
# also a deoxyhexose) off: their patterns don't ask what hangs on the ring. Kept apart from `StructureEdit`, so that a
# profile's settings are unchanged.
INVERSE_REACTIONS = {
    "add a hydroxyl": ("[C,c:1][OX2H1]>>[*:1]",),
    "remove a hydroxyl": ("[C,c;!H0:1]>>[*:1]O",),
    "add a methyl to an oxygen or a nitrogen": ("[O,N:1][CH3]>>[*:1]",),
    "add a methyl to a ring carbon": ("[c:1][CH3]>>[*:1]",),
    "remove a methyl": ("[O,N,c,C;!H0:1]>>[*:1]C",),
    "saturate a double bond": ("[C;!H0:1]-[C;!H0:2]>>[C:1]=[C:2]",),
    "make a double bond": ("[C:1]=[C:2]>>[C:1]-[C:2]",),
    "reduce a carbonyl to an alcohol": ("[C;!H0:1]-[OX2H1:2]>>[C:1]=[O:2]",),
    "oxidize an alcohol to a carbonyl": ("[C:1]=[O:2]>>[C:1]-[O:2]",),
    "add a hexose": ("[O:1][CH]1O[CH](CO)[CH](O)[CH](O)[CH]1O>>[O:1]",),
    "remove a hexose": (f"[OX2H1:1]>>[O:1]{HEXOSE}", f"[OX2H1:1]>>[O:1]{URONIC_ACID}"),
    "add a deoxyhexose": ("[O:1][CH]1O[CH](C)[CH](O)[CH](O)[CH]1O>>[O:1]",),
    "remove a deoxyhexose": tuple(f"[OX2H1:1]>>[O:1]{sugar}" for sugar in (DEOXYHEXOSE, HEXOSE, URONIC_ACID)),
    "add a pentose": ("[O:1][CH]1OC[CH](O)[CH](O)[CH]1O>>[O:1]",),
    "remove a pentose": tuple(f"[OX2H1:1]>>[O:1]{sugar}" for sugar in (PENTOSE, HEXOSE, DEOXYHEXOSE, URONIC_ACID)),
}


def without_stereochemistry(smiles: str) -> str:
    """`smiles` with its stereochemistry removed, as canonical SMILES; `smiles` itself when RDKit can't read it.
    Example: `CC[C@H](C)CCO` becomes `CCC(C)CCO`."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return smiles
    Chem.RemoveStereochemistry(molecule)
    return Chem.MolToSmiles(molecule)


class StructureEditor:
    """Applies edits to structures."""

    def __init__(self, edits: Sequence[StructureEdit] = STRUCTURE_EDITS, max_products: int = 200):
        self.edits = tuple(edits)
        # An edit that applies at very many sites stops here: a structure with 200 hydrogens to replace is not one a
        # single hydroxyl explains.
        self.max_products = max_products
        self._reactions = {edit.name: AllChem.ReactionFromSmarts(edit.reaction) for edit in self.edits}
        self._reactant_templates = {name: rxn.GetReactantTemplate(0) for name, rxn in self._reactions.items()}
        self._inverse_reactions = {
            edit.name: tuple(AllChem.ReactionFromSmarts(reaction) for reaction in INVERSE_REACTIONS[edit.name])
            for edit in self.edits
            if edit.name in INVERSE_REACTIONS
        }

    def reactant_template(self, edit: StructureEdit) -> Chem.Mol:
        """Compiled RDKit reactant pattern for `edit` (0 substructure matches guarantees `products` is empty)."""
        return self._reactant_templates[edit.name]

    def products(self, smiles: str, edit: StructureEdit) -> dict[str, str]:
        """Every distinct structure `edit` makes of `smiles`, one for each site it applies at: its key (the first
        block of its InChIKey, the key the data names structures by) and its SMILES. Empty when RDKit can't read
        `smiles` or the edit applies nowhere; a product RDKit can't make sense of is left out."""
        return self._run(self._reactions[edit.name], smiles)

    def product_smiles_for_edits(
        self,
        smiles: str,
        edits: Sequence[StructureEdit],
        *,
        flat: bool = False,
        max_heavy_atoms: int | None = None,
    ) -> list[tuple[str, StructureEdit]]:
        """Fast batch product enumeration for one parent across `edits`, skipping `MolToInchiKey` on raw products.

        Parses `smiles` once, optionally strips stereochemistry in-place (`flat=True`), skips parents exceeding
        `max_heavy_atoms`, and deduplicates products by canonical SMILES (leaving InChIKey / tautomer canonicalization
        to a small post-precut shortlist)."""
        if not edits:
            return []
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                return []
            if max_heavy_atoms is not None and molecule.GetNumHeavyAtoms() > max_heavy_atoms:
                return []
            if flat:
                Chem.RemoveStereochemistry(molecule)
            found: list[tuple[str, StructureEdit]] = []
            seen: set[str] = set()
            for edit in edits:
                reaction = self._reactions[edit.name]
                for (product,) in reaction.RunReactants((molecule,), maxProducts=self.max_products):
                    try:
                        Chem.SanitizeMol(product)
                        product_smiles = Chem.MolToSmiles(product, isomericSmiles=not flat)
                    except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
                        continue
                    if product_smiles and product_smiles not in seen:
                        seen.add(product_smiles)
                        found.append((product_smiles, edit))
        return found

    def seeds(self, smiles: str, edit: StructureEdit) -> dict[str, str]:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
            target = Chem.MolToInchiKey(molecule)[:INCHIKEY_BLOCK] if molecule is not None else ""
        if not target:
            return {}
        found: dict[str, str] = {}
        for reaction in self._inverse_reactions.get(edit.name, ()):
            for key, seed in self._run(reaction, smiles, edit.name in KEKULE_INVERSES).items():
                found.setdefault(key, seed)
        return {key: seed for key, seed in found.items() if target in self.products(seed, edit)}

    def _run(self, reaction, smiles: str, also_kekulized: bool = False) -> dict[str, str]:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                return {}
            molecules = [molecule]
            if also_kekulized:
                kekulized = Chem.Mol(molecule)
                try:
                    Chem.Kekulize(kekulized, clearAromaticFlags=True)
                    molecules.append(kekulized)
                except Chem.rdchem.KekulizeException:
                    pass
            found: dict[str, str] = {}
            products = [
                product
                for reactant in molecules
                for (product,) in reaction.RunReactants((reactant,), maxProducts=self.max_products)
            ]
            for product in products:
                try:
                    Chem.SanitizeMol(product)
                    key = Chem.MolToInchiKey(product)[:INCHIKEY_BLOCK]
                except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
                    continue
                if key:
                    found.setdefault(key, Chem.MolToSmiles(product))
        return found
