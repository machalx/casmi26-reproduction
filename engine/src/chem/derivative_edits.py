
from collections.abc import Sequence
from enum import StrEnum

from src.chem.structure_edit import (
    DEOXYHEXOSE,
    DEOXYHEXOSE_ATOMS,
    HEXOSE,
    HEXOSE_ATOMS,
    PENTOSE,
    PENTOSE_ATOMS,
    STRUCTURE_EDITS,
    URONIC_ACID,
    StructureEdit,
)

# An alcohol's or a phenol's hydroxyl: not an acid's, whose oxygen sits on a carbonyl carbon.
ALCOHOL_OH = "[OX2H1;$(O[#6;!$([#6]=[O,S,N])]):1]"
# Any hydroxyl, an acid's too: a sugar may also hang on a carboxyl (an acyl glycoside).
ANY_OH = "[OX2H1:1]"
# An amine's nitrogen with a hydrogen, not an amide's or a sulfonamide's, not aromatic.
AMINE_NH = "[NX3;!H0;!$(N[#6,#16]=[O,S,N]):1]"
# A ketone's or an aldehyde's carbonyl carbon: no single bond to O, N or S besides its double-bonded oxygen.
CARBONYL_CARBON = "[CX3;!$(C[O,N,S]):1]"
# A sugar's ring as it hangs on an oxygen, every ring hydroxyl free: taking it off never cuts a chain of sugars.
TERMINAL_HEXOSE = "[CH1]1O[CH1]([CH2][OX2H1])[CH1]([OX2H1])[CH1]([OX2H1])[CH1]1[OX2H1]"
TERMINAL_DEOXYHEXOSE = "[CH1]1O[CH1]([CH3])[CH1]([OX2H1])[CH1]([OX2H1])[CH1]1[OX2H1]"
TERMINAL_PENTOSE = "[CH1]1O[CH2][CH1]([OX2H1])[CH1]([OX2H1])[CH1]1[OX2H1]"
GLUCURONIC_ATOMS = {"C": 6, "H": 8, "O": 6}
# Acyl groups by the acid they come from, as they hang on an oxygen, and the atoms each adds (the acid less water).
ACYLS = {
    "an acetyl": ("C(C)=O", {"C": 2, "H": 2, "O": 1}),
    "a malonyl": ("C(=O)CC(=O)O", {"C": 3, "H": 2, "O": 3}),
    "a coumaroyl": ("C(=O)C=Cc1ccc(O)cc1", {"C": 9, "H": 6, "O": 2}),
    "a feruloyl": ("C(=O)C=Cc1ccc(O)c(OC)c1", {"C": 10, "H": 8, "O": 3}),
    "a caffeoyl": ("C(=O)C=Cc1ccc(O)c(O)c1", {"C": 9, "H": 6, "O": 3}),
    "a galloyl": ("C(=O)c1cc(O)c(O)c(O)c1", {"C": 7, "H": 4, "O": 4}),
    "a benzoyl": ("C(=O)c1ccccc1", {"C": 7, "H": 4, "O": 1}),
}
PRENYL = "CC=C(C)C"
PRENYL_ATOMS = {"C": 5, "H": 8}


class EditSet(StrEnum):


    NATIVE = "native-15"
    # The 45 moves of the public tier's kinds, written here.
    DERIVATIVES = "derivatives-45"


def _removed(atoms: dict[str, int]) -> dict[str, int]:
    return {element: -count for element, count in atoms.items()}


def _added(name: str, site: str, group: str, atoms: dict[str, int]) -> StructureEdit:
    """A move that puts `group` in place of a hydrogen of `site` (an atom pattern mapped as 1)."""
    return StructureEdit(name=name, reaction=f"{site}>>[*:1]{group}", atom_change=atoms)


DERIVATIVE_EDITS = (
    # A hydroxyl in place of a hydrogen, on an aromatic carbon, a CH2 or CH3, and a CH.
    _added("add a hydroxyl to an aromatic carbon", "[cH:1]", "O", {"O": 1}),
    _added("add a hydroxyl to a methylene or a methyl", "[CX4;H2,H3:1]", "O", {"O": 1}),
    _added("add a hydroxyl to a methine", "[CX4;H1:1]", "O", {"O": 1}),
    # Methyls and other small groups.
    _added("add a methyl to an oxygen", ANY_OH, "C", {"C": 1, "H": 2}),
    _added("add a methyl to a nitrogen", "[NX3;!H0:1]", "C", {"C": 1, "H": 2}),
    _added("add a methyl to an aromatic carbon", "[cH:1]", "C", {"C": 1, "H": 2}),
    _added("add a methoxy to an aromatic carbon", "[cH:1]", "OC", {"C": 1, "H": 2, "O": 1}),
    _added("add an acetyl to an oxygen", ALCOHOL_OH, ACYLS["an acetyl"][0], ACYLS["an acetyl"][1]),
    _added("add an acetyl to an amine", AMINE_NH, ACYLS["an acetyl"][0], ACYLS["an acetyl"][1]),
    _added("add a malonyl to an oxygen", ALCOHOL_OH, ACYLS["a malonyl"][0], ACYLS["a malonyl"][1]),
    # Sugars on an oxygen, and a C-glycoside on an aromatic carbon.
    _added("add a hexose to an oxygen", ANY_OH, HEXOSE, HEXOSE_ATOMS),
    _added("add a pentose to an oxygen", ANY_OH, PENTOSE, PENTOSE_ATOMS),
    _added("add a deoxyhexose to an oxygen", ANY_OH, DEOXYHEXOSE, DEOXYHEXOSE_ATOMS),
    _added("add a glucuronic acid to an oxygen", ANY_OH, URONIC_ACID, GLUCURONIC_ATOMS),
    _added("add a hexose to an aromatic carbon", "[cH:1]", HEXOSE, HEXOSE_ATOMS),
    _added("add a sulfate to an oxygen", ALCOHOL_OH, "S(=O)(=O)O", {"S": 1, "O": 3}),
    _added("add a prenyl to an aromatic carbon", "[cH:1]", PRENYL, PRENYL_ATOMS),
    _added("add a prenyl to an oxygen", ALCOHOL_OH, PRENYL, PRENYL_ATOMS),
    _added("add an ethyl to an oxygen", ALCOHOL_OH, "CC", {"C": 2, "H": 4}),
    # Hydrogens added or taken off.
    StructureEdit(
        name="saturate a carbon-carbon double bond", reaction="[C:1]=[C:2]>>[C:1][C:2]", atom_change={"H": 2}
    ),
    StructureEdit(
        name="reduce a ketone or an aldehyde", reaction=f"{CARBONYL_CARBON}=[OX1:2]>>[C:1][O:2]", atom_change={"H": 2}
    ),
    StructureEdit(
        name="make a carbon-carbon double bond",
        reaction="[CX4;!H0:1]-[CX4;!H0:2]>>[C:1]=[C:2]",
        atom_change={"H": -2},
    ),
    StructureEdit(
        name="oxidize a secondary or primary alcohol",
        reaction="[CX4;!H0:1][OX2H1:2]>>[C:1]=[O:2]",
        atom_change={"H": -2},
    ),
    # Carboxyls, an amine and a chlorine.
    _added("add a carboxyl to an aromatic carbon", "[cH:1]", "C(=O)O", {"C": 1, "O": 2}),
    StructureEdit(
        name="oxidize a methyl to a carboxyl",
        reaction="[CH3:1][#6:2]>>[C:1](=O)(O)[*:2]",
        atom_change={"O": 2, "H": -2},
    ),
    _added("add an amine to an aromatic carbon", "[cH:1]", "N", {"N": 1, "H": 1}),
    _added("add a chlorine to an aromatic carbon", "[cH:1]", "Cl", {"Cl": 1, "H": -1}),
    # Aromatic acyls on an oxygen.
    *(
        _added(f"add {acyl} to an oxygen", ALCOHOL_OH, group, atoms)
        for acyl, (group, atoms) in ACYLS.items()
        if acyl in ("a coumaroyl", "a feruloyl", "a caffeoyl", "a galloyl", "a benzoyl")
    ),
    # Groups taken off.
    StructureEdit(
        name="remove a methyl from an oxygen", reaction="[OX2:1][CH3]>>[O:1]", atom_change={"C": -1, "H": -2}
    ),
    StructureEdit(
        name="remove a methyl from a nitrogen", reaction="[NX3:1][CH3]>>[N:1]", atom_change={"C": -1, "H": -2}
    ),
    StructureEdit(
        name="remove a hydroxyl from an aromatic carbon", reaction="[c:1][OX2H1]>>[c:1]", atom_change={"O": -1}
    ),
    StructureEdit(name="remove a hydroxyl from an sp3 carbon", reaction="[CX4:1][OX2H1]>>[C:1]", atom_change={"O": -1}),
    StructureEdit(
        name="remove an acetyl from an oxygen",
        reaction="[OX2:1][CX3](=O)[CH3]>>[O:1]",
        atom_change=_removed(ACYLS["an acetyl"][1]),
    ),
    StructureEdit(
        name="remove a hexose from an oxygen",
        reaction=f"[OX2:1]{TERMINAL_HEXOSE}>>[O:1]",
        atom_change=_removed(HEXOSE_ATOMS),
    ),
    StructureEdit(
        name="remove a pentose from an oxygen",
        reaction=f"[OX2:1]{TERMINAL_PENTOSE}>>[O:1]",
        atom_change=_removed(PENTOSE_ATOMS),
    ),
    StructureEdit(
        name="remove a deoxyhexose from an oxygen",
        reaction=f"[OX2:1]{TERMINAL_DEOXYHEXOSE}>>[O:1]",
        atom_change=_removed(DEOXYHEXOSE_ATOMS),
    ),
    StructureEdit(
        name="remove a malonyl from an oxygen",
        reaction="[OX2:1][CX3](=O)[CH2][CX3](=O)[OX2H1]>>[O:1]",
        atom_change=_removed(ACYLS["a malonyl"][1]),
    ),
    StructureEdit(
        name="remove a sulfate from an oxygen",
        reaction="[OX2:1][SX4](=O)(=O)[OX2H1]>>[O:1]",
        atom_change={"S": -1, "O": -3},
    ),
    StructureEdit(
        name="remove a prenyl",
        reaction="[c,O:1][CH2][CH1]=[CX3]([CH3])[CH3]>>[*:1]",
        atom_change=_removed(PRENYL_ATOMS),
    ),
    StructureEdit(name="remove a carboxyl", reaction="[#6:1][CX3](=O)[OX2H1]>>[*:1]", atom_change={"C": -1, "O": -2}),
    StructureEdit(
        name="remove a methoxy from an aromatic carbon",
        reaction="[c:1][OX2][CH3]>>[c:1]",
        atom_change={"C": -1, "H": -2, "O": -1},
    ),
)


def edits_of(edit_set: EditSet) -> Sequence[StructureEdit]:
    """The moves of `edit_set`."""
    return {EditSet.NATIVE: STRUCTURE_EDITS, EditSet.DERIVATIVES: DERIVATIVE_EDITS}[edit_set]
