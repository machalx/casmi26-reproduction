
from collections.abc import Sequence

from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

DERIVATIVE_ROW = "derivative_row"
FORMULA = "formula"
IN_PUBCHEM = "in_pubchem"
MOVES = "moves"


def identity_columns(smiles: Sequence[str]) -> tuple[list[str], list[str]]:
    """Each structure's key (the InChIKey's first 14 characters) and formula; empty strings for one RDKit can't read
    or makes no InChI of."""
    keys, formulas = [], []
    with rdBase.BlockLogs():
        for text in smiles:
            molecule = Chem.MolFromSmiles(text)
            if molecule is None or molecule.GetNumAtoms() == 0:
                keys.append("")
                formulas.append("")
                continue
            try:
                key = Chem.MolToInchiKey(molecule)[:14]
            except Exception:  # one structure never stops the table; it then has no key
                key = ""
            keys.append(key)
            formulas.append(CalcMolFormula(molecule))
    return keys, formulas
