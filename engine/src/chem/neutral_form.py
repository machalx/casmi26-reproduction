
from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

_CHARGE_SIGNS = ("+", "-")


class NeutralFormer:
    """Turns a SMILES into its neutral form, and remembers what it computed: a library repeats its structures."""

    def __init__(self) -> None:
        self._uncharger = rdMolStandardize.Uncharger()
        self._known: dict[str, str] = {}

    def neutral_smiles(self, smiles: str) -> str:
        """`smiles` with the charges a hydrogen removes neutralized. The SMILES as given when it writes no charge,
        when RDKit cannot read it, or when its net charge stays what it was: a text that needs no change is never
        rewritten."""
        if not any(sign in smiles for sign in _CHARGE_SIGNS):
            return smiles
        if smiles not in self._known:
            self._known[smiles] = self._neutral(smiles)
        return self._known[smiles]

    def _neutral(self, smiles: str) -> str:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                return smiles
            charge = Chem.GetFormalCharge(molecule)
            if charge == 0:
                return smiles
            neutral = self._uncharger.uncharge(Chem.Mol(molecule))
            if Chem.GetFormalCharge(neutral) == charge:
                return smiles
            return Chem.MolToSmiles(neutral)
