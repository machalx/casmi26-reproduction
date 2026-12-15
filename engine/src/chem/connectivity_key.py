
from functools import lru_cache

from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

CONNECTIVITY_KEY_LENGTH = 14
# Named by every cache of connectivity keys, so that keys computed another way are never read. 2: the stereochemistry

CONNECTIVITY_KEY_VERSION = "2"


@lru_cache(maxsize=250_000)
def heavy_atom_signature(smiles: str) -> tuple[tuple[int, int], ...] | None:
    """Order- and tautomer-invariant heavy-atom composition `(atomic_num, count)` sorted tuple, or None."""
    if not smiles:
        return None
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return None
    counts: dict[int, int] = {}
    for atom in molecule.GetAtoms():
        atomic_num = atom.GetAtomicNum()
        if atomic_num != 1:
            counts[atomic_num] = counts.get(atomic_num, 0) + 1
    return tuple(sorted(counts.items()))


class ConnectivityKeyer:
    """Turns SMILES into connectivity keys, as the competition's scorer does, and remembers the keys it computed."""

    def __init__(self, cache_size: int | None = 1_000_000):
        self._tautomer_enumerator = rdMolStandardize.TautomerEnumerator()
        self.key = lru_cache(maxsize=cache_size)(self._key)

    def _key(self, smiles: str) -> str | None:
        """`smiles`'s connectivity key, or None when RDKit can't read it or makes no InChI of it."""
        with rdBase.BlockLogs():  # RDKit logs every SMILES it can't parse; a submission's invalid ones are expected
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None or molecule.GetNumAtoms() == 0:
                return None
            return self.molecule_key(molecule)

    def molecule_key(self, molecule: Chem.Mol) -> str | None:
        """The scorer key of an already parsed, nonempty molecule. The molecule is left as it was."""
        flat = Chem.Mol(molecule)
        Chem.RemoveStereochemistry(flat)
        inchikey = Chem.MolToInchiKey(self._tautomer_enumerator.Canonicalize(flat))
        return inchikey[:CONNECTIVITY_KEY_LENGTH] or None
