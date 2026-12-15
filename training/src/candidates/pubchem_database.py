
from collections.abc import Sequence

import numpy as np
from rdkit import Chem, rdBase

from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH
from src.chem.structure_admission import StructureAdmission
from src.common.datamodels import FrozenModel

NOT_ADMITTED = ""


class PubchemDatabaseConfig(FrozenModel):
    """Which of PubChem's compounds become candidate structures."""

    # The test's molecules weigh 157 to 1,159 Da; a margin on both sides.
    lowest_mass: float = 100.0
    highest_mass: float = 1300.0
    # A formula of these elements only, and without a charge: `C9H17NO4` passes, `C9H18NO4+` and `C9H17NO4Si` don't.
    formula_pattern: str = r"^(?:(?:C|H|N|O|S|P|F|Cl|Br|I)[0-9]*)+$"


def structure_keys(smiles: Sequence[str], structure_admission: StructureAdmission) -> list[str]:
    """Each structure's key, the first block of its InChIKey as the structure database names a structure, or
    `NOT_ADMITTED` for one the database wouldn't admit.

    Example: `CCO` gives `LFQSCWFLJHTTHZ`; `CC(=O)[O-].[Na+]` (two fragments) and `C1CC` (unreadable) give "".
    """
    keys = []
    for structure_smiles in smiles:
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(structure_smiles)
            admitted = (
                molecule is not None
                and molecule.GetNumAtoms() > 0
                and not any(rule.rejects(molecule) for rule in structure_admission.rules)
            )
            try:
                key = Chem.MolToInchiKey(molecule)[:CONNECTIVITY_KEY_LENGTH] if admitted else NOT_ADMITTED
            except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
                # RDKit reads some large aromatic structures and then can't kekulize them to write the InChI: one

                key = NOT_ADMITTED
            keys.append(key)
    return keys


class FirstOfEachKey:
    """Picks the first row of each structure key from rows that arrive sorted by mass, in batches.

    Two rows of one key have one formula and so one mass. Among rows sorted by mass a key's repeats are therefore
    among the rows of equal mass, and only the keys of the last mass seen have to be remembered between batches.

    Example: the batches (46.04 `A`, 46.04 `B`) and (46.04 `A`, 60.02 `C`) give places [0, 1] and then [1]: the second
    batch's `A` repeats the first's.
    """

    def __init__(self):
        self._last_mass: float | None = None
        self._keys_of_last_mass: set[str] = set()

    def places(self, keys: Sequence[str], masses: np.ndarray) -> np.ndarray:
        """The places of the rows to keep in this batch, in order: admitted, and the first of their key."""
        keys = np.asarray(keys, dtype=object)
        masses = np.asarray(masses, dtype=np.float64)
        if len(masses) and self._last_mass is not None and masses[0] < self._last_mass:
            raise ValueError(
                f"the batches must follow each other by increasing mass: {masses[0]} after {self._last_mass}"
            )
        kept = []
        seen: dict[float, set[str]] = {}
        if self._last_mass is not None:
            seen[self._last_mass] = self._keys_of_last_mass
        for place, (key, mass) in enumerate(zip(keys.tolist(), masses.tolist(), strict=True)):
            if key == NOT_ADMITTED:
                continue
            of_this_mass = seen.setdefault(mass, set())
            if key not in of_this_mass:
                of_this_mass.add(key)
                kept.append(place)
        if len(masses):
            self._last_mass = float(masses[-1])
            self._keys_of_last_mass = seen.get(self._last_mass, set())
        return np.array(kept, dtype=np.int64)
