
from collections import Counter
from collections.abc import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from src.candidates.structure_table import EXACT_MASS
from src.chem.connectivity_key import CONNECTIVITY_KEY_LENGTH
from src.chem.structure_admission import StructureAdmission
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

# Where a structure comes from; one in both sources is one row with both flags.
IN_TRAINING = "in_training"
IN_EXTERNAL = "in_external"
ADMITTED = "admitted"
NO_KEY = "RDKit makes an InChIKey"
DUPLICATE = "a structure already admitted"


def external_structures(smiles: Iterable[str], structure_admission: StructureAdmission) -> tuple[pd.DataFrame, Counter]:
    """The admitted structures among `smiles`, one row for each `inchikey14` with its first SMILES and its exact mass,
    and how many SMILES were admitted or rejected, by reason.

    Example: `CCO`, `OCC` and `CC(=O)[O-].[Na+]` give one row, ethanol, and the counts admitted 1, a structure
    already admitted 1, one fragment 1.
    """
    counts: Counter[str] = Counter()
    rows: dict[str, tuple[str, float]] = {}
    for structure_smiles in smiles:
        broken = structure_admission.broken_rule(structure_smiles)
        if broken is not None:
            counts[broken] += 1
            continue
        with rdBase.BlockLogs():
            molecule = Chem.MolFromSmiles(structure_smiles)
            try:
                key = Chem.MolToInchiKey(molecule)[:CONNECTIVITY_KEY_LENGTH]
            except (Chem.rdchem.MolSanitizeException, ValueError, RuntimeError):
                # RDKit reads some large aromatic structures and then can't kekulize them to write the InChI.
                key = ""
        if not key:
            counts[NO_KEY] += 1
        elif key in rows:
            counts[DUPLICATE] += 1
        else:
            rows[key] = (structure_smiles, Descriptors.ExactMolWt(molecule))
            counts[ADMITTED] += 1
    table = pd.DataFrame(
        {
            STRUCTURE_KEY: list(rows),
            SMILES: [structure_smiles for structure_smiles, _ in rows.values()],
            EXACT_MASS: np.array([mass for _, mass in rows.values()], dtype=np.float64),
        }
    )
    return table, counts


def combined_structures(training_table: pd.DataFrame, external_table: pd.DataFrame | None) -> pd.DataFrame:
    """One row for each structure of either table (each a `structure_table`), with where it comes from. A structure in
    both keeps the training data's SMILES and mass.

    Example: ethanol in both tables and methanol only in the external one give two rows: ethanol with both flags,
    methanol with `in_external` alone.
    """
    training = training_table[[STRUCTURE_KEY, SMILES, EXACT_MASS]].assign(**{IN_TRAINING: True, IN_EXTERNAL: False})
    if external_table is None or external_table.empty:
        return training.reset_index(drop=True)
    in_both = training[STRUCTURE_KEY].isin(set(external_table[STRUCTURE_KEY])).to_numpy()
    training = training.assign(**{IN_EXTERNAL: in_both})
    only_external = external_table[~external_table[STRUCTURE_KEY].isin(set(training[STRUCTURE_KEY]))]
    only_external = only_external[[STRUCTURE_KEY, SMILES, EXACT_MASS]].assign(**{IN_TRAINING: False, IN_EXTERNAL: True})
    return pd.concat([training, only_external], ignore_index=True)
