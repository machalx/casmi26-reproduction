
import logging

import numpy as np
import pandas as pd

from src.chem.mass import exact_mass
from src.spectra.repository.competition_data_repository import SMILES, STRUCTURE_KEY

logger = logging.getLogger(__name__)

EXACT_MASS = "exact_mass"


def structure_table(training_structures: pd.DataFrame) -> pd.DataFrame:
    """One row per `inchikey14` of `training_structures` (the repository's one row per spectrum): the key, its first
    SMILES and its exact mass. Structures RDKit can't read are left out and counted.

    Example: 2,539,608 training spectra give 275,810 structures, in about 12 s.
    """
    structures = training_structures.drop_duplicates(STRUCTURE_KEY)[[STRUCTURE_KEY, SMILES]].astype(str)
    masses = np.array([exact_mass(smiles) or np.nan for smiles in structures[SMILES]], dtype=np.float64)
    readable = ~np.isnan(masses)
    if not readable.all():
        logger.warning("RDKit can't read %d structures' SMILES; they are left out", (~readable).sum())
    return structures.assign(**{EXACT_MASS: masses})[readable].reset_index(drop=True)
