
from pathlib import Path

import numpy as np
import pandas as pd

from src.spectra.repository.competition_data_repository import (
    ADDUCT,
    INSTRUMENT,
    INTENSITIES,
    MZS,
    PRECURSOR_MZ,
    SMILES,
    STRUCTURE_KEY,
)

MASSSPECGYM_DIR = Path("external") / "massspecgym"
MASSSPECGYM_TSV = "MassSpecGym1.5.tsv"

MASSSPECGYM_REVISION = "018a9542378725cf5620423f930608730c36dd8c"
MASSSPECGYM_URL = (
    f"https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/{MASSSPECGYM_REVISION}/data/{MASSSPECGYM_TSV}"
)
MASSSPECGYM_SHA256 = "50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a"
MASSSPECGYM_RELEASE = "massspecgym-1.5"

# MassSpecGym's own columns kept beside ours.
IDENTIFIER = "identifier"
FOLD = "fold"
# A number as the library deposited it: eV for some spectra, NCE for others, and no column says which.
DEPOSITED_ENERGY = "collision_energy"
FOLDS = ("train", "val", "test")


class MassSpecGymRepository:
    """Reads the downloaded `MassSpecGym1.5.tsv` under `data_dir`."""

    def __init__(self, data_dir: Path, file_name: str = MASSSPECGYM_TSV):
        self.data_dir = data_dir
        self.file_name = file_name

    @property
    def path(self) -> Path:
        return self.data_dir / MASSSPECGYM_DIR / self.file_name

    def read(self) -> pd.DataFrame:
        """One row per spectrum, in file order: `identifier`, `inchikey14` (as deposited), `normalized_smiles`,
        `adduct`, `precursor_mz`, the peaks as float arrays (`ms2_mzs`, `ms2_normalized_intensities`, the strongest
        peak 1), `instrument_type`, `collision_energy` (missing when not deposited) and `fold`."""
        table = pd.read_csv(
            self.path,
            sep="\t",
            usecols=[
                IDENTIFIER,
                "mzs",
                "intensities",
                "smiles",
                "inchikey",
                "adduct",
                "precursor_mz",
                "instrument_type",
                DEPOSITED_ENERGY,
                FOLD,
            ],
            dtype={IDENTIFIER: str, "inchikey": str, "smiles": str, "adduct": str, "instrument_type": str, FOLD: str},
        )
        table = table.rename(
            columns={"inchikey": STRUCTURE_KEY, "smiles": SMILES, "adduct": ADDUCT, "instrument_type": INSTRUMENT}
        )
        table[MZS] = [_peaks(text) for text in table.pop("mzs")]
        intensities = [_peaks(text) for text in table.pop("intensities")]
        table[INTENSITIES] = [values / values.max() if values.size else values for values in intensities]
        table[PRECURSOR_MZ] = table[PRECURSOR_MZ].astype(float)
        return table[
            [
                IDENTIFIER,
                STRUCTURE_KEY,
                SMILES,
                ADDUCT,
                PRECURSOR_MZ,
                MZS,
                INTENSITIES,
                INSTRUMENT,
                DEPOSITED_ENERGY,
                FOLD,
            ]
        ]


def _peaks(text: str) -> np.ndarray:
    if not isinstance(text, str) or not text:
        return np.zeros(0)
    return np.array(text.split(","), dtype=np.float64)
