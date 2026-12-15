
from collections.abc import Sequence

import numpy as np

from src.chem.adduct import TEST_ADDUCTS
from src.chem.mass import exact_mass

# The band a stored precursor is counted "within" by the audit (`dataset_audit off-precursor`), in ppm.
OFF_PRECURSOR_PPM = 20.0
# A stored precursor further than this from its label's m/z, in daltons, carries a wrong label (review B9, the

# are unit-resolution instruments and riken's wide measured errors, rightly labelled).
OFF_PRECURSOR_DA = 0.5
OFF_PRECURSOR_DA_HELP = (
    "With --leave-out-off-precursor: the distance, in daltons, beyond which a stored precursor contradicts its "
    "label. 0.5 by default: the label is wrong beyond it (22,589 rows, 1.1%); 20 ppm would drop 38,000 rightly "
    "labelled rows of unit-resolution and poorly calibrated instruments too."
)
# `--leave-out-off-precursor`, the same option in the four trainers (fingerprint, towers, decoder, forward).
OFF_PRECURSOR_HELP = (
    "Review B9, off by default: leave out the training spectra (a supplement's too) whose stored precursor m/z is "
    "more than --off-precursor-da (0.5 Da) from the m/z of their own structure and adduct; the tuning and held-out "
    "structures stay as they were."
)


def computed_precursors(smiles: Sequence[str], adducts: Sequence[str]) -> np.ndarray:
    """Each row's precursor m/z computed from its structure's exact mass and its adduct; NaN when RDKit cannot read
    the structure or the adduct is not one of the test's ten. A structure's mass is computed once."""
    masses: dict[str, float] = {}
    found = np.full(len(smiles), np.nan)
    for position, (text, adduct_name) in enumerate(zip(smiles, adducts, strict=True)):
        adduct = TEST_ADDUCTS.get(str(adduct_name))
        if adduct is None:
            continue
        text = str(text)
        if text not in masses:
            mass = exact_mass(text)
            masses[text] = np.nan if mass is None else mass
        found[position] = adduct.precursor_mz(masses[text])
    return found


def precursor_errors_ppm(smiles: Sequence[str], adducts: Sequence[str], precursor_mzs: np.ndarray) -> np.ndarray:
    """Each row's stored precursor against its computed one, in ppm of the computed; NaN where it is not known."""
    computed = computed_precursors(smiles, adducts)
    return (np.asarray(precursor_mzs, dtype=np.float64) - computed) / computed * 1e6


def off_precursor(
    smiles: Sequence[str], adducts: Sequence[str], precursor_mzs: np.ndarray, daltons: float = OFF_PRECURSOR_DA
) -> np.ndarray:
    """A mask of the rows whose stored precursor is more than `daltons` from its label's m/z (an unknown one is
    kept). The threshold is in daltons, not ppm: beyond half a dalton the label is wrong, whatever the instrument;
    inside it a row may be a rightly labelled spectrum of a unit-resolution instrument (0.1 to 0.3 Da off) or of a
    poorly calibrated one (riken's Orbitrap and QTOF rows reach 30 ppm)."""
    computed = computed_precursors(smiles, adducts)
    errors = np.asarray(precursor_mzs, dtype=np.float64) - computed
    return np.isfinite(errors) & (np.abs(errors) > daltons)
