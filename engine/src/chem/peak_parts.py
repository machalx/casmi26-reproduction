
import numpy as np

from src.chem.adduct import TEST_ADDUCTS
from src.chem.formula import FORMULA_ELEMENTS, formula_vector
from src.chem.fragment_formula import FragmentExplainer


NAME_TOLERANCE_PPM = 10.0
NAME_MIN_TOLERANCE = 0.002


def ion_formula_vector(formula: np.ndarray, adduct_name: str) -> np.ndarray | None:
    """The precursor ion's formula vector: `formula` (a neutral formula vector) with the adduct's atoms. None for an
    adduct of more than one molecule or one the test does not use. C15H10O7 as `[M+H]+` is C15H11O7."""
    adduct = TEST_ADDUCTS.get(adduct_name)
    if adduct is None or adduct.molecule_count != 1:
        return None
    return np.asarray(formula, dtype=np.int64) + formula_vector(adduct.atom_change)


class PeakPartNamer:
    """Names a spectrum's peaks under a formula and an adduct."""

    def __init__(self, fragment_explainer: FragmentExplainer):
        self.fragment_explainer = fragment_explainer

    def parts(self, mzs: np.ndarray, ion: np.ndarray | None, charge: int) -> tuple[np.ndarray, np.ndarray]:
        """Whether each of `mzs` is named (a padding peak, m/z 0, never is) and the part that names it (a formula
        vector a peak, zeros for an unnamed one), under the ion `ion`; nothing is named without an ion."""
        mzs = np.asarray(mzs, dtype=np.float64)
        named = np.zeros(len(mzs), dtype=bool)
        parts = np.zeros((len(mzs), len(FORMULA_ELEMENTS)), dtype=np.int64)
        if ion is None:
            return named, parts
        names = self.fragment_explainer.named_parts(
            ion, charge, np.where(mzs > 0, mzs, -1.0), NAME_TOLERANCE_PPM, NAME_MIN_TOLERANCE
        )
        named = names.named & (mzs > 0)
        parts[named] = names.parts[named]
        return named, parts

    def spectrum_parts(
        self, mzs: np.ndarray, formula: np.ndarray, adduct_name: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """`parts` of one spectrum under the neutral `formula` and its adduct, with the ion (None for an adduct that
        names nothing)."""
        ion = ion_formula_vector(formula, adduct_name)
        adduct = TEST_ADDUCTS.get(adduct_name)
        named, parts = self.parts(mzs, ion, adduct.charge if adduct is not None else 1)
        return named, parts, ion
