
import numpy as np
import torch
from pydantic import ConfigDict

from src.chem.adduct import TEST_ADDUCTS
from src.chem.formula import FORMULA_ELEMENTS, formula_vector
from src.chem.fragment_formula import FragmentExplainer, NamedParts
from src.common.datamodels import FrozenModel
from src.decoder.datamodels import FormulaHypothesis

NAME_FEATURES = 3 + 2 * len(FORMULA_ELEMENTS) + 3
COUNT_SCALE = 10.0
ERROR_SCALE = 10.0
RINGS_SCALE = 20.0
FITTING_SCALE = 4.0


def name_features(names: NamedParts, ion: np.ndarray) -> np.ndarray:
    """One row of `NAME_FEATURES` numbers a peak of `names` (named under the ion `ion`, a formula vector)."""
    count = len(names.named)
    features = np.zeros((count, NAME_FEATURES), dtype=np.float32)
    named = names.named
    if not named.any():
        return features
    ion = np.asarray(ion, dtype=np.float64)
    elements = len(FORMULA_ELEMENTS)
    parts = names.parts.astype(np.float64)
    of_ion = np.divide(parts, ion[None, :], out=np.zeros_like(parts), where=ion[None, :] > 0)
    features[:, 0] = named
    features[:, 1] = named & (names.fitting > 1)
    features[:, 2] = np.where(named, np.log2(1 + names.fitting) / FITTING_SCALE, 0.0)
    features[:, 3 : 3 + elements] = np.where(named[:, None], of_ion, 0.0)
    features[:, 3 + elements : 3 + 2 * elements] = np.where(named[:, None], parts / COUNT_SCALE, 0.0)
    features[:, 3 + 2 * elements] = np.where(named, names.errors_ppm / ERROR_SCALE, 0.0)
    features[:, 4 + 2 * elements] = np.where(named, names.twice_rings / RINGS_SCALE, 0.0)
    features[:, 5 + 2 * elements] = named & names.radical
    return features


def named_share(features: np.ndarray, intensities: np.ndarray) -> float:
    """The share of a group's intensity that is named: what the group's token is told. 0 for no intensity."""
    total = float(np.sum(intensities))
    return float(np.sum(intensities[features[:, 0] > 0])) / total if total > 0 else 0.0



NAME_TOLERANCE_PPM = 10.0
NAME_MIN_TOLERANCE = 0.002


def ion_vector(formula: FormulaHypothesis, adduct_name: str) -> np.ndarray | None:
    """The precursor ion's formula vector: the formula written for with the adduct's atoms. None for an adduct of
    more than one molecule, or an element outside the formula vectors; a negative count is kept (it names nothing).

    Example: C15H10O7 as `[M+H]+` is C15H11O7."""
    adduct = TEST_ADDUCTS.get(adduct_name)
    if adduct is None or adduct.molecule_count != 1:
        return None
    try:
        return formula_vector({**formula.element_counts, "H": formula.hydrogens}) + formula_vector(adduct.atom_change)
    except ValueError:
        return None


class CompactNames(FrozenModel):
    """Peaks' names as they are kept for training, one row a spectrum, one column a peak: what `name_features` is
    made from, in a seventeenth of its size. A peak is named when a part fits it (`fitting` above 0)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    fitting: np.ndarray  # uint8, capped at 255
    parts: np.ndarray  # int8, (spectra, peaks, 12)
    errors_ppm: np.ndarray  # float16
    twice_rings: np.ndarray  # int8
    radical: np.ndarray  # bool
    ions: np.ndarray  # int16, (spectra, 12): each spectrum's precursor ion


class PeakNamer:

    def __init__(self, explainer: FragmentExplainer):
        self.explainer = explainer

    def names(self, mzs: np.ndarray, ion: np.ndarray | None, charge: int) -> NamedParts:
        """The names of `mzs` (0 for a padding peak, which stays unnamed) under the ion `ion`; none for no ion."""
        mzs = np.asarray(mzs, dtype=np.float64)
        names = self.explainer.named_parts(
            np.zeros(len(FORMULA_ELEMENTS), dtype=np.int64) - 1 if ion is None else ion,
            charge,
            np.where(mzs > 0, mzs, -1.0),
            NAME_TOLERANCE_PPM,
            NAME_MIN_TOLERANCE,
        )
        return names

    def features(
        self, mzs: np.ndarray, intensities: np.ndarray, formula: FormulaHypothesis, adduct_name: str
    ) -> tuple[np.ndarray, float]:
        """The 30 numbers of each peak of one spectrum and the share of its intensity that is named."""
        ion = ion_vector(formula, adduct_name)
        adduct = TEST_ADDUCTS.get(adduct_name)
        names = self.names(mzs, ion, adduct.charge if adduct is not None else 1)
        features = name_features(names, ion if ion is not None else np.zeros(len(FORMULA_ELEMENTS)))
        return features, named_share(features, np.asarray(intensities))

    def compact(self, mzs: np.ndarray, ions: np.ndarray, charges: np.ndarray) -> CompactNames:
        """The names of many spectra's peaks (`mzs`, one row a spectrum), each under its own ion; an ion with a
        negative count names nothing."""
        spectra, peaks = mzs.shape
        elements = len(FORMULA_ELEMENTS)
        compact = CompactNames(
            fitting=np.zeros((spectra, peaks), dtype=np.uint8),
            parts=np.zeros((spectra, peaks, elements), dtype=np.int8),
            errors_ppm=np.zeros((spectra, peaks), dtype=np.float16),
            twice_rings=np.zeros((spectra, peaks), dtype=np.int8),
            radical=np.zeros((spectra, peaks), dtype=bool),
            ions=np.asarray(ions, dtype=np.int16),
        )
        for row in range(spectra):
            names = self.names(mzs[row], ions[row], int(charges[row]))
            compact.fitting[row] = np.minimum(names.fitting, 255)
            compact.parts[row] = np.clip(names.parts, -128, 127)
            compact.errors_ppm[row] = names.errors_ppm
            compact.twice_rings[row] = np.clip(names.twice_rings, -128, 127)
            compact.radical[row] = names.radical
        return compact


def name_feature_tensor(
    fitting: torch.Tensor,
    parts: torch.Tensor,
    errors_ppm: torch.Tensor,
    twice_rings: torch.Tensor,
    radical: torch.Tensor,
    ions: torch.Tensor,
) -> torch.Tensor:
    """`name_features` of compact names on the device: `fitting`, `errors_ppm`, `twice_rings`, `radical` (..., peaks),
    `parts` (..., peaks, 12), `ions` (..., 12) each spectrum's ion. The same 30 numbers a peak."""
    named = fitting > 0
    named_float = named.float()
    parts = parts.float()
    ions = ions.float()[..., None, :]
    of_ion = torch.where(ions > 0, parts / ions.clamp_min(1), torch.zeros_like(parts))
    fitting_float = fitting.float()
    return torch.cat(
        [
            named_float[..., None],
            (named & (fitting > 1)).float()[..., None],
            (torch.log2(1 + fitting_float) / FITTING_SCALE * named_float)[..., None],
            of_ion * named_float[..., None],
            parts / COUNT_SCALE * named_float[..., None],
            (errors_ppm.float() / ERROR_SCALE * named_float)[..., None],
            (twice_rings.float() / RINGS_SCALE * named_float)[..., None],
            (named & radical).float()[..., None],
        ],
        dim=-1,
    )
