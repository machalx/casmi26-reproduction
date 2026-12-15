
import math
from collections.abc import Sequence

import numpy as np

from src.public_stack.datamodels import QuerySpectrum

# name, molecules in the ion, charge (signed), mass shift in Da (the atoms gained less the electrons the charge adds).
ADDUCT_ROWS: tuple[tuple[str, int, int, float], ...] = (
    ("[M+H]+", 1, +1, 1.00727645217),
    ("[M+NH4]+", 1, +1, 18.03382555318),
    ("[M+Na]+", 1, +1, 22.989220701),
    ("[M+K]+", 1, +1, 38.9631581001),
    ("[M+Li]+", 1, +1, 7.0154559701),
    ("[M-H2O+H]+", 1, +1, -17.00328823157),
    ("[M-2H2O+H]+", 1, +1, -35.01385291531),
    ("[M-H2O]+", 1, +1, -18.01111326364),
    ("[M]+", 1, +1, -0.0005485799),
    ("[M+2H]2+", 1, +2, 2.01455290434),
    ("[M+3H]3+", 1, +3, 3.02182935651),
    ("[M+H+Na]2+", 1, +2, 23.996497153169997),
    ("[M+HNa]2+", 1, +2, 23.996497153169997),
    ("[M+2Na]2+", 1, +2, 45.978441402),
    ("[M+2Na-H]+", 1, +1, 44.97116494983),
    ("[M+Ca]2+", 1, +2, 39.961493820200005),
    ("[M+CH3OH+H]+", 1, +1, 33.03349120005),
    ("[M+CH3CN+H]+", 1, +1, 42.03382555318),
    ("[M+CH3CN+Na]+", 1, +1, 64.01576980201),
    ("[M+C2H4N]+", 1, +1, 42.03382555318),
    ("[M+CH5O]+", 1, +1, 33.03349120005),
    ("[M-H2N]+", 1, +1, -16.019272648839998),
    ("[M-NH3+H]+", 1, +1, -16.01927264884),
    ("[M-H5O3]+", 1, +1, -53.02441759905),
    ("[M-CH3]+", 1, +1, -15.02402367611),
    ("[M+H-CH3]+", 1, +1, -14.01619864404),
    ("[M-H]-", 1, -1, -1.00727645217),
    ("[M-2H]-", 1, -1, -2.01510148424),
    ("[M-2H]2-", 1, -2, -2.01455290434),
    ("[M-H2]2-", 1, -2, -2.01455290434),
    ("[M]-", 1, -1, 0.0005485799),
    ("[M-H2O-H]-", 1, -1, -19.01784113591),
    ("[M+CH2O2-H]-", 1, -1, 44.99820285116999),
    ("[M+HCOO]-", 1, -1, 44.99820285116999),
    ("[M+C2H4O2-H]-", 1, -1, 59.01385291531),
    ("[M+CH3COO]-", 1, -1, 59.01385291531),
    ("[M+Cl]-", 1, -1, 34.969401259899996),
    ("[M+Br]-", 1, -1, 78.9188856799),
    ("[M+Na-2H]-", 1, -1, 20.974667796659997),
    ("[M+K-2H]-", 1, -1, 36.94860519576),
    ("[M+Na-H2]-", 1, -1, 20.974667796659997),
    ("[M+K-H2]-", 1, -1, 36.94860519576),
    ("[M-CH3]-", 1, -1, -15.02292651631),
    ("[M-C3H6NO2]-", 1, -1, -88.03930485652),
    ("[M+C2F3O2]-", 1, -1, 112.98558747909999),
    ("[M+CF3COO]-", 1, -1, 112.98558747909999),
    ("[2M+H]+", 2, +1, 1.00727645217),
    ("[2M+Na]+", 2, +1, 22.989220701),
    ("[2M+K]+", 2, +1, 38.9631581001),
    ("[2M+NH4]+", 2, +1, 18.03382555318),
    ("[2M+Ca]2+", 2, +2, 39.961493820200005),
    ("[2M-H]-", 2, -1, -1.00727645217),
    ("[2M+CH2O2-H]-", 2, -1, 44.99820285116999),
    ("[2M+C2H4O2-H]-", 2, -1, 59.01385291531),
    ("[2M+Na-2H]-", 2, -1, 20.974667796659997),
    ("[2M+Cl]-", 2, -1, 34.969401259899996),
    ("[3M+H]+", 3, +1, 1.00727645217),
    ("[3M+Na]+", 3, +1, 22.989220701),
    ("[3M-H]-", 3, -1, -1.00727645217),
)
# The ten adducts of the test, the network's places 0 to 9.
FIRST_ADDUCTS = (
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
)

# The main engine's network table: the test's ten, then every other ion of the table; the unknown place follows.
NETWORK_ADDUCTS = FIRST_ADDUCTS + tuple(name for name, *_ in ADDUCT_ROWS if name not in FIRST_ADDUCTS)


class PublicAdductTable:
    """Their adducts: a spectrum's neutral mass, a molecule's, and an adduct's place in the network's table."""

    def __init__(
        self,
        rows: Sequence[tuple[str, int, int, float]] = ADDUCT_ROWS,
        network_names: Sequence[str] | None = None,
    ) -> None:
        self._ions = {name: (molecules, abs(charge), shift) for name, molecules, charge, shift in rows}
        if network_names is None:
            network_names = FIRST_ADDUCTS + tuple(name for name, _, _, _ in rows if name not in FIRST_ADDUCTS)
        self._places = {name: place for place, name in enumerate(network_names)}

    @property
    def places(self) -> int:
        """The rows of the network's adduct table: every adduct and the unknown one."""
        return len(self._places) + 1

    def index(self, adduct: str) -> int:
        """The adduct's place in the network's table; the last place for one the table lacks."""
        return self._places.get(adduct, len(self._places))

    def neutral_mass(self, precursor_mz: float, adduct: str) -> float:
        """The neutral mass of the molecule an ion of `adduct` at `precursor_mz` comes from; nan for an adduct the
        table lacks."""
        ion = self._ions.get(adduct)
        if ion is None:
            return math.nan
        molecules, charges, shift = ion
        return (precursor_mz * charges - shift) / molecules

    def precursor_mz(self, neutral_mass: float, adduct: str) -> float:
        """The m/z an ion of `adduct` shows for a molecule of `neutral_mass`, the inverse of `neutral_mass`; nan for
        an adduct the table lacks. Example: 374.06362354783 as `[M+H]+` is m/z 375.0709."""
        ion = self._ions.get(adduct)
        if ion is None:
            return math.nan
        molecules, charges, shift = ion
        return (neutral_mass * molecules + shift) / charges

    def molecule_mass(self, spectra: Sequence[QuerySpectrum]) -> float | None:
        """A molecule's neutral mass: the median over all its spectra of each one's neutral mass, the ones that are
        not finite left out; None when none is finite.

        Example: three `[M+H]+` spectra at 375.0709, 375.0712 and 375.0709 give 374.06362354783, the middle one."""
        masses = np.asarray(
            [self.neutral_mass(float(spectrum.precursor_mz), spectrum.adduct) for spectrum in spectra], dtype=np.float64
        )
        finite = masses[np.isfinite(masses)]
        return float(np.median(finite)) if len(finite) else None
