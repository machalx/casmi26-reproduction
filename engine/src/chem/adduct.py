
from src.common.datamodels import FrozenModel

# Monoisotopic atomic masses and the electron's, in Da (NIST).
HYDROGEN = 1.00782503207
CARBON = 12.0
NITROGEN = 14.0030740048
OXYGEN = 15.99491461956
SODIUM = 22.9897692809
CHLORINE = 34.96885268
POTASSIUM = 38.96370668
# Read by the derivative moves (a sulfate added or taken off), never by an adduct.
SULFUR = 31.97207117
ELECTRON = 0.00054857990946
PROTON = HYDROGEN - ELECTRON
WATER = 2 * HYDROGEN + OXYGEN
ATOM_MASSES = {
    "H": HYDROGEN,
    "C": CARBON,
    "N": NITROGEN,
    "O": OXYGEN,
    "Na": SODIUM,
    "S": SULFUR,
    "Cl": CHLORINE,
    "K": POTASSIUM,
}


class UnknownAdductError(ValueError):
    """An adduct this table doesn't hold: never read it as `[M+H]+`."""


class Adduct(FrozenModel):
    """One adduct: `[M+H]+` is one molecule, plus a hydrogen atom, minus an electron, charge +1."""

    name: str
    # The atoms the ion gains over its molecules, negative when it loses them. `[M-H2O+H]+` gains a hydrogen and loses
    # a water: one hydrogen and one oxygen fewer, {"H": -1, "O": -1}.
    atom_change: dict[str, int]
    charge: int
    molecule_count: int = 1

    @property
    def atom_mass_change(self) -> float:
        """The mass of the atoms gained, negative when lost. `[M-H2O+H]+`: -17.002740 Da."""
        return sum(ATOM_MASSES[element] * count for element, count in self.atom_change.items())

    @property
    def mass_shift(self) -> float:
        """Δ: the ion's mass minus its molecules' mass, electrons included. `[M+H]+`: +1.007276 Da."""
        return self.atom_mass_change - self.charge * ELECTRON

    def precursor_mz(self, neutral_mass: float) -> float:
        """The m/z of this adduct of a molecule of `neutral_mass` Da."""
        return (self.molecule_count * neutral_mass + self.mass_shift) / abs(self.charge)

    def neutral_mass(self, precursor_mz: float) -> float:
        """The neutral mass of the molecule an ion of this adduct at `precursor_mz` comes from."""
        return (abs(self.charge) * precursor_mz - self.mass_shift) / self.molecule_count


STANDARD_IONS = frozenset(("[M+H]+", "[M-H]-"))


# The ten adducts of the test spectra (the competition's Data tab). The training data has many more; a spectrum with one

TEST_ADDUCTS: dict[str, Adduct] = {
    adduct.name: adduct
    for adduct in (
        Adduct(name="[M+H]+", atom_change={"H": 1}, charge=1),
        Adduct(name="[M+NH4]+", atom_change={"N": 1, "H": 4}, charge=1),
        Adduct(name="[M-H2O+H]+", atom_change={"H": -1, "O": -1}, charge=1),
        Adduct(name="[M-2H2O+H]+", atom_change={"H": -3, "O": -2}, charge=1),
        Adduct(name="[M+Na]+", atom_change={"Na": 1}, charge=1),
        Adduct(name="[M+K]+", atom_change={"K": 1}, charge=1),
        Adduct(name="[M-H]-", atom_change={"H": -1}, charge=-1),
        Adduct(name="[M-H2O-H]-", atom_change={"H": -3, "O": -1}, charge=-1),
        Adduct(name="[M+CH2O2-H]-", atom_change={"C": 1, "H": 1, "O": 2}, charge=-1),
        Adduct(name="[M+Cl]-", atom_change={"Cl": 1}, charge=-1),
    )
}


# For a query adduct, the adduct whose reference spectra stand in when a candidate has none of the query's own

# and is then `[M+H]+`; `[M+CH2O2-H]-` and `[M+Cl]-` lose their acid and are then `[M-H]-`; `[M-H2O+H]+` is itself a
# fragment of `[M+H]+`. `[M+Na]+` and `[M+K]+` keep the metal in most fragments, so their stand-in matches worse.
# The other four test adducts have none: they were not measured.
RELATED_ADDUCTS: dict[str, str] = {
    "[M+NH4]+": "[M+H]+",
    "[M+Na]+": "[M+H]+",
    "[M+K]+": "[M+H]+",
    "[M-H2O+H]+": "[M+H]+",
    "[M+CH2O2-H]-": "[M-H]-",
    "[M+Cl]-": "[M-H]-",
}


def adduct_named(name: str) -> Adduct:
    """The test adduct called `name`. Raises UnknownAdductError for any other."""
    try:
        return TEST_ADDUCTS[name]
    except KeyError:
        raise UnknownAdductError(f"unknown adduct {name!r}; known: {sorted(TEST_ADDUCTS)}") from None


def mass_error_ppm(observed: float, theoretical: float) -> float:
    """The error of `observed` against `theoretical`, both the m/z of the same ion, in parts per million.

    150.0526 against 150.0520 is +4.0 ppm.
    """
    return (observed - theoretical) / theoretical * 1e6
