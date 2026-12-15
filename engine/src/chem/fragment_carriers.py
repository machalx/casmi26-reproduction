"""Masses and carrier offsets used by query-to-fragment comparisons."""

# Atomic masses used by the published fragment re-ranker and the released BMAP2 image model.
ATOM_MASSES = {
    "C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.9949146196, "P": 30.97376163, "S": 31.97207100,
    "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809,
    "K": 38.96370668, "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213,
}  # fmt: skip
HYDROGEN = ATOM_MASSES["H"]
ELECTRON = 0.00054857990
PROTON = HYDROGEN - ELECTRON
AMMONIUM = ATOM_MASSES["N"] + 4 * HYDROGEN
FORMATE = ATOM_MASSES["C"] + 2 * HYDROGEN + 2 * ATOM_MASSES["O"]
CARRIERS_BY_ADDUCT = {
    "[M+H]+": (PROTON,),
    "[M-H2O+H]+": (PROTON,),
    "[M-2H2O+H]+": (PROTON,),
    "[M+H-H2O]+": (PROTON,),
    "[M+NH4]+": (PROTON, AMMONIUM - ELECTRON),
    "[M+Na]+": (PROTON, ATOM_MASSES["Na"] - ELECTRON),
    "[M+K]+": (PROTON, ATOM_MASSES["K"] - ELECTRON),
    "[M-H]-": (-PROTON,),
    "[M-H2O-H]-": (-PROTON,),
    "[M+CH2O2-H]-": (-PROTON, FORMATE - PROTON),
    "[M+Cl]-": (-PROTON, ATOM_MASSES["Cl"] + ELECTRON),
}


def carriers(adduct: str, mode: int) -> tuple[float, ...]:
    """The charge carriers an adduct allows: its own, else the proton by the adduct's last sign, else by the mode."""
    known = CARRIERS_BY_ADDUCT.get(adduct)
    if known is not None:
        return known
    if isinstance(adduct, str) and adduct.endswith("-"):
        return (-PROTON,)
    if isinstance(adduct, str) and adduct.endswith("+"):
        return (PROTON,)
    return (PROTON,) if mode > 0 else (-PROTON,)
