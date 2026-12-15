
import math
import re
from collections.abc import Mapping
from functools import lru_cache

import numpy as np
import torch
from rdkit import Chem

ROUND_TRIP_ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "B")
# The counts' columns: the elements, every other element's atoms together, the nominal mass.
OTHER_ATOMS = len(ROUND_TRIP_ELEMENTS)
NOMINAL_MASS = OTHER_ATOMS + 1
FORMULA_COLUMNS = NOMINAL_MASS + 1
# The leg's inputs: a log count for each element, the double bond equivalent, three ratios to carbon, the heteroatoms
# and the nominal mass.
FORMULA_LEG_FEATURES = len(ROUND_TRIP_ELEMENTS) + 6
NOMINAL_MASS_SCALE = 1000.0
# What each element adds to the double bond equivalent: carbon and silicon one, nitrogen, phosphorus and boron a half,
# hydrogen and the halogens minus a half, oxygen and sulfur nothing; 1 is added to the sum.
DOUBLE_BOND_WEIGHTS = np.array([1.0, -0.5, 0.5, 0.0, 0.5, 0.0, -0.5, -0.5, -0.5, -0.5, 1.0, 0.5])
_CARBON, _HYDROGEN = ROUND_TRIP_ELEMENTS.index("C"), ROUND_TRIP_ELEMENTS.index("H")
_NITROGEN, _OXYGEN = ROUND_TRIP_ELEMENTS.index("N"), ROUND_TRIP_ELEMENTS.index("O")
_ATOM = re.compile(r"([A-Z][a-z]?)(\d*)")
_CHARGE = re.compile(r"[+-]\d*$")
_ELEMENT_COLUMN = {symbol: index for index, symbol in enumerate(ROUND_TRIP_ELEMENTS)}
_PERIODIC_TABLE = Chem.GetPeriodicTable()
_ISOTOPE_NUMBER: dict[str, int] = {}
_ISOTOPE_MASS: dict[str, float] = {}


def _isotope_number(symbol: str) -> int:
    number = _ISOTOPE_NUMBER.get(symbol)
    if number is None:
        try:
            number = _PERIODIC_TABLE.GetMostCommonIsotope(symbol)
        except RuntimeError:
            number = 0
        _ISOTOPE_NUMBER[symbol] = number
    return number


def _isotope_mass(symbol: str) -> float:
    mass = _ISOTOPE_MASS.get(symbol)
    if mass is None:
        mass = float(_PERIODIC_TABLE.GetMostCommonIsotopeMass(symbol))
        _ISOTOPE_MASS[symbol] = mass
    return mass


def neutral_formula(formula: str) -> str:
    """A formula as RDKit writes it with its charge left aside: `C10H12N+` gives `C10H12N`."""
    return _CHARGE.sub("", formula.strip())


@lru_cache(maxsize=65_536)
def _formula_counts_cached(text: str) -> np.ndarray | None:
    if not text:
        return None
    counts = np.zeros(FORMULA_COLUMNS, dtype=np.int64)
    position = 0
    for match in _ATOM.finditer(text):
        if match.start() != position:
            return None
        position = match.end()
        symbol, number = match.group(1), int(match.group(2) or 1)
        mass_number = _isotope_number(symbol)
        if mass_number <= 0:
            return None
        counts[_ELEMENT_COLUMN.get(symbol, OTHER_ATOMS)] += number
        counts[NOMINAL_MASS] += number * mass_number
    if position != len(text):
        return None
    counts.flags.writeable = False
    return counts


def formula_counts(formula: str) -> np.ndarray | None:
    """The counts (`FORMULA_COLUMNS`, int64) of a formula written as RDKit writes it (`C15H10O7`, a charge such as
    `+` or `-2` at its end left aside); None for an empty formula or one of an element RDKit does not know.

    Example: `C2H6O` gives 2, 6, 0, 1, eight zeros, 0 others and a nominal mass of 46."""
    text = _CHARGE.sub("", formula.strip())
    if not text:
        return None
    cached = _formula_counts_cached(text)
    return None if cached is None else cached.copy()


def formula_leg_inputs(counts: torch.Tensor) -> torch.Tensor:
    """The formula leg's inputs (..., `FORMULA_LEG_FEATURES`) of counts (..., `FORMULA_COLUMNS`), as float32.

    Example: C2H6O gives log(3), log(7), 0, log(2), eight zeros, a double bond equivalent of 0, H/C 3, N/C 0, O/C 0.5,
    1 heteroatom and 0.046."""
    counts = counts.float()
    elements = counts[..., :OTHER_ATOMS]
    weights = torch.as_tensor(DOUBLE_BOND_WEIGHTS, dtype=torch.float32, device=counts.device)
    double_bonds = 1.0 + elements @ weights
    carbon = elements[..., _CARBON].clamp_min(1.0)
    heteroatoms = elements.sum(dim=-1) - elements[..., _CARBON] - elements[..., _HYDROGEN] + counts[..., OTHER_ATOMS]
    return torch.cat(
        [
            torch.log1p(elements),
            double_bonds[..., None],
            (elements[..., _HYDROGEN] / carbon)[..., None],
            (elements[..., _NITROGEN] / carbon)[..., None],
            (elements[..., _OXYGEN] / carbon)[..., None],
            heteroatoms[..., None],
            (counts[..., NOMINAL_MASS] / NOMINAL_MASS_SCALE)[..., None],
        ],
        dim=-1,
    )


def formula_exact_mass(counts: np.ndarray, formula: str) -> float:
    """The monoisotopic mass of a formula, for the candidate formulas' mass windows (section 1.4) only: never an input
    of the network. `counts` gives the listed elements; the others are read from `formula`."""
    mass = sum(
        float(count) * _isotope_mass(symbol)
        for symbol, count in zip(ROUND_TRIP_ELEMENTS, counts[:OTHER_ATOMS], strict=True)
        if count
    )
    if counts[OTHER_ATOMS]:
        for match in _ATOM.finditer(_CHARGE.sub("", formula.strip())):
            symbol = match.group(1)
            if symbol not in _ELEMENT_COLUMN:
                mass += int(match.group(2) or 1) * _isotope_mass(symbol)
    return mass if math.isfinite(mass) else float("nan")


def candidate_formulas(masses: np.ndarray, ppm: float, count: int) -> np.ndarray:
    """Each formula's candidates (formulas by `count`): itself first, then the formulas within `ppm` of its mass, the
    nearest first; -1 past the last (section 1.4)."""
    order = np.argsort(masses, kind="stable")
    sorted_masses = masses[order]
    found = np.full((len(masses), count), -1, dtype=np.int64)
    low = np.searchsorted(sorted_masses, sorted_masses * (1 - ppm * 1e-6), side="left")
    high = np.searchsorted(sorted_masses, sorted_masses * (1 + ppm * 1e-6), side="right")
    for position, formula in enumerate(order):
        window = np.arange(low[position], high[position])
        window = window[window != position]
        nearest = window[np.argsort(np.abs(sorted_masses[window] - sorted_masses[position]), kind="stable")]
        chosen = order[nearest[: count - 1]]
        found[formula, 0] = formula
        found[formula, 1 : 1 + len(chosen)] = chosen
    return found


def shifted_formula(formula: str, atom_change: Mapping[str, int]) -> str | None:
    charge = _CHARGE.search(formula.strip())
    text = _CHARGE.sub("", formula.strip())
    atoms: dict[str, int] = {}
    position = 0
    for match in _ATOM.finditer(text):
        if match.start() != position:
            return None
        position = match.end()
        atoms[match.group(1)] = atoms.get(match.group(1), 0) + int(match.group(2) or 1)
    if not text or position != len(text):
        return None
    for symbol, count in atom_change.items():
        atoms[symbol] = atoms.get(symbol, 0) + count
    if any(count < 0 for count in atoms.values()):
        return None
    ordered = [symbol for symbol in ("C", "H") if symbol in atoms] + sorted(set(atoms) - {"C", "H"})
    body = "".join(f"{symbol}{atoms[symbol] if atoms[symbol] != 1 else ''}" for symbol in ordered if atoms[symbol])
    return body + (charge.group(0) if charge else "") if body else None
