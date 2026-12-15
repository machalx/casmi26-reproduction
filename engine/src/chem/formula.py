
import re
from collections import defaultdict
from collections.abc import Mapping
from functools import lru_cache

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src.chem.adduct import ELECTRON
from src.chem.datamodels import FormulaEnumerationConfig, FormulaRule

FORMULA_ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Na", "K")
CARBON, HYDROGEN = FORMULA_ELEMENTS.index("C"), FORMULA_ELEMENTS.index("H")
ELEMENT_MASSES = np.array([Chem.GetPeriodicTable().GetMostCommonIsotopeMass(symbol) for symbol in FORMULA_ELEMENTS])
# What each atom adds to twice the rings and double bonds: its valence less two.
VALENCE_LESS_TWO = np.array([2, -1, 1, 0, 1, 0, -1, -1, -1, -1, -1, -1])
# The nominal masses: the parity of their sum is what the nitrogen rule reads.
NOMINAL_MASSES = np.array([12, 1, 14, 16, 31, 32, 19, 35, 79, 127, 23, 39])
NITROGEN = FORMULA_ELEMENTS.index("N")


def formula_vector(counts: Mapping[str, int]) -> np.ndarray:
    """The counts `{"C": 15, "H": 10, "O": 7}` as a formula vector. Raises ValueError for an element outside
    `FORMULA_ELEMENTS`."""
    vector = np.zeros(len(FORMULA_ELEMENTS), dtype=np.int64)
    for symbol, count in counts.items():
        if symbol not in FORMULA_ELEMENTS:
            raise ValueError(f"{symbol} is not an element of a formula vector: {FORMULA_ELEMENTS}")
        vector[FORMULA_ELEMENTS.index(symbol)] += count
    return vector


def formula_counts(vector: np.ndarray) -> dict[str, int]:
    """The formula vector's atoms by element, none with no atom: `{"C": 15, "H": 10, "O": 7}`."""
    return {symbol: int(count) for symbol, count in zip(FORMULA_ELEMENTS, vector, strict=True) if count}


def formula_text(vector: np.ndarray) -> str:
    """The formula in Hill's order (carbon, hydrogen, then the rest alphabetically): `C15H10O7`."""
    counts = formula_counts(vector)
    first = [symbol for symbol in ("C", "H") if symbol in counts] if "C" in counts else []
    order = first + sorted(symbol for symbol in counts if symbol not in first)
    return "".join(f"{symbol}{counts[symbol] if counts[symbol] != 1 else ''}" for symbol in order)


# The heteroatoms whose counts make a formula's pattern (`heteroatom_pattern`): all the formula's atoms but carbon,
# hydrogen and oxygen.
PATTERN_ELEMENTS = ("N", "P", "S", "F", "Cl", "Br", "I")
_PATTERN_COLUMNS = [FORMULA_ELEMENTS.index(symbol) for symbol in PATTERN_ELEMENTS]
# A SMILES atom: a bracket atom (an isotope, then its element), a two-letter halogen, or one of the organic subset.
_SMILES_ATOM = re.compile(r"\[\d*([A-Z][a-z]?|[a-z]{1,2})|(Br|Cl|[BCNOPSFI]|[bcnops])")
_NEUTRAL_ELEMENTS = {"C", "H", "O", *PATTERN_ELEMENTS}


def heteroatom_pattern(vector: np.ndarray) -> tuple[int, ...]:
    """The formula's counts of `PATTERN_ELEMENTS`: C8H18N2O4S3 is (2, 0, 3, 0, 0, 0, 0)."""
    return tuple(int(count) for count in np.asarray(vector)[_PATTERN_COLUMNS])


def smiles_heteroatom_pattern(smiles: str) -> tuple[int, ...] | None:
    """The heteroatom pattern of a structure, read from its SMILES' atoms without RDKit (a million structures in
    seconds); None when it has an element outside C, H, O and `PATTERN_ELEMENTS`. `Clc1ccc(Br)cc1N`: one N, one Cl,
    one Br."""
    counts = dict.fromkeys(PATTERN_ELEMENTS, 0)
    for bracketed, plain in _SMILES_ATOM.findall(smiles):
        symbol = (bracketed or plain).capitalize()
        if symbol not in _NEUTRAL_ELEMENTS:
            return None
        if symbol in counts:
            counts[symbol] += 1
    return tuple(counts.values())


def formula_masses(vectors: np.ndarray, charge: int = 0) -> np.ndarray:
    """The exact mass of each formula (one a row), with `charge` electrons taken off: an ion's m/z for a charge of
    one. C15H11O7 with a charge of +1 (protonated quercetin): 303.0499."""
    return np.asarray(vectors) @ ELEMENT_MASSES - charge * ELECTRON


def twice_rings_plus_double_bonds(vectors: np.ndarray) -> np.ndarray:
    """Twice the rings and double bonds of each formula (one a row). C15H10O7: 22; protonated, C15H11O7: 21."""
    return 2 + np.asarray(vectors) @ VALENCE_LESS_TWO


def formula_rule_breaks(vectors: np.ndarray, rule: FormulaRule) -> np.ndarray:
    """Which formulas (one a row, neutral) break `rule`."""
    if rule == FormulaRule.WHOLE_RINGS:
        return twice_rings_plus_double_bonds(vectors) % 2 != 0
    if rule == FormulaRule.NO_NEGATIVE_RINGS:
        return twice_rings_plus_double_bonds(vectors) < 0
    nominal_mass_odd = (np.asarray(vectors) @ NOMINAL_MASSES) % 2 == 1
    return nominal_mass_odd != (np.asarray(vectors)[..., NITROGEN] % 2 == 1)


class FormulaEnumerator:

    def __init__(self, config: FormulaEnumerationConfig):
        unknown = set(config.limits) - set(FORMULA_ELEMENTS) | ({"C", "H"} & set(config.limits))
        if unknown:
            raise ValueError(f"no limit can be set for {sorted(unknown)}: carbon and hydrogen follow from the mass")
        self.config = config
        others = [symbol for symbol in FORMULA_ELEMENTS if config.limits.get(symbol, 0) > 0]

        # fluorine up to 9) there are about four million combinations.
        combinations = np.zeros((1, len(FORMULA_ELEMENTS)), dtype=np.int16)
        for symbol in others:
            counts = np.arange(config.limits[symbol] + 1, dtype=np.int16)
            combinations = np.repeat(combinations, len(counts), axis=0)
            combinations[:, FORMULA_ELEMENTS.index(symbol)] = np.tile(counts, len(combinations) // len(counts))
        # Sorted by mass, so a mass needs only the combinations lighter than itself.
        masses = formula_masses(combinations)
        order = np.argsort(masses, kind="stable")
        self._combinations, self._combination_masses = combinations[order], masses[order]
        # With the rule "no rings below zero" a formula has at most 2 + 2C + N + P hydrogens, so for each number of
        # carbons only the combinations in a band of masses can fit: the band is read by a search, not a scan. The
        # formulas are the same either way.
        positive_valence = VALENCE_LESS_TWO[[FORMULA_ELEMENTS.index(symbol) for symbol in others]].clip(min=0)
        self._extra_hydrogens = (
            2 + int(positive_valence @ np.array([config.limits[symbol] for symbol in others]))
            if FormulaRule.NO_NEGATIVE_RINGS in config.rules
            else None
        )

    def formulas(self, neutral_mass: float) -> np.ndarray:
        """The formulas (one a row) within the window of `neutral_mass`, the nearest in mass first; within the wider
        window when the first holds none."""
        found = self.formulas_within(neutral_mass, self.config.tolerance_ppm)
        if len(found):
            return found
        return self.formulas_within(neutral_mass, self.config.widened_tolerance_ppm)

    def formulas_within(self, neutral_mass: float, tolerance_ppm: float) -> np.ndarray:
        """The formulas within `tolerance_ppm` of `neutral_mass` that keep the configured rules, the nearest first."""
        tolerance = neutral_mass * tolerance_ppm * 1e-6
        found: list[np.ndarray] = []
        hydrogen_mass = ELEMENT_MASSES[HYDROGEN]
        for carbons in range(self.config.min_carbons, int((neutral_mass + tolerance) // ELEMENT_MASSES[CARBON]) + 1):
            left = neutral_mass - carbons * ELEMENT_MASSES[CARBON]
            heavy = int(np.searchsorted(self._combination_masses, left + tolerance, side="right"))
            light = (
                0
                if self._extra_hydrogens is None
                else int(
                    np.searchsorted(
                        self._combination_masses,
                        left - tolerance - (2 * carbons + self._extra_hydrogens + 1) * hydrogen_mass,
                        side="left",
                    )
                )
            )
            if heavy <= light:
                continue
            rest = left - self._combination_masses[light:heavy]
            hydrogens = np.rint(rest / hydrogen_mass)
            fits = (hydrogens >= 0) & (np.abs(rest - hydrogens * hydrogen_mass) <= tolerance)
            if not fits.any():
                continue
            formulas = self._combinations[light:heavy][fits].astype(np.int64)
            formulas[:, CARBON] = carbons
            formulas[:, HYDROGEN] = hydrogens[fits].astype(np.int64)
            found.append(formulas)
        if not found:
            return np.zeros((0, len(FORMULA_ELEMENTS)), dtype=np.int64)
        formulas = np.concatenate(found)
        for rule in self.config.rules:
            formulas = formulas[~formula_rule_breaks(formulas, rule)]
        errors = np.abs(formula_masses(formulas) - neutral_mass)
        # The nearest first; a tie goes to the formula's text, so the order is deterministic.
        order = sorted(range(len(formulas)), key=lambda row: (errors[row], formula_text(formulas[row])))
        return formulas[order]


def smiles_formula_vector(smiles: str) -> np.ndarray | None:
    """The formula vector of the structure `smiles` (its atoms and hydrogens, the charge left aside); None when RDKit
    can't read it or it has an element outside `FORMULA_ELEMENTS`.

    Example: quercetin gives `[15, 10, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0]`."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    vector = np.zeros(len(FORMULA_ELEMENTS), dtype=np.int64)
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in FORMULA_ELEMENTS:
            return None
        vector[FORMULA_ELEMENTS.index(symbol)] += 1
        vector[HYDROGEN] += atom.GetTotalNumHs()
    return vector


def smiles_formula(smiles: str) -> str | None:
    """The molecular formula of `smiles` in Hill order, RDKit's; None when RDKit can't read it.

    Example: isoquercitrin gives `C21H20O12`, as do spiraeoside and myricitrin."""
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(molecule) if molecule is not None else None


_slot_formula = lru_cache(maxsize=60000)(smiles_formula)


def formula_slots(smiles):
    """Positions of two or more readable candidates sharing a Hill formula in the original ranked list."""
    slots = defaultdict(list)
    for i, smi in enumerate(smiles):
        formula = _slot_formula(smi)
        if formula:
            slots[formula].append(i)
    return [np.array(idx) for idx in slots.values() if len(idx) > 1]
