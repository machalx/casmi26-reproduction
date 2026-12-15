"""An adduct as public libraries write it, read into the name of one of the test's ten adducts."""

import re
from collections import Counter

from src.chem.adduct import TEST_ADDUCTS

# Group names libraries write, as the atoms they stand for.
GROUPS = {
    "FA": {"C": 1, "H": 2, "O": 2},
    "HCOOH": {"C": 1, "H": 2, "O": 2},
    "HCOO": {"C": 1, "H": 1, "O": 2},
    "ACN": {"C": 2, "H": 3, "N": 1},
    "AC": {"C": 2, "H": 4, "O": 2},
    "HAC": {"C": 2, "H": 4, "O": 2},
    "TFA": {"C": 2, "H": 1, "F": 3, "O": 2},
}
_TERM = re.compile(r"([+-])(\d*)([A-Za-z0-9]+)")
_ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")
_NOTATION = re.compile(r"^\[?(\d*)M((?:[+-]\d*[A-Za-z0-9]+)*)\]?(\d*)([+-]?)$")


def _atoms(term: str) -> Counter | None:
    """The atoms of one term: a group name (`FA`) or a formula (`H2O`, `CH2O2`). None when it is neither."""
    if term.upper() in GROUPS:
        return Counter(GROUPS[term.upper()])
    if not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", term):
        return None
    atoms: Counter = Counter()
    for element, count in _ELEMENT.findall(term):
        atoms[element] += int(count) if count else 1
    return atoms


def _signature(atom_change: dict[str, int], charge: int, molecule_count: int) -> tuple:
    return tuple(sorted((element, count) for element, count in atom_change.items() if count)), charge, molecule_count


_TEST_SIGNATURES = {
    _signature(adduct.atom_change, adduct.charge, adduct.molecule_count): name for name, adduct in TEST_ADDUCTS.items()
}


def canonical_adduct(raw: str | None, ion_mode: str | None = None) -> str | None:
    """The test adduct `raw` names, or None when it names another ion or can't be read. `ion_mode` ("positive",
    "negative", or a library's spelling such as "ESI Positive") gives a charge of one when `raw` writes none.

    Examples: "[M+H-H2O]+" is "[M-H2O+H]+"; "M+H" in positive mode is "[M+H]+"; "[M]+" and "[2M+Na]+" are None.
    """
    if not raw:
        return None
    text = raw.strip().replace(" ", "").replace("*", "")
    if text in TEST_ADDUCTS:
        return text
    match = _NOTATION.match(text)
    if match is None:
        return None
    molecules, terms, charge_count, sign = match.groups()
    if not sign:
        mode = (ion_mode or "").casefold()
        sign = "+" if "pos" in mode else "-" if "neg" in mode else ""
        if not sign:
            return None
    charge = (int(charge_count) if charge_count else 1) * (1 if sign == "+" else -1)
    change: Counter = Counter()
    for direction, count, term in _TERM.findall(terms):
        atoms = _atoms(term)
        if atoms is None:
            return None
        factor = (int(count) if count else 1) * (1 if direction == "+" else -1)
        for element, number in atoms.items():
            change[element] += factor * number
    return _TEST_SIGNATURES.get(_signature(dict(change), charge, int(molecules) if molecules else 1))
