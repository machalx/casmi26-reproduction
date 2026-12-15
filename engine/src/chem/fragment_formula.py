
import numpy as np
from pydantic import ConfigDict

from src.chem.adduct import ELECTRON
from src.chem.formula import CARBON, ELEMENT_MASSES, FORMULA_ELEMENTS, HYDROGEN, VALENCE_LESS_TWO
from src.common.datamodels import FrozenModel

# The table's largest part: more carbons or hydrogens than any test molecule has.
MAX_CARBONS = 120
MAX_HYDROGENS = 250
_OTHER_ELEMENTS = [index for index in range(len(FORMULA_ELEMENTS)) if index not in (CARBON, HYDROGEN)]


class PeakExplanations(FrozenModel):
    """For each peak, how many parts of the ion explain it: as an even-electron fragment that leaves a closed-shell
    molecule, and as a radical fragment that leaves a radical. Without R1 every part of the right mass is counted
    in `closed` and `radical` is all zero."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    closed: np.ndarray
    radical: np.ndarray


class NamedParts(FrozenModel):

    model_config = ConfigDict(arbitrary_types_allowed=True)

    named: np.ndarray
    fitting: np.ndarray
    parts: np.ndarray
    errors_ppm: np.ndarray
    twice_rings: np.ndarray
    radical: np.ndarray


class FragmentExplainer:
    """Counts the parts of an ion's formula that explain each of a spectrum's peaks, with or without R1."""

    def __init__(self, max_carbons: int = MAX_CARBONS, max_hydrogens: int = MAX_HYDROGENS):
        carbons, hydrogens = np.meshgrid(np.arange(max_carbons + 1), np.arange(max_hydrogens + 1), indexing="ij")
        masses = carbons.ravel() * ELEMENT_MASSES[CARBON] + hydrogens.ravel() * ELEMENT_MASSES[HYDROGEN]
        order = np.argsort(masses, kind="stable")
        self._masses = masses[order]
        self._carbons, self._hydrogens = carbons.ravel()[order], hydrogens.ravel()[order]
        self.max_carbons, self.max_hydrogens = max_carbons, max_hydrogens

    def explanations(
        self,
        ion: np.ndarray,
        charge: int,
        mzs: np.ndarray,
        tolerance_ppm: float,
        min_tolerance: float = 0.0,
        valid_parts_only: bool = True,
        loss_molecules: int | None = 1,
    ) -> PeakExplanations:
        """The parts of `ion` (a formula vector whose charge is `charge`, plus or minus one) that weigh each of
        `mzs`, within `tolerance_ppm` of the m/z or `min_tolerance` Da, whichever is larger. `valid_parts_only`
        applies R1 to the part, and to the loss as `loss_molecules` molecules (None: the loss is not checked). An
        ion with a negative count, or beyond the table, explains nothing."""
        mzs = np.asarray(mzs, dtype=np.float64)
        none = PeakExplanations(closed=np.zeros(len(mzs), dtype=np.int64), radical=np.zeros(len(mzs), dtype=np.int64))
        parts = self._fitting_parts(ion, charge, mzs, tolerance_ppm, min_tolerance)
        if parts is None:
            return none
        ion = np.asarray(ion, dtype=np.int64)
        peak, vectors = parts
        if not valid_parts_only:
            closed = np.bincount(peak, minlength=len(mzs))
            return PeakExplanations(closed=closed, radical=np.zeros(len(mzs), dtype=np.int64))
        closed_part, radical_part = _valid_parts(ion, vectors, loss_molecules)
        closed = np.bincount(peak[closed_part], minlength=len(mzs))
        radical = np.bincount(peak[radical_part], minlength=len(mzs))
        return PeakExplanations(closed=closed, radical=radical)

    def named_parts(
        self,
        ion: np.ndarray,
        charge: int,
        mzs: np.ndarray,
        tolerance_ppm: float,
        min_tolerance: float = 0.0,
        loss_molecules: int | None = 2,
    ) -> NamedParts:
        mzs = np.asarray(mzs, dtype=np.float64)
        count = len(mzs)
        names = NamedParts(
            named=np.zeros(count, dtype=bool),
            fitting=np.zeros(count, dtype=np.int64),
            parts=np.zeros((count, len(FORMULA_ELEMENTS)), dtype=np.int64),
            errors_ppm=np.zeros(count, dtype=np.float64),
            twice_rings=np.zeros(count, dtype=np.int64),
            radical=np.zeros(count, dtype=bool),
        )
        parts = self._fitting_parts(ion, charge, mzs, tolerance_ppm, min_tolerance)
        if parts is None:
            return names
        ion = np.asarray(ion, dtype=np.int64)
        peak, vectors = parts
        closed_part, radical_part = _valid_parts(ion, vectors, loss_molecules)
        valid = closed_part | radical_part
        errors = (vectors @ ELEMENT_MASSES - charge * ELECTRON - mzs[peak]) / mzs[peak] * 1e6
        # The order of preference: by peak, valid first, the smallest error, then the counts in order.
        order = np.lexsort((*vectors.T[::-1], np.abs(errors), ~valid, peak))
        first = order[np.r_[True, peak[order][1:] != peak[order][:-1]]]
        chosen_peaks = peak[first]
        names.named[chosen_peaks] = True
        names.fitting[:] = np.bincount(peak, minlength=count)
        names.parts[chosen_peaks] = vectors[first]
        names.errors_ppm[chosen_peaks] = errors[first]
        names.twice_rings[chosen_peaks] = 2 + vectors[first] @ VALENCE_LESS_TWO
        names.radical[chosen_peaks] = radical_part[first]
        return names

    def _fitting_parts(
        self, ion: np.ndarray, charge: int, mzs: np.ndarray, tolerance_ppm: float, min_tolerance: float
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Every part of `ion` that weighs a peak of `mzs`: the peak's place, and the part as a formula vector.
        None when there is none, or the ion has a negative count or is beyond the table."""
        ion = np.asarray(ion, dtype=np.int64)
        if len(mzs) == 0 or (ion < 0).any() or ion[CARBON] > self.max_carbons or ion[HYDROGEN] > self.max_hydrogens:
            return None
        # Every combination of the ion's atoms other than carbon and hydrogen, as formula vectors.
        present = [index for index in _OTHER_ELEMENTS if ion[index] > 0]
        grids = np.meshgrid(*[np.arange(ion[index] + 1) for index in present], indexing="ij")
        others = np.zeros((grids[0].size if grids else 1, len(FORMULA_ELEMENTS)), dtype=np.int64)
        for index, grid in zip(present, grids, strict=True):
            others[:, index] = grid.ravel()
        other_masses = others @ ELEMENT_MASSES
        # What the carbons and hydrogens of a part must weigh, for each combination (rows) and peak (columns).
        atom_masses = mzs + charge * ELECTRON
        tolerances = np.maximum(atom_masses * tolerance_ppm * 1e-6, min_tolerance)
        targets = atom_masses[None, :] - other_masses[:, None]
        lowest = np.searchsorted(self._masses, (targets - tolerances).ravel(), side="left")
        highest = np.searchsorted(self._masses, (targets + tolerances).ravel(), side="right")
        found = highest - lowest
        if not found.sum():
            return None
        # One row a part: its combination, its peak, and its place in the table of carbons and hydrogens.
        cells = np.repeat(np.arange(found.size), found)
        places = np.repeat(lowest, found) + (np.arange(found.sum()) - np.repeat(np.cumsum(found) - found, found))
        combination, peak = np.divmod(cells, len(mzs))
        carbons, hydrogens = self._carbons[places], self._hydrogens[places]
        fits = (carbons <= ion[CARBON]) & (hydrogens <= ion[HYDROGEN])
        fits &= (carbons + others[combination].sum(axis=1)) > 0
        if not fits.any():
            return None
        vectors = others[combination[fits]].copy()
        vectors[:, CARBON] = carbons[fits]
        vectors[:, HYDROGEN] = hydrogens[fits]
        return peak[fits], vectors


def _valid_parts(ion: np.ndarray, vectors: np.ndarray, loss_molecules: int | None) -> tuple[np.ndarray, np.ndarray]:
    """R1 on each part (a formula vector of `ion`): an even-electron part that leaves a closed-shell loss, and a
    radical part that leaves a radical, the loss up to `loss_molecules` molecules (None: not checked)."""
    twice_rings_of_part = 2 + vectors @ VALENCE_LESS_TWO
    twice_rings_of_ion = 2 + int(ion @ VALENCE_LESS_TWO)
    twice_rings_of_loss = twice_rings_of_ion - twice_rings_of_part + 2
    nothing_lost = (vectors == ion[None, :]).all(axis=1)
    even_part = (twice_rings_of_part % 2 == 1) & (twice_rings_of_part >= -1)
    radical_part = (twice_rings_of_part % 2 == 0) & (twice_rings_of_part >= 0)
    # k molecules lost together: twice their rings and double bonds at least -2(k - 1), one more for a radical.
    floor = -2 * (loss_molecules - 1) if loss_molecules is not None else -(10**9)
    closed_loss = nothing_lost | ((twice_rings_of_loss % 2 == 0) & (twice_rings_of_loss >= floor))
    radical_loss = ~nothing_lost & (twice_rings_of_loss % 2 == 1) & (twice_rings_of_loss >= floor + 1)
    return even_part & closed_loss, radical_part & radical_loss
