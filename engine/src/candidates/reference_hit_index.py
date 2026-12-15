
from collections.abc import Sequence

import numpy as np

from src.candidates.datamodels import ReferenceHit, ReferenceName, ReferenceRows
from src.spectra.datamodels import Spectrum
from src.spectra.greedy_cosine import greedy_matches, peak_pairs
from src.spectra.peak_cleaning import PeakCleaner
from src.spectra.preprocessing import SpectrumPreprocessor


def scans_of(rows: ReferenceRows) -> np.ndarray:
    """Each row's scan, a number from 0: two rows are one scan when their precursors and their peak lists are equal.

    The peak lists are told apart by their length and three sums over them (the m/z values, the intensities, their
    products), computed the same way for every row: equal lists give equal sums to the last bit, and two measured
    spectra of one precursor do not share all four numbers.

    Example: three rows, the first and the third with the same precursor and peaks: scans [0, 1, 0]."""
    if not len(rows):
        return np.zeros(0, dtype=np.int64)
    starts = rows.peak_offsets[:-1]
    counts = np.diff(rows.peak_offsets)
    if (counts <= 0).any():
        raise ValueError("a reference row without a peak: the builder drops such a spectrum")
    summaries = np.column_stack(
        [
            rows.precursor_mzs,
            counts,
            np.add.reduceat(rows.mzs, starts),
            np.add.reduceat(rows.intensities, starts),
            np.add.reduceat(rows.mzs * rows.intensities, starts),
        ]
    )
    _, first_rows, scans = np.unique(summaries, axis=0, return_index=True, return_inverse=True)
    # Numbered by each scan's first row, so that the numbers do not depend on how the sums sort.
    by_first_row = np.argsort(np.argsort(first_rows, kind="stable"), kind="stable")
    return by_first_row[scans.reshape(-1)].astype(np.int64)


class ReferenceHitIndex:
    """The scans of `rows` by adduct and precursor, each with the names its rows give it.

    `spectrum_preprocessor` and `peak_cleaner` are the profile's, so a scan is compared as a candidate's own reference
    is (`SpectralLibraryCandidateGenerator`); `cosine_tolerance` is the greedy cosine's, in Da. A scan is preprocessed
    the first time a spectrum's window reads it, and kept."""

    def __init__(
        self,
        rows: ReferenceRows,
        spectrum_preprocessor: SpectrumPreprocessor,
        peak_cleaner: PeakCleaner | None = None,
        cosine_tolerance: float = 0.01,
    ):
        self.rows = rows
        self.spectrum_preprocessor = spectrum_preprocessor
        self.peak_cleaner = peak_cleaner
        self.cosine_tolerance = cosine_tolerance
        self.scans = scans_of(rows)
        # For each adduct: its (scan, adduct) groups in the order of their precursors, each group's rows, and the
        # precursors themselves.
        self._groups: dict[str, tuple[np.ndarray, list[np.ndarray]]] = {}
        for adduct in sorted(set(rows.adducts.tolist())):
            positions = np.flatnonzero(rows.adducts == adduct)
            order = positions[np.argsort(self.scans[positions], kind="stable")]
            boundaries = np.flatnonzero(np.diff(self.scans[order])) + 1
            groups = np.split(order, boundaries)
            precursors = np.array([rows.precursor_mzs[group[0]] for group in groups])
            by_precursor = np.argsort(precursors, kind="stable")
            self._groups[str(adduct)] = (precursors[by_precursor], [groups[position] for position in by_precursor])
        self._references: dict[int, Spectrum] = {}
        # The rows in the order of their structures' exact masses, made when `names_near` first asks.
        self._by_mass: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def scan_count(self) -> int:
        """How many scans the index holds, whatever their adducts."""
        return int(self.scans.max()) + 1 if len(self.scans) else 0

    def holds_adduct(self, adduct: str) -> bool:
        """Whether the index holds a scan of `adduct`: the synthesis library has no negative spectrum."""
        return adduct in self._groups

    def names_near(self, exact_mass: float, tolerance_ppm: float) -> list[ReferenceName]:
        """The index's structures whose exact mass is within `tolerance_ppm` of `exact_mass`, one a structure key: how
        a count finds whether the index names a structure at all (key the few it gives, not the whole index)."""
        if self._by_mass is None:
            order = np.argsort(self.rows.exact_masses, kind="stable")
            self._by_mass = (self.rows.exact_masses[order], order)
        masses, order = self._by_mass
        margin = exact_mass * tolerance_ppm * 1e-6
        first, last = np.searchsorted(masses, [exact_mass - margin, exact_mass + margin])
        found: dict[str, ReferenceName] = {}
        for name in self._names(order[first:last]):
            found.setdefault(name.structure_key, name)
        return list(found.values())

    def names_by_group(self) -> list[int]:
        """How many rows each (scan, adduct) group holds: the names a hit of it can list, before they are keyed."""
        return [len(group) for _, groups in self._groups.values() for group in groups]

    def hits(
        self,
        spectrum: Spectrum,
        precursor_tolerance_ppm: float,
        precursor_tolerance_da: float,
        matched_peaks: int,
    ) -> list[ReferenceHit]:
        """The scans of `spectrum`'s adduct whose precursor is within `precursor_tolerance_ppm` plus
        `precursor_tolerance_da` of its own and that share at least `matched_peaks` pairs of peaks with it, each with
        its greedy cosine and its names. `spectrum` comes from the profile's preprocessor, as a molecule's evidence
        holds it; the comparison's cleaning is applied here, to it and to the scans alike."""
        held = self._groups.get(spectrum.adduct)
        if held is None:
            return []
        precursors, groups = held
        window = spectrum.precursor_mz * precursor_tolerance_ppm * 1e-6 + precursor_tolerance_da
        first = int(np.searchsorted(precursors, spectrum.precursor_mz - window, side="left"))
        last = int(np.searchsorted(precursors, spectrum.precursor_mz + window, side="right"))
        if first == last:
            return []
        query = spectrum if self.peak_cleaner is None else self.peak_cleaner.clean(spectrum)
        if len(query.mzs) < matched_peaks:
            return []
        found = []
        for group in groups[first:last]:
            reference = self._reference(int(group[0]), spectrum.adduct)
            if len(reference.mzs) < matched_peaks:
                continue
            query_peaks, reference_peaks = peak_pairs(query.mzs, reference.mzs, self.cosine_tolerance)
            if len(query_peaks) < matched_peaks:
                continue
            taken, _, _, score = greedy_matches(query, reference, query_peaks, reference_peaks)
            if len(taken) < matched_peaks:
                continue
            found.append(ReferenceHit(score=score, matched_peaks=len(taken), names=self._names(group)))
        return found

    def _reference(self, row: int, adduct: str) -> Spectrum:
        """The scan of `row` as it is compared: preprocessed, then cleaned. Kept by its row: a scan's rows of one
        adduct share their first row."""
        if row not in self._references:
            rows = self.rows
            start, stop = int(rows.peak_offsets[row]), int(rows.peak_offsets[row + 1])
            reference = self.spectrum_preprocessor.preprocess(
                Spectrum(
                    spectrum_id=f"reference row {row}",
                    adduct=adduct,
                    precursor_mz=float(rows.precursor_mzs[row]),
                    mzs=rows.mzs[start:stop],
                    intensities=rows.intensities[start:stop],
                )
            )
            self._references[row] = reference if self.peak_cleaner is None else self.peak_cleaner.clean(reference)
        return self._references[row]

    def _names(self, group: Sequence[int]) -> tuple[ReferenceName, ...]:
        rows = self.rows
        return tuple(
            ReferenceName(
                structure_key=str(rows.structure_keys[row]),
                smiles=str(rows.smiles[row]),
                exact_mass=float(rows.exact_masses[row]),
            )
            for row in group
        )
