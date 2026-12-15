
from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise

import numpy as np

from src.candidates.base import BaseRankingStage
from src.candidates.datamodels import RankedList, StageContext
from src.candidates.ranking_shortlist import reordered_shortlist, shortlist_positions
from src.chem.connectivity_key import ConnectivityKeyer
from src.round_trip_encoder.peak_objective import FRAGMENT_BINS, PRECURSOR_GAP_DA
from src.round_trip_encoder.peak_reader import RoundTripPeakReader
from src.round_trip_encoder.sparse_peak_record import NATIVE_VALUES, sparse_spectrum_scores
from src.spectra.acquisition import InstrumentKind, instrument_kind
from src.spectra.datamodels import Spectrum

ENERGY_LIBRARY_STAGE = "energy-library-rerank"


def single_energy(spectrum: Spectrum) -> float | None:
    """A separate protonated timsTOF acquisition with a positive fragment that the peak channel can read."""
    acquisition = spectrum.acquisition
    if (
        spectrum.adduct != "[M+H]+"
        or instrument_kind(acquisition.instrument_text) != InstrumentKind.TIMSTOF
        or (acquisition.collision_energy_unit_text or "").strip().lower() != "ev"
        or len(acquisition.collision_energies_ev) != 1
        or not np.isfinite(spectrum.precursor_mz)
    ):
        return None
    mzs, heights = spectrum.mzs, spectrum.intensities
    supported = (mzs > 0) & (mzs < min(spectrum.precursor_mz - PRECURSOR_GAP_DA, FRAGMENT_BINS - 0.5))
    if not np.any(supported & np.isfinite(heights) & (heights > 0)):
        return None
    return acquisition.collision_energies_ev[0]


def queries_to_map(spectra: Sequence[Spectrum]) -> list[Spectrum]:
    """A measured 40 eV scan already supplies the target, so the parent order is kept for that query."""
    sources = []
    for spectrum in spectra:
        energy = single_energy(spectrum)
        if energy == 40:
            return []
        if energy == 20:
            sources.append(spectrum)
    return sources


class EnergyReferenceLibrary:
    """The run's permitted physical 40 eV references, grouped by the competition's tautomer-aware identity."""

    def __init__(self, keyer: ConnectivityKeyer):
        self.keyer = keyer
        self.spectra: dict[str, list[Spectrum]] = defaultdict(list)

    def add(self, smiles: str | None, source: str, spectrum: Spectrum) -> None:
        if (
            not isinstance(smiles, str)
            or source.strip().lower().startswith("predicted:")
            or single_energy(spectrum) != 40
        ):
            return
        key = self.keyer.key(smiles)
        if key is not None:
            self.spectra[key].append(spectrum)

    def __call__(self, key: str) -> Sequence[Spectrum]:
        return self.spectra.get(key, ())


def mapped_shortlist_order(
    reader: RoundTripPeakReader,
    queries: np.ndarray,
    precursor_mzs: np.ndarray,
    references: np.ndarray,
    reference_counts: Sequence[int],
) -> list[int]:
    """Rank the referenced candidates in parent order. Both scores use each query's best direct reference.

    Only identities whose rank differs between the direct and mapped scores can exchange their parent slots.
    Stable sorting preserves the parent tie order. Multiple 20 eV acquisitions contribute equally.
    """
    boundaries = np.cumsum([0, *reference_counts])
    if len(queries) == 0 or np.any(np.diff(boundaries) <= 0) or boundaries[-1] != len(references):
        raise ValueError("Expected at least one query and contiguous nonempty reference groups")
    n = len(reference_counts)
    order = list(range(n))
    if n < 2:
        return order
    mapped_roots = np.sqrt(reader.decode(queries, precursor_mzs, "20-40")["predicted_intensity"])
    direct_total, mapped_total = np.zeros(n), np.zeros(n)
    for query, roots in zip(queries, mapped_roots, strict=True):
        native = references[:, :NATIVE_VALUES] @ query[:NATIVE_VALUES]
        direct = sparse_spectrum_scores(query, references, native_scores=native)
        mapped = sparse_spectrum_scores(query, references, native_scores=native, query_root_intensities=roots)
        # Freeze the acquisition selected by the direct score, including its native similarity.
        best = [a + np.argmax(direct[a:b]) for a, b in pairwise(boundaries)]
        direct_total += direct[best]
        mapped_total += mapped[best]
    direct_order = np.argsort(-direct_total, kind="stable")
    mapped_order = np.argsort(-mapped_total, kind="stable")
    moved = mapped_order[mapped_order != direct_order].tolist()
    for slot, candidate in zip(sorted(moved), moved, strict=True):
        order[slot] = candidate
    return order


class EnergyLibraryRerankStage(BaseRankingStage):
    def __init__(self, keyer: ConnectivityKeyer, reader: RoundTripPeakReader):
        super().__init__(ENERGY_LIBRARY_STAGE)
        if not reader.sparse_peaks or reader.parent != "rte-1b-all":
            raise ValueError("The energy library reranker requires the held rte-1b-all sparse64 channel")
        reader.decoder("20-40")
        self.keyer = keyer
        self.reader = reader

    def _staged(self, ranking: RankedList, context: StageContext) -> RankedList:
        queries = queries_to_map(context.evidence.measured_spectra)
        if not queries:
            return ranking
        if context.energy_references is None:
            raise ValueError("The energy library reranker requires this split's measured reference library")
        self.counts["queries with 20 eV and no 40 eV"] += 1
        positions = shortlist_positions(ranking, context, self.keyer)
        slots, counts, references = [], [], []
        for slot, key in enumerate(positions):
            rows = context.energy_references(key)
            if rows:
                slots.append(slot)
                counts.append(len(rows))
                references.extend(rows)
        if len(slots) < 2:
            return ranking
        self.counts["queries with two referenced candidates"] += 1
        order = mapped_shortlist_order(
            self.reader,
            self.reader.embed(queries),
            np.array([s.precursor_mz for s in queries], dtype=np.float32),
            self.reader.embed(references),
            counts,
        )
        parent_order = list(range(len(positions)))
        for slot, source in zip(slots, order, strict=True):
            parent_order[slot] = slots[source]
        return reordered_shortlist(ranking, list(positions.values()), parent_order)
