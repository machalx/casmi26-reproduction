
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from src.candidates.datamodels import Candidate, PairReading, ReferenceReadings, ReferenceTag
from src.candidates.spectral_library import SpectralLibrary
from src.common.datamodels import FrozenModel
from src.spectra.acquisition import InstrumentKind, instrument_kind
from src.spectra.datamodels import Spectrum
from src.spectra.fragment_peaks import FULL_WEIGHT_PEAKS, fragment_peak_count, peak_weights
from src.spectra.greedy_cosine import greedy_matches, peak_pairs
from src.spectra.same_measurement import MirrorCopyRule, mirror_copy

# A reference within this many eV of the query's energy is read as measured at it (both must state eV).
ENERGY_BAND_EV = 10.0
# A best match that rests on this many pairs of peaks or fewer is a thin one.
FEW_PAIRS = 3
# The references whose mean makes `top3_covered`, a query spectrum.
TOP_REFERENCES = 3
# The unit a collision energy is read in.
ELECTRONVOLT = "ev"


def collision_energy_ev(spectrum: Spectrum) -> float | None:
    """The mean of a spectrum's collision energies when its source states them in eV; None otherwise. Example:
    energies (10, 20, 40) in `eV` give 23.3; 35 in `NCE` gives None."""
    unit = (spectrum.acquisition.collision_energy_unit_text or "").strip().lower()
    energies = [
        value for value in spectrum.acquisition.collision_energies_ev if value is not None and np.isfinite(value)
    ]
    if unit != ELECTRONVOLT or not energies:
        return None
    return float(np.mean(energies))


class ReferenceTagger:

    def __init__(self):
        self._made: dict[tuple, ReferenceTag] = {}

    def tag(self, source: str, spectrum: Spectrum) -> ReferenceTag:
        kind = instrument_kind(spectrum.acquisition.instrument_text).value
        energy = collision_energy_ev(spectrum)
        key = (source, kind, energy)
        if key not in self._made:
            self._made[key] = ReferenceTag(source=source, instrument_kind=kind, collision_energy_ev=energy)
        return self._made[key]


def _entropy(shares: np.ndarray) -> float:
    shares = shares[shares > 0]
    return float(-(shares * np.log(shares)).sum()) if len(shares) else 0.0


def pair_reading(query: Spectrum, reference: Spectrum, tolerance: float) -> PairReading:
    """The pair reading of two preprocessed spectra (unit-norm intensities, m/z sorted): the greedy cosine's own
    pairing, so that `cosine` is `GreedyCosineSimilarity(tolerance).score(query, reference)` to the last digit, and
    what it rests on. The entropy similarity is read over the same pairs, each spectrum's squared intensities as its
    shares: 1 for a spectrum against itself, 0 for two without a pair."""
    empty = PairReading(
        query_id=query.spectrum_id,
        reference_id=reference.spectrum_id,
        cosine=0.0,
        matched=0,
        top_product=0.0,
        query_explained=0.0,
        reference_explained=0.0,
        entropy_similarity=0.0,
    )
    if len(query.mzs) == 0 or len(reference.mzs) == 0:
        return empty
    query_peaks, reference_peaks = peak_pairs(query.mzs, reference.mzs, tolerance)
    if len(query_peaks) == 0:
        return empty
    taken_query, taken_reference, products, cosine = greedy_matches(query, reference, query_peaks, reference_peaks)
    query_power, reference_power = query.intensities**2, reference.intensities**2
    if query_power.sum() <= 0 or reference_power.sum() <= 0:
        return empty.model_copy(update={"cosine": cosine, "matched": len(taken_query)})
    query_shares = query_power / query_power.sum()
    reference_shares = reference_power / reference_power.sum()
    query_unpaired = np.ones(len(query.mzs), dtype=bool)
    query_unpaired[taken_query] = False
    reference_unpaired = np.ones(len(reference.mzs), dtype=bool)
    reference_unpaired[taken_reference] = False
    merged = np.concatenate(
        [
            (query_shares[taken_query] + reference_shares[taken_reference]) / 2,
            query_shares[query_unpaired] / 2,
            reference_shares[reference_unpaired] / 2,
        ]
    )
    divergence = 2 * _entropy(merged) - _entropy(query_shares) - _entropy(reference_shares)
    return PairReading(
        query_id=query.spectrum_id,
        reference_id=reference.spectrum_id,
        cosine=cosine,
        matched=len(taken_query),
        top_product=float(products.max()),
        query_explained=float(query_shares[taken_query].sum()),
        reference_explained=float(reference_shares[taken_reference].sum()),
        entropy_similarity=float(1.0 - divergence / np.log(4.0)),
    )


class OwnReadings(FrozenModel):
    """A candidate's readings of its own references alone, before it is compared with the other candidates: what
    `ReferenceReadings` holds less the comparisons, with the ids and sources of the references it was compared
    with."""

    structure_key: str
    smiles: str
    mass_error_ppm: float
    queries: int
    covered: int
    library_score: float
    library_covered: float
    best: float
    worst: float
    top3_covered: float
    entropy: float
    matched: float
    query_explained: float
    few_pairs: bool
    min_matched: int | None = None
    max_matched: int | None = None
    all_few_pairs: bool | None = None
    reference_ids: tuple[str, ...]
    reference_sources: tuple[str, ...]
    library_energy: float | None
    lead_instrument: str


class ReferenceReader:

    def __init__(
        self,
        spectral_library: SpectralLibrary,
        tolerance: float,
        mirror_copy_rule: MirrorCopyRule | None = None,
        measured_references: Mapping[str, Spectrum] | None = None,
        *,
        peak_weight_readings: bool = False,
    ):
        self.spectral_library = spectral_library
        # The greedy cosine's tolerance, in Da: the library score's own.
        self.tolerance = tolerance
        self.mirror_copy_rule = mirror_copy_rule or MirrorCopyRule()
        self.measured_references = measured_references
        self.peak_weight_readings = bool(peak_weight_readings)

    def readings(self, spectra: Sequence[Spectrum], candidates: Sequence[Candidate]) -> list[ReferenceReadings]:
        """The readings of each of `candidates` with a reference of an adduct of `spectra` (the molecule's spectra
        as the library score compares them), in rank order; a candidate without one has none."""
        own = self.own_readings(spectra, candidates)
        return self.compared(own, self.copy_groups(own))

    def own_readings(self, spectra: Sequence[Spectrum], candidates: Sequence[Candidate]) -> list[OwnReadings]:
        """Each candidate's readings of its own references, for the candidates with a reference of an adduct of
        `spectra`, in the order given."""
        found = []
        for candidate in candidates:
            own = self._own(spectra, candidate)
            if own is not None:
                found.append(own)
        return found

    def copy_groups(self, own: Sequence[OwnReadings]) -> dict[str, str]:
        """Each reference of `own`, by id, with the id that stands for its group of mirror copies (the first id of
        the group by name); a reference without a copy stands for itself."""
        ids = sorted({reference_id for readings in own for reference_id in readings.reference_ids})
        parent = {reference_id: reference_id for reference_id in ids}
        if self.measured_references is None:
            return parent

        def root(reference_id: str) -> str:
            while parent[reference_id] != reference_id:
                parent[reference_id] = parent[parent[reference_id]]
                reference_id = parent[reference_id]
            return reference_id

        for first, second in self._mirror_pairs(ids):
            low, high = sorted((root(first), root(second)))
            parent[high] = low
        return {reference_id: root(reference_id) for reference_id in ids}

    def compared(self, own: Sequence[OwnReadings], copy_groups: Mapping[str, str]) -> list[ReferenceReadings]:
        if not own:
            return []
        ranked = sorted(
            own, key=lambda readings: (-readings.library_score, abs(readings.mass_error_ppm), readings.smiles)
        )
        scores = [readings.library_score for readings in ranked]
        covered_scores = [readings.library_covered for readings in ranked]
        groups_of = [
            {copy_groups.get(reference_id, reference_id) for reference_id in readings.reference_ids}
            for readings in ranked
        ]
        group_count = Counter(group for groups in groups_of for group in groups)
        first, second = scores[0], (scores[1] if len(scores) > 1 else 0.0)
        best_covered = max(covered_scores)
        runner_covered = sorted(covered_scores, reverse=True)[1] if len(covered_scores) > 1 else 0.0
        set_readings = {
            "set_best": first,
            "set_second": second,
            "set_best_covered": best_covered,
            "set_best_entropy": max(readings.entropy for readings in ranked),
            "referenced": len(ranked),
        }
        compared = []
        for rank, (readings, groups) in enumerate(zip(ranked, groups_of, strict=True), start=1):
            source_of_group = {}
            for reference_id, source in zip(readings.reference_ids, readings.reference_sources, strict=True):
                group = copy_groups.get(reference_id, reference_id)
                source_of_group[group] = min(source_of_group.get(group, source), source)
            best_other_covered = runner_covered if readings.library_covered >= best_covered else best_covered
            compared.append(
                ReferenceReadings(
                    structure_key=readings.structure_key,
                    queries=readings.queries,
                    covered=readings.covered,
                    library_score=readings.library_score,
                    library_covered=readings.library_covered,
                    coverage=readings.covered / readings.queries,
                    best=readings.best,
                    worst=readings.worst,
                    top3_covered=readings.top3_covered,
                    entropy=readings.entropy,
                    matched=readings.matched,
                    query_explained=readings.query_explained,
                    few_pairs=readings.few_pairs,
                    min_matched=readings.min_matched,
                    max_matched=readings.max_matched,
                    all_few_pairs=readings.all_few_pairs,
                    references=len(groups),
                    sources=len(set(source_of_group.values())),
                    library_energy=readings.library_energy,
                    energy_known=readings.library_energy is not None,
                    lead_instrument=readings.lead_instrument,
                    gap=readings.library_score - (second if rank == 1 else first),
                    library_covered_gap=readings.library_covered - best_other_covered,
                    leads=rank == 1,
                    rank=rank,
                    named_twice=any(group_count[group] > 1 for group in groups),
                    **set_readings,
                )
            )
        return compared

    def _own(self, spectra: Sequence[Spectrum], candidate: Candidate) -> OwnReadings | None:
        key = candidate.structure_key
        adducts = sorted({spectrum.adduct for spectrum in spectra})
        reference_ids, reference_sources = [], []
        for adduct in adducts:
            for reference, tag in zip(
                self.spectral_library.spectra(key, adduct), self.spectral_library.tags(key, adduct), strict=True
            ):
                reference_ids.append(reference.spectrum_id)
                reference_sources.append(tag.source if tag is not None else "")
        if not reference_ids:
            return None
        best_cosines, top3, best_pairs, lead_kinds, energy_cosines = [], [], [], [], []
        per_query = []
        all_counts: list[int] = []
        covered_counts: list[int] = []
        energy_counts: list[int] = []
        for spectrum in spectra:
            frag_count = fragment_peak_count(spectrum.precursor_mz, spectrum.mzs) if self.peak_weight_readings else 0
            all_counts.append(frag_count)
            references = self.spectral_library.spectra(key, spectrum.adduct)
            if not references:
                per_query.append(0.0)
                continue
            tags = self.spectral_library.tags(key, spectrum.adduct)
            pairs = [pair_reading(spectrum, reference, self.tolerance) for reference in references]
            cosines = np.array([pair.cosine for pair in pairs])
            best = int(np.argmax(cosines))
            per_query.append(float(cosines[best]))
            best_cosines.append(float(cosines[best]))
            covered_counts.append(frag_count)
            best_pairs.append(pairs[best])
            top3.append(float(np.sort(cosines)[::-1][:TOP_REFERENCES].mean()))
            lead_tag = tags[best]
            lead_kinds.append(lead_tag.instrument_kind if lead_tag is not None else InstrumentKind.UNKNOWN.value)
            query_energy = collision_energy_ev(spectrum)
            if query_energy is not None:
                near = [
                    pair.cosine
                    for pair, tag in zip(pairs, tags, strict=True)
                    if tag is not None
                    and tag.collision_energy_ev is not None
                    and abs(tag.collision_energy_ev - query_energy) <= ENERGY_BAND_EV
                ]
                if near:
                    energy_cosines.append(max(near))
                    energy_counts.append(frag_count)
        kind_counts = Counter(lead_kinds)
        most = max(kind_counts.values())
        covered = len(best_cosines)
        matched_counts = [pair.matched for pair in best_pairs]
        min_matched = min(matched_counts)
        max_matched = max(matched_counts)
        if self.peak_weight_readings:
            w_all = peak_weights(all_counts, FULL_WEIGHT_PEAKS)
            w_cov = peak_weights(covered_counts, FULL_WEIGHT_PEAKS)
            lib_score = float(w_all @ np.asarray(per_query, dtype=np.float64))
            lib_covered = float(w_cov @ np.asarray(best_cosines, dtype=np.float64))
            top3_cov = float(w_cov @ np.asarray(top3, dtype=np.float64))
            entropy_val = float(w_cov @ np.asarray([pair.entropy_similarity for pair in best_pairs], dtype=np.float64))
            matched_val = float(w_cov @ np.asarray(matched_counts, dtype=np.float64))
            explained_val = float(w_cov @ np.asarray([pair.query_explained for pair in best_pairs], dtype=np.float64))
            lib_energy = (
                float(peak_weights(energy_counts, FULL_WEIGHT_PEAKS) @ np.asarray(energy_cosines, dtype=np.float64))
                if energy_cosines
                else None
            )
        else:
            lib_score = float(np.mean(per_query))
            lib_covered = float(sum(best_cosines) / covered)
            top3_cov = float(np.mean(top3))
            entropy_val = float(np.mean([pair.entropy_similarity for pair in best_pairs]))
            matched_val = float(np.mean(matched_counts))
            explained_val = float(np.mean([pair.query_explained for pair in best_pairs]))
            lib_energy = float(np.mean(energy_cosines)) if energy_cosines else None
        return OwnReadings(
            structure_key=key,
            smiles=candidate.smiles,
            mass_error_ppm=candidate.mass_error_ppm,
            queries=len(spectra),
            covered=covered,
            # As `SpectralLibraryCandidateGenerator._score` computes it.
            library_score=lib_score,
            library_covered=lib_covered,
            best=max(best_cosines),
            worst=min(best_cosines),
            top3_covered=top3_cov,
            entropy=entropy_val,
            matched=matched_val,
            query_explained=explained_val,
            few_pairs=min_matched <= FEW_PAIRS,
            min_matched=min_matched,
            max_matched=max_matched,
            all_few_pairs=max_matched <= FEW_PAIRS,
            reference_ids=tuple(reference_ids),
            reference_sources=tuple(reference_sources),
            library_energy=lib_energy,
            lead_instrument=min(kind for kind, count in kind_counts.items() if count == most),
        )

    def _mirror_pairs(self, ids: Sequence[str]) -> list[tuple[str, str]]:
        """The pairs of `ids` whose measured spectra are mirror copies. Only pairs that share a peak within the
        rule's peak tolerance, each of a height within the rule's intensity tolerance of its base peak, are tested:
        a copy repeats its base peak at that height, so no other pair can be one."""
        measured = self.measured_references or {}
        rule = self.mirror_copy_rule
        tops = []
        for reference_id in ids:
            spectrum = measured.get(reference_id)
            if spectrum is None or len(spectrum.intensities) == 0:
                continue
            intensities = np.nan_to_num(np.asarray(spectrum.intensities, dtype=np.float64), nan=0.0)
            if intensities.max() <= 0:
                continue
            heights = intensities / intensities.max()
            for mz in np.asarray(spectrum.mzs, dtype=np.float64)[heights >= 1.0 - rule.intensity_tolerance]:
                tops.append((float(mz), reference_id))
        tops.sort()
        tested: set[tuple[str, str]] = set()
        pairs = []
        for position, (mz, first) in enumerate(tops):
            for other_mz, second in tops[position + 1 :]:
                if other_mz - mz > rule.peak_tolerance:
                    break
                pair = (min(first, second), max(first, second))
                if first == second or pair in tested:
                    continue
                tested.add(pair)
                if mirror_copy(measured[pair[0]], measured[pair[1]], rule):
                    pairs.append(pair)
        return pairs
