
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

import numpy as np

from src.candidates.analog_max_evidence import AnalogMaxEvidence, MoleculeAnalogs
from src.candidates.base import BaseCandidateGenerator
from src.candidates.datamodels import AnalogEvidenceForm, AnalogGeneratorConfig, Candidate, MassEvidence
from src.candidates.mass_match import mass_matched_positions
from src.candidates.structure_index import StructureIndex
from src.chem.fingerprint import StructureFingerprinter
from src.spectra.base import BaseSpectrumIndex
from src.spectra.datamodels import Spectrum, SpectrumHits
from src.spectra.rescored_spectrum_index import RescoredSpectrumIndex


class _QueryAnalogs(NamedTuple):
    molecule_id: str
    by_spectrum: list[list[tuple[str, float]]]
    pooled: MoleculeAnalogs | None = None


class PredictedAnalogIndex:
    """A separately searched simulation library, with structure identities in its own row space."""

    def __init__(self, index: BaseSpectrumIndex, keys: np.ndarray, smiles: np.ndarray, discount: float):
        if len(keys) != len(smiles) or not 0 < discount < 1:
            raise ValueError("Predicted analogs need aligned structure rows and a discount between zero and one")
        self.index = index
        self.keys = keys
        self.smiles = smiles
        self.discount = discount

    def matches(self, spectrum: Spectrum, count: int) -> Iterator[tuple[str, str, float]]:
        hits = self.index.search(spectrum, count)
        for row, similarity in zip(hits.rows, hits.similarities, strict=True):
            yield self.keys[row], self.smiles[row], self.discount * float(similarity)


class AnalogCandidateGenerator(BaseCandidateGenerator):
    """Proposes database structures that match the molecule's mass, the one most like the analogs first."""

    def __init__(
        self,
        spectrum_indexes: Sequence[BaseSpectrumIndex],
        structure_index: StructureIndex,
        structure_fingerprinter: StructureFingerprinter,
        library_structure_keys: np.ndarray,
        library_smiles: Mapping[str, str],
        config: AnalogGeneratorConfig,
        predicted_analogs: PredictedAnalogIndex | None = None,
        max_evidence: AnalogMaxEvidence | None = None,
    ):
        if len(spectrum_indexes) != len(config.index_weights):
            raise ValueError(
                f"{len(spectrum_indexes)} spectrum indexes need as many weights, not {len(config.index_weights)}"
            )
        self.spectrum_indexes = spectrum_indexes
        self.structure_index = structure_index
        self.structure_fingerprinter = structure_fingerprinter
        # The structure key of each library spectrum, by file position, and each library structure's SMILES.
        self.library_structure_keys = library_structure_keys
        self.library_smiles = library_smiles
        self.config = config
        self.predicted_analogs = predicted_analogs
        self.max_evidence = max_evidence
        self._shared_hit_depth = 0
        if max_evidence is not None:
            if (
                len(spectrum_indexes) != 1
                or not isinstance(spectrum_indexes[0], RescoredSpectrumIndex)
                or max_evidence.spectrum_index is not spectrum_indexes[0]
            ):
                raise ValueError("analog_max needs one shared modified-cosine rescored binned index")
            self._shared_hit_depth = max_evidence.config.shared_hit_depth(spectrum_indexes[0].config, config.hits)
        self._analogs_of: _QueryAnalogs | None = None

    def generate(self, evidence: MassEvidence, *, mass_readings: MassEvidence | None = None) -> list[Candidate]:
        matched = mass_matched_positions(
            self.structure_index,
            mass_readings or evidence,
            self.config.search_tolerance_ppm,
            self.config.mass_tolerance_ppm,
        )
        if not matched:
            return []
        candidate_smiles = [self.structure_index.smiles[position] for position, _ in matched]
        scores = self.evidence_for(evidence, candidate_smiles)
        pool = [
            Candidate(
                structure_key=self.structure_index.keys[position],
                smiles=smiles,
                score=float(score),
                mass_error_ppm=mass_error,
            )
            for (position, mass_error), smiles, score in zip(matched, candidate_smiles, scores, strict=True)
        ]
        pool.sort(key=lambda candidate: (-candidate.score, abs(candidate.mass_error_ppm), candidate.smiles))
        return pool

    def evidence_for(self, evidence: MassEvidence, candidate_smiles: list[str]) -> np.ndarray:
        """The analog evidence of each of `candidate_smiles` for the molecule of `evidence`: the mean over its spectra."""
        if not evidence.spectra or not candidate_smiles:
            return np.zeros(len(candidate_smiles))
        return self.evidence_from(self._query_analogs(evidence).by_spectrum, candidate_smiles)

    def max_columns(self, evidence: MassEvidence, candidate_smiles: Sequence[str]) -> dict[str, np.ndarray] | None:
        """The max-form columns from the same measured hits as the per-spectrum evidence."""
        if self.max_evidence is None or not evidence.spectra or not candidate_smiles:
            return None
        pooled = self._query_analogs(evidence).pooled
        return self.max_evidence.columns(pooled, candidate_smiles) if pooled is not None else None

    def pooled_analogs(self, evidence: MassEvidence) -> MoleculeAnalogs:
        """Non-NP-usable pooled molecule analogs cached from the same search as `evidence_for` (zero extra searches).

        Returns `q.pooled` when `max_evidence` is attached (full 100 analogs + `own_mass` isomers); otherwise pools
        `q.by_spectrum` by each analog SMILES's best spectral similarity across spectra.
        """
        if not evidence.spectra:
            return MoleculeAnalogs()
        query = self._query_analogs(evidence)
        if query.pooled is not None:
            return query.pooled
        best: dict[str, float] = {}
        for analogs in query.by_spectrum:
            for smiles, similarity in analogs:
                sim = float(similarity)
                if smiles not in best or sim > best[smiles]:
                    best[smiles] = sim
        ordered = tuple(sorted(best.items(), key=lambda item: -item[1]))
        return MoleculeAnalogs(every=ordered)

    def _query_analogs(self, evidence: MassEvidence) -> _QueryAnalogs:
        if self._analogs_of is None or self._analogs_of.molecule_id != evidence.molecule_id:
            self._analogs_of = self._read_analogs(evidence)
        return self._analogs_of

    def _read_analogs(self, evidence: MassEvidence) -> _QueryAnalogs:
        if self.max_evidence is None:
            return _QueryAnalogs(evidence.molecule_id, [self.analogs(spectrum) for spectrum in evidence.spectra])
        index = self.max_evidence.spectrum_index
        hits = [index.search(spectrum, self._shared_hit_depth) for spectrum in evidence.spectra]
        by_spectrum = [
            self._analogs_from_hits(spectrum, (_first_hits(matches, self.config.hits),))
            for spectrum, matches in zip(evidence.spectra, hits, strict=True)
        ]
        neutral_mass = evidence.neutral_mass if evidence.neutral_masses else None
        pooled = self.max_evidence.analogs_from_hits(
            (_first_hits(matches, self.max_evidence.config.hits) for matches in hits), neutral_mass
        )
        return _QueryAnalogs(evidence.molecule_id, by_spectrum, pooled)

    def evidence_from(
        self, analogs_by_spectrum: list[list[tuple[str, float]]], candidate_smiles: list[str]
    ) -> np.ndarray:
        """The analog evidence of each of `candidate_smiles` from each of a molecule's spectra's analogs (`analogs`),
        the mean over the spectra; zeros without a spectrum or a candidate."""
        if not analogs_by_spectrum or not candidate_smiles:
            return np.zeros(len(candidate_smiles))
        scores = np.zeros(len(candidate_smiles))
        for analogs in analogs_by_spectrum:
            scores += self._evidence(analogs, candidate_smiles)
        return scores / len(analogs_by_spectrum)

    def analogs(self, spectrum: Spectrum) -> list[tuple[str, float]]:
        """The structures whose library spectra are most like `spectrum`: each one's SMILES and similarity (blended
        over the spectrum indexes), the most similar first."""
        return self._analogs_from_hits(
            spectrum, (index.search(spectrum, self.config.hits) for index in self.spectrum_indexes)
        )

    def _analogs_from_hits(self, spectrum: Spectrum, matches: Iterable[SpectrumHits]) -> list[tuple[str, float]]:
        blended: dict[str, float] = {}
        for hits, weight in zip(matches, self.config.index_weights, strict=True):
            keys = self.library_structure_keys[hits.rows]
            # The hits come best first, so a structure's first hit is its best.
            _, first_hits = np.unique(keys, return_index=True)
            for position in np.sort(first_hits):
                key = str(keys[position])
                blended[key] = blended.get(key, 0.0) + weight * float(hits.similarities[position])
        by_key = {
            key: (self.library_smiles[key], similarity)
            for key, similarity in blended.items()
            if key in self.library_smiles
        }
        if self.predicted_analogs is not None:
            for key, smiles, similarity in self.predicted_analogs.matches(spectrum, self.config.hits):
                if key not in by_key or similarity > by_key[key][1]:
                    by_key[key] = (smiles, similarity)
        found = list(by_key.values())
        # A stable sort: with one index the hits' own order stands, equal similarities by file position.
        found.sort(key=lambda analog: -analog[1])
        return found[: self.config.analogs]

    def _evidence(self, analogs: list[tuple[str, float]], candidate_smiles: list[str]) -> np.ndarray:
        """Each candidate's evidence from one spectrum's `analogs`; zeros when the spectrum has none."""
        if not analogs:
            return np.zeros(len(candidate_smiles))
        weights = np.array([similarity for _, similarity in analogs])
        tanimoto = self.structure_fingerprinter.similarities(candidate_smiles, [smiles for smiles, _ in analogs])
        if self.config.form == AnalogEvidenceForm.BEST_PRODUCT:
            return (tanimoto * weights).max(axis=1)
        return tanimoto @ weights / weights.sum()


def _first_hits(hits: SpectrumHits, count: int) -> SpectrumHits:
    count = max(count, 0)
    return SpectrumHits(rows=hits.rows[:count], similarities=hits.similarities[:count])
