
from src.candidates.base import BaseCandidateGenerator
from src.candidates.datamodels import Candidate, MassEvidence, StructureScoreGeneratorConfig
from src.candidates.mass_match import mass_matched_positions
from src.candidates.structure_index import StructureIndex
from src.towers.base import BaseStructureScorer


class StructureScoreCandidateGenerator(BaseCandidateGenerator):
    """Proposes database structures that match the molecule's mass, the one the scorer rates highest first."""

    def __init__(
        self,
        structure_scorer: BaseStructureScorer,
        structure_index: StructureIndex,
        config: StructureScoreGeneratorConfig,
    ):
        self.structure_scorer = structure_scorer
        self.structure_index = structure_index
        self.config = config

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
        scores = self.structure_scorer.scores(evidence.spectra, candidate_smiles)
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
