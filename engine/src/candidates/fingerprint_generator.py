
from src.candidates.base import BaseCandidateGenerator
from src.candidates.datamodels import Candidate, FingerprintGeneratorConfig, MassEvidence
from src.candidates.mass_match import mass_matched_positions
from src.candidates.structure_index import StructureIndex
from src.chem.fingerprint import StructureFingerprinter
from src.fingerprint.base import BaseFingerprintPredictor
from src.fingerprint.similarity import fingerprint_similarities


class FingerprintCandidateGenerator(BaseCandidateGenerator):
    """Proposes database structures that match the molecule's mass, the one most like the predicted fingerprint
    first."""

    def __init__(
        self,
        fingerprint_predictor: BaseFingerprintPredictor,
        structure_index: StructureIndex,
        structure_fingerprinter: StructureFingerprinter,
        config: FingerprintGeneratorConfig,
    ):
        if (structure_fingerprinter.radius, structure_fingerprinter.size) != (
            fingerprint_predictor.fingerprint_radius,
            fingerprint_predictor.fingerprint_size,
        ):
            raise ValueError("the candidates' fingerprints must be the kind the predictor predicts")
        self.fingerprint_predictor = fingerprint_predictor
        self.structure_index = structure_index
        self.structure_fingerprinter = structure_fingerprinter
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
        predicted = self.fingerprint_predictor.predict(evidence.spectra).mean(axis=0)
        scores = fingerprint_similarities(
            predicted, self.structure_fingerprinter.bits(candidate_smiles), self.config.similarity
        )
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
