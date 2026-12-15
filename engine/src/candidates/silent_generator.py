
from src.candidates.base import BaseCandidateGenerator, BaseCandidateGeneratorFactory
from src.candidates.datamodels import Candidate, MassEvidence, PoolContext


class SilentCandidateGenerator(BaseCandidateGenerator):
    """Proposes no candidate for any molecule."""

    def generate(self, evidence: MassEvidence) -> list[Candidate]:
        return []


class SilentGeneratorFactory(BaseCandidateGeneratorFactory):
    """Makes the silent generator for each run: it reads nothing of the run."""

    def generator(self, context: PoolContext) -> SilentCandidateGenerator:
        return SilentCandidateGenerator()
