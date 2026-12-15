from collections.abc import Sequence

from src.candidates.base import BasePoolOrderer
from src.candidates.datamodels import Candidate, PooledCandidate


class ReciprocalRankOrderer(BasePoolOrderer):

    def __init__(self, constant: float = 60.0):
        self.constant = constant

    def ordered(self, pool: Sequence[PooledCandidate]) -> list[Candidate]:
        library_ranks = self._ranks(pool, lambda candidate: candidate.library_score)
        analog_ranks = self._ranks(pool, lambda candidate: candidate.analog_score)
        candidates = [
            Candidate(
                structure_key=pooled.structure_key,
                smiles=pooled.smiles,
                score=sum(
                    1.0 / (self.constant + ranks[pooled.structure_key])
                    for ranks in (library_ranks, analog_ranks)
                    if pooled.structure_key in ranks
                ),
                mass_error_ppm=pooled.mass_error_ppm,
            )
            for pooled in pool
        ]
        candidates.sort(key=lambda candidate: (-candidate.score, abs(candidate.mass_error_ppm), candidate.smiles))
        return candidates

    @staticmethod
    def _ranks(pool: Sequence[PooledCandidate], score) -> dict[str, int]:
        """The 1-based rank of each candidate the generator proposed, by its score."""
        proposed = [candidate for candidate in pool if score(candidate) is not None]
        proposed.sort(key=lambda candidate: (-score(candidate), abs(candidate.mass_error_ppm), candidate.smiles))
        return {candidate.structure_key: rank for rank, candidate in enumerate(proposed, start=1)}
