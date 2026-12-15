
from collections.abc import Mapping, Sequence

from src.chem.connectivity_key import ConnectivityKeyer
from src.evaluation.datamodels import RankingScore
from src.evaluation.submission import TOP_K


def first_match_rank(true_key: str, candidate_keys: Sequence[str | None]) -> int | None:
    """The 1-based rank of the first of the first `TOP_K` candidates whose key is `true_key`, or None.

    Every candidate keeps its position: an invalid one (key None) or a repeat of a wrong structure still takes a rank.
    """
    for rank, key in enumerate(candidate_keys[:TOP_K], start=1):
        if key == true_key:
            return rank
    return None


class RankingScorer:
    """Scores submissions' rankings against the true structures."""

    def __init__(self, connectivity_keyer: ConnectivityKeyer):
        self.connectivity_keyer = connectivity_keyer

    def reciprocal_ranks(self, solution: Mapping[str, str], rankings: Mapping[str, Sequence[str]]) -> dict[str, float]:
        """Each solution molecule's own score: 1 / the rank of its true structure in its ranking, 0 when it is not
        among the first 25 or the molecule has no ranking. Their mean is the metric."""
        reciprocal = {}
        for molecule_id, true_smiles in solution.items():
            true_key = self.connectivity_keyer.key(true_smiles)
            if true_key is None:
                raise ValueError(f"the true structure of molecule {molecule_id!r}, {true_smiles!r}, has no key")
            candidate_keys = [self.connectivity_keyer.key(smiles) for smiles in rankings.get(molecule_id, [])[:TOP_K]]
            rank = first_match_rank(true_key, candidate_keys)
            reciprocal[molecule_id] = 1.0 / rank if rank else 0.0
        return reciprocal

    def score(self, solution: Mapping[str, str], rankings: Mapping[str, Sequence[str]]) -> RankingScore:
        """Score `rankings` (candidate SMILES by molecule id, best first) against `solution` (the true SMILES by
        molecule id). Every solution molecule counts; one without a ranking scores 0, and rankings of molecules the
        solution doesn't have are ignored.

        Raises ValueError if a true structure has no connectivity key: the solution is wrong, not the submission.
        """
        if not solution:
            raise ValueError("the solution has no molecules")
        ranks: list[int | None] = []
        unkeyed_candidates = 0
        for molecule_id, true_smiles in solution.items():
            true_key = self.connectivity_keyer.key(true_smiles)
            if true_key is None:
                raise ValueError(f"the true structure of molecule {molecule_id!r}, {true_smiles!r}, has no key")
            candidate_keys = [self.connectivity_keyer.key(smiles) for smiles in rankings.get(molecule_id, [])[:TOP_K]]
            unkeyed_candidates += candidate_keys.count(None)
            ranks.append(first_match_rank(true_key, candidate_keys))
        molecules = len(ranks)
        return RankingScore(
            molecules=molecules,
            mean_reciprocal_rank=sum(1 / rank for rank in ranks if rank is not None) / molecules,
            hit_at_1=_hit_share(ranks, 1),
            hit_at_5=_hit_share(ranks, 5),
            hit_at_25=_hit_share(ranks, 25),
            missing_molecules=sum(molecule_id not in rankings for molecule_id in solution),
            unkeyed_candidates=unkeyed_candidates,
        )


def _hit_share(ranks: Sequence[int | None], depth: int) -> float:
    return sum(rank is not None and rank <= depth for rank in ranks) / len(ranks)
