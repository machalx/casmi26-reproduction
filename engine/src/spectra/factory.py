
from src.spectra.base import BaseSpectrumSimilarity
from src.spectra.datamodels import HitSimilarity
from src.spectra.greedy_cosine import GreedyCosineSimilarity
from src.spectra.modified_cosine import ModifiedCosineSimilarity


def hit_similarity(similarity: HitSimilarity, tolerance: float) -> BaseSpectrumSimilarity:
    """The similarity that scores a hit of the binned index again, pairing peaks at most `tolerance` Da apart."""
    if similarity == HitSimilarity.MODIFIED_COSINE:
        return ModifiedCosineSimilarity(tolerance)
    return GreedyCosineSimilarity(tolerance)
