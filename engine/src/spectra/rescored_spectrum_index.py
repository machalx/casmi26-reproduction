
import numpy as np

from src.spectra.base import BaseHitSimilarity, BaseSpectrumIndex
from src.spectra.datamodels import HitRescoringConfig, Spectrum, SpectrumHits


class RescoredSpectrumIndex(BaseSpectrumIndex):
    """`spectrum_index`'s hits, scored again by `hit_similarity`."""

    def __init__(
        self, spectrum_index: BaseSpectrumIndex, hit_similarity: BaseHitSimilarity, config: HitRescoringConfig
    ):
        self.spectrum_index = spectrum_index
        self.hit_similarity = hit_similarity
        self.config = config

    def search(self, query: Spectrum, count: int) -> SpectrumHits:
        if count <= 0:
            return SpectrumHits(rows=np.array([], dtype=np.int64), similarities=np.array([], dtype=np.float32))
        hits = self.spectrum_index.search(query, max(count, self.config.searched))
        if len(hits.rows) == 0:
            return hits
        similarities = np.asarray(self.hit_similarity.similarities(query, hits.rows), dtype=np.float32)
        found = np.flatnonzero(similarities > 0)
        # Best first; equal similarities by file position, so the order is deterministic.
        found = found[np.lexsort((hits.rows[found], -similarities[found]))][:count]
        return SpectrumHits(rows=hits.rows[found], similarities=similarities[found])

    def restricted_to(self, rows: np.ndarray) -> "RescoredSpectrumIndex":
        return RescoredSpectrumIndex(self.spectrum_index.restricted_to(rows), self.hit_similarity, self.config)
