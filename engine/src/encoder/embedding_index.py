
from collections.abc import Collection, Iterable

import numpy as np
import torch

from src.encoder.base import BaseSpectrumEncoder
from src.encoder.datamodels import EmbeddingSpectrumIndexConfig
from src.spectra.base import BaseSpectrumIndex
from src.spectra.datamodels import PeakBatch, Spectrum, SpectrumHits

EMPTY_HITS = SpectrumHits(rows=np.array([], dtype=np.int64), similarities=np.array([], dtype=np.float32))


class EmbeddingSpectrumIndex(BaseSpectrumIndex):
    """Library spectra as embeddings of length 1, searched by cosine."""

    def __init__(
        self,
        spectrum_encoder: BaseSpectrumEncoder,
        rows: np.ndarray,
        adducts: np.ndarray,
        embeddings: torch.Tensor,
        config: EmbeddingSpectrumIndexConfig,
        allowed: torch.Tensor | None = None,
    ):
        self.spectrum_encoder = spectrum_encoder
        # The library spectra's file positions, rising, each one's adduct, and their embeddings in the same order.
        self.rows = rows
        self.adducts = adducts
        self.embeddings = embeddings
        self.config = config
        # Which library spectra may be returned; all of them when None.
        self.allowed = allowed
        self._of_adduct: dict[str, torch.Tensor] = {}

    @property
    def spectrum_count(self) -> int:
        return len(self.rows)

    def restricted_to(self, rows: np.ndarray) -> "EmbeddingSpectrumIndex":
        allowed = torch.as_tensor(np.isin(self.rows, np.unique(rows)), device=self.embeddings.device)
        return EmbeddingSpectrumIndex(
            self.spectrum_encoder, self.rows, self.adducts, self.embeddings, self.config, allowed
        )

    def search(self, query: Spectrum, count: int) -> SpectrumHits:
        if count <= 0 or len(self.rows) == 0:
            return EMPTY_HITS
        embedding = torch.as_tensor(self.spectrum_encoder.embed([query])[0], device=self.embeddings.device)
        similarities = self.embeddings @ embedding.to(self.embeddings.dtype)
        if self.allowed is not None:
            similarities = similarities.masked_fill(~self.allowed, 0.0)
        if self.config.same_adduct:
            similarities = similarities.masked_fill(~self._adduct_mask(query.adduct), 0.0)
        best = similarities.topk(min(count, len(self.rows)))
        found = best.indices[best.values > 0].cpu().numpy()
        values = best.values[best.values > 0].float().cpu().numpy()
        order = np.lexsort((self.rows[found], -values))
        return SpectrumHits(rows=self.rows[found[order]], similarities=np.minimum(values[order], 1.0))

    def _adduct_mask(self, adduct: str) -> torch.Tensor:
        if adduct not in self._of_adduct:
            self._of_adduct[adduct] = torch.as_tensor(self.adducts == adduct, device=self.embeddings.device)
        return self._of_adduct[adduct]


def build_embedding_spectrum_index(
    peak_batches: Iterable[PeakBatch],
    spectrum_encoder: BaseSpectrumEncoder,
    adducts: Collection[str],
    device: torch.device,
    config: EmbeddingSpectrumIndexConfig,
) -> EmbeddingSpectrumIndex:
    """The index of the spectra in `peak_batches` whose adduct is one of `adducts`, embedded by `spectrum_encoder` and
    kept on `device`."""
    library = spectrum_encoder.embed_library(peak_batches, adducts)
    return EmbeddingSpectrumIndex(
        spectrum_encoder,
        library.rows,
        library.adducts,
        torch.as_tensor(library.embeddings, device=device),
        config,
    )
