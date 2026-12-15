from collections.abc import Collection, Iterable, Sequence

import numpy as np
import torch

from src.encoder.base import BaseSpectrumEncoder
from src.encoder.datamodels import LibraryEmbeddings
from src.encoder.network import SpectrumEncoderNetwork
from src.spectra.batch_peaks import padded_peaks
from src.spectra.datamodels import PeakArrays, PeakBatch, Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays

# Spectra embedded at a time.
EMBEDDING_BATCH = 8192


class NetworkSpectrumEncoder(BaseSpectrumEncoder):

    def __init__(self, network: SpectrumEncoderNetwork, device: torch.device):
        self.network = network.to(device).eval()
        self.device = device
        self.embedding_size = network.config.embedding_size

    def embed(self, spectra: Sequence[Spectrum]) -> np.ndarray:
        if not spectra:
            return np.zeros((0, self.embedding_size), dtype=np.float32)
        return self._embedded(spectrum_peak_arrays(spectra, self.network.config))

    def embed_library(self, peak_batches: Iterable[PeakBatch], adducts: Collection[str]) -> LibraryEmbeddings:
        config = self.network.config
        codes = {adduct: code for code, adduct in enumerate(config.adducts) if adduct in adducts}
        rows, kept_adducts, embeddings = [], [], []
        for batch in peak_batches:
            batch_codes = np.array([codes.get(adduct, -1) for adduct in batch.adducts])
            wanted = batch_codes >= 0
            if not wanted.any():
                continue
            mzs, intensities = padded_peaks(batch, config.preprocessing)
            batch_rows = (batch.first_row + np.arange(len(batch.peak_counts)))[wanted]
            rows.append(batch_rows)
            kept_adducts.append(np.array(batch.adducts, dtype=object)[wanted])
            embeddings.append(
                self._embedded(
                    PeakArrays(
                        rows=batch_rows,
                        mzs=mzs[wanted],
                        intensities=intensities[wanted],
                        precursor_mzs=batch.precursor_mzs[wanted].astype(np.float32),
                        adduct_codes=batch_codes[wanted].astype(np.int64),
                    )
                )
            )
        if not rows:
            return LibraryEmbeddings(
                rows=np.zeros(0, dtype=np.int64),
                adducts=np.zeros(0, dtype=object),
                embeddings=np.zeros((0, self.embedding_size), dtype=np.float32),
            )
        return LibraryEmbeddings(
            rows=np.concatenate(rows), adducts=np.concatenate(kept_adducts), embeddings=np.concatenate(embeddings)
        )

    def _embedded(self, arrays: PeakArrays) -> np.ndarray:
        embedded = []
        with torch.no_grad():
            for start in range(0, len(arrays.rows), EMBEDDING_BATCH):
                batch = slice(start, start + EMBEDDING_BATCH)
                embedded.append(
                    self.network(
                        torch.as_tensor(arrays.mzs[batch], device=self.device),
                        torch.as_tensor(arrays.intensities[batch], device=self.device),
                        torch.as_tensor(arrays.precursor_mzs[batch], device=self.device),
                        torch.as_tensor(arrays.adduct_codes[batch], device=self.device),
                    )
                    .float()
                    .cpu()
                    .numpy()
                )
        return np.concatenate(embedded)
