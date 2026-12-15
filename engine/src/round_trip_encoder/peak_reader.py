"""Use a trained RTE and a fitted peak channel on a single measured spectrum or a batch."""

import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from src.common.content_hash import content_sha256, file_sha256
from src.round_trip_encoder.peak_channel import SpectralPeakChannel, SpectrumBinDecoder, measured_bins
from src.round_trip_encoder.repository.round_trip_encoder_repository import RoundTripEncoderRepository
from src.round_trip_encoder.sparse_peak_record import (
    NATIVE_VALUES,
    RECORD_VALUES,
    pack_sparse_peaks,
    unpack_sparse_peaks,
)
from src.round_trip_encoder.spectrum_embeddings import spectrum_side_embeddings
from src.spectra.datamodels import Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays
from src.spectra.preprocessing import SpectrumPreprocessor

PEAK_CHANNEL_MODELS = Path("models") / "round_trip_peak_channels"
ENERGY_DIRECTIONS = ("20-20", "20-40", "40-20", "40-40")
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
# The original published peak fits recorded only the weights. Their preprocessing and network
# identity are recoverable from the parent description kept with both replay archives.
STUDY_PARENT_WEIGHTS_SHA256 = "ff1980a24b7d7c2ee483e42b25b965be8a1db1a2383dafcc7b3bf617072f4ee9"
STUDY_PARENT_NETWORK_SHA256 = "59fd025a222e1a49c620bdde1d9869a0a7822c33a637dbecc11e109363dcdf0f"


def verify_peak_parent(store: RoundTripEncoderRepository, name: str, weights_sha256: str, network_sha256: str | None):
    """Verify the fitted parent weights and the settings used to interpret spectra and structures."""
    if file_sha256(store.weights_path(name)) != weights_sha256:
        raise ValueError("Peak channel was fitted against a different parent checkpoint")
    expected = STUDY_PARENT_NETWORK_SHA256 if weights_sha256 == STUDY_PARENT_WEIGHTS_SHA256 else network_sha256
    actual = content_sha256(store.description(name)["network"])
    if actual != expected or (network_sha256 is not None and network_sha256 != expected):
        raise ValueError("Peak channel was fitted against different parent network settings")


class RoundTripPeakReader:
    """The first coordinates are the parent's structure query. The extra coordinates describe the measured peaks."""

    def __init__(self, data_dir: Path, name: str, device: torch.device | str = "cpu"):
        if not NAME.fullmatch(name):
            raise ValueError("Invalid peak channel name")
        self.directory = data_dir / PEAK_CHANNEL_MODELS / name
        description = json.loads((self.directory / "model.json").read_text())
        parent = description["parent"]
        if description["name"] != name or not NAME.fullmatch(parent):
            raise ValueError("Invalid peak channel description")
        store = RoundTripEncoderRepository(data_dir)
        parent_sha = description["parent_sha256"]
        verify_peak_parent(store, parent, parent_sha, description.get("parent_network_sha256"))
        self.parent = parent
        self._hashes = description["files"]
        self.device = torch.device(device)
        model = store.load(parent, self.device)
        self.config = model.config.reader
        self.side = model.spectrum_side
        self.retrieval_width = self.side.projection.out_features
        self.channel = None
        if description.get("algorithm") == "sparse64":
            if self.retrieval_width != NATIVE_VALUES:
                raise ValueError("The sparse peak record requires the original 256 retrieval coordinates")
            self.width = RECORD_VALUES
        else:
            self.channel = SpectralPeakChannel.load(self._verified("peak-channel.npz"), parent_sha)
            self.width = self.retrieval_width + self.channel.peak_weights.shape[1]
        if description["retrieval_coordinates"] != [0, self.retrieval_width] or description["spectral_coordinates"] != [
            self.retrieval_width,
            self.width,
        ]:
            raise ValueError("Peak channel dimensions differ from the description")
        self.cleaner = SpectrumPreprocessor(self.config.preprocessing)
        self._decoders: dict[str, SpectrumBinDecoder] = {}

    @property
    def channel_sha256(self) -> str | None:
        """Digest of the verified continuous projection, if this reader has one."""
        return self._hashes.get("peak-channel.npz")

    @property
    def sparse_peaks(self) -> bool:
        """Whether the trailing values store alternating nominal masses and measured root intensities."""
        return self.channel is None

    def _verified(self, name: str) -> Path:
        path = self.directory / name
        if file_sha256(path) != self._hashes[name]:
            raise ValueError(f"Peak channel artifact digest differs for {name}")
        return path

    def embed(self, raw_spectra: Sequence[Spectrum], batch_size: int = 128) -> np.ndarray:
        """Embed raw physical intensities. Each row needs just its own spectrum, precursor and adduct."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        output = np.empty((len(raw_spectra), self.width), dtype=np.float32)
        for first in range(0, len(output), batch_size):
            batch = raw_spectra[first : first + batch_size]
            if any(
                s.adduct not in self.config.adducts or not np.isfinite(s.precursor_mz) or s.precursor_mz <= 0
                for s in batch
            ):
                raise ValueError("A spectrum has an unsupported adduct or an invalid precursor")
            arrays = spectrum_peak_arrays([self.cleaner.preprocess(s) for s in batch], self.config)
            z = spectrum_side_embeddings(self.side, arrays, self.device, batch_size)
            if self.channel is None:
                encoded = pack_sparse_peaks(z, measured_bins(arrays.mzs, arrays.intensities, arrays.precursor_mzs))
            else:
                encoded = self.channel.encode(z, arrays.mzs, arrays.intensities, arrays.precursor_mzs)
            output[first : first + len(z)] = encoded
        return output

    def decoder(self, direction: str) -> SpectrumBinDecoder:
        """Load the fitted response for the given source and target energies after checking its digest."""
        if direction not in ENERGY_DIRECTIONS:
            raise ValueError("Unknown decoder energy direction")
        if direction not in self._decoders:
            self._decoders[direction] = SpectrumBinDecoder.load(self._verified(f"decoder-{direction}.npz"))
        return self._decoders[direction]

    def decode(self, embedding: np.ndarray, precursor_mzs: np.ndarray, direction: str) -> dict[str, np.ndarray]:
        """Return root intensities and their physical-bin intensity distribution, normalized when nonempty."""
        if embedding.ndim != 2 or embedding.shape[1] != self.width or precursor_mzs.shape != (len(embedding),):
            raise ValueError("Misaligned spectrum embeddings or precursor masses")
        if not np.isfinite(embedding).all() or not np.isfinite(precursor_mzs).all() or np.any(precursor_mzs <= 0):
            raise ValueError("Decoder inputs require finite coordinates and positive precursor masses")
        if self.sparse_peaks:
            embedding = np.concatenate(unpack_sparse_peaks(embedding), axis=1)
        return self.decoder(direction).decode(embedding, precursor_mzs)
