"""A Morgan fingerprint reader on the frozen RTE measured peak channel."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.fingerprint.base import BaseFingerprintPredictor, BaseMeasurementReader
from src.fingerprint.datamodels import EmbeddingFingerprintConfig
from src.fingerprint.embedding_network import EmbeddingFingerprintNetwork
from src.round_trip_encoder.peak_channel import measured_bins
from src.round_trip_encoder.peak_reader import RoundTripPeakReader
from src.round_trip_encoder.sparse_peak_record import NATIVE_VALUES, RECORD_VALUES, pack_sparse_peaks
from src.round_trip_encoder.spectrum_embeddings import spectrum_side_embeddings
from src.spectra.datamodels import PeakArrays, Spectrum
from src.spectra.peak_arrays import spectrum_peak_arrays

PCA_CHANNEL = "rte-1b-all-peak128-pca"
SPARSE_CHANNEL = "rte-1b-all-sparse64"
MORGAN_LAYOUT = "morgan-radius2-size4096"


class RteFingerprintNetwork(EmbeddingFingerprintNetwork):
    """Independent bit-probability and candidate-separation heads over the same spectrum features."""

    def __init__(self, config: EmbeddingFingerprintConfig, use_peak_suffix: bool):
        if config.reader != PCA_CHANNEL or config.embedding_size != RECORD_VALUES or config.collision_energy:
            raise ValueError("The RTE fingerprint head requires the measured PCA128 channel and adducts")
        super().__init__(config)
        self.use_peak_suffix = use_peak_suffix
        self.separation = nn.Linear(config.hidden_size, config.fingerprint_size)

    def logits_and_separation(
        self, embeddings: torch.Tensor, adduct_codes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_peak_suffix:
            embeddings = embeddings.clone()
            embeddings[:, NATIVE_VALUES:] = 0
        features = self.features(embeddings, adduct_codes)
        return self.output(features), self.separation(features)

    def forward(self, embeddings: torch.Tensor, adduct_codes: torch.Tensor) -> torch.Tensor:
        return self.logits_and_separation(embeddings, adduct_codes)[0]


def measured_rte_records(
    reader: RoundTripPeakReader, arrays: PeakArrays, batch_size: int = 128, keep_sparse: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """Encode cleaned peaks once. The dense and optional storage record share the exact same native prefix."""
    if reader.channel is None or reader.retrieval_width != NATIVE_VALUES or reader.width != RECORD_VALUES:
        raise ValueError("A measured PCA128 reader is required")
    precursor = np.round(arrays.precursor_mzs, decimals=1).astype(np.float32)
    if not np.isfinite(precursor).all() or np.any(precursor <= 0):
        raise ValueError("Fingerprint precursors must be finite and positive")
    arrays = arrays.model_copy(update={"precursor_mzs": precursor})
    with torch.autocast(reader.device.type, enabled=False):
        native = spectrum_side_embeddings(reader.side, arrays, reader.device, batch_size)
    dense = np.empty((len(native), RECORD_VALUES), np.float32)
    dense[:, :NATIVE_VALUES] = native
    sparse = np.empty_like(dense) if keep_sparse else None
    for start in range(0, len(native), 2048):
        part = slice(start, start + 2048)
        bins = measured_bins(arrays.mzs[part], arrays.intensities[part], precursor[part])
        dense[part, NATIVE_VALUES:] = reader.channel.from_bins(native[part], bins)
        if sparse is not None:
            sparse[part] = pack_sparse_peaks(native[part], bins)
    return dense, sparse


class RteFingerprintReader(BaseFingerprintPredictor, BaseMeasurementReader):
    """Morgan probabilities per spectrum or their mean over the scans of a writer measurement."""

    def __init__(self, peak_reader: RoundTripPeakReader, network: RteFingerprintNetwork):
        if (
            network.config.adducts != peak_reader.config.adducts
            or network.config.preprocessing != peak_reader.config.preprocessing
        ):
            raise ValueError("Fingerprint head and spectrum reader use different layouts")
        self.peak_reader = peak_reader
        self.device = peak_reader.device
        self.network = network.to(self.device).eval()
        self.fingerprint_radius = network.config.fingerprint_radius
        self.fingerprint_size = network.config.fingerprint_size

    @classmethod
    def load(cls, data_dir: Path, checkpoint: Path, device: torch.device | str = "cpu") -> "RteFingerprintReader":
        """Load a local fitted reader and verify its released PCA basis and encoder through the peak reader."""
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = EmbeddingFingerprintConfig.model_validate(saved["config"])
        if saved.get("target_layout") != MORGAN_LAYOUT or (config.fingerprint_radius, config.fingerprint_size) != (
            2,
            4096,
        ):
            raise ValueError("The writer requires radius-2, 4096-bit Morgan probabilities")
        reader = RoundTripPeakReader(data_dir, PCA_CHANNEL, device)
        if saved["basis_sha256"] != reader.channel_sha256:
            raise ValueError("Fingerprint head was fitted on a different PCA128 basis")
        network = RteFingerprintNetwork(config, saved["use_peak_suffix"])
        network.load_state_dict(saved["weights"], strict=True)
        return cls(reader, network)

    @torch.no_grad()
    def outputs(self, arrays: PeakArrays) -> tuple[np.ndarray, np.ndarray]:
        """Return each cleaned scan's bit probabilities and its independent separation logits."""
        features, _ = measured_rte_records(self.peak_reader, arrays)
        return self.outputs_from_records(features, arrays.adduct_codes)

    @torch.no_grad()
    def outputs_from_records(self, features: np.ndarray, adduct_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Use dense records already made with this frozen spectrum reader."""
        with torch.autocast(self.device.type, enabled=False):
            bits, separation = self.network.logits_and_separation(
                torch.from_numpy(features).to(self.device), torch.from_numpy(adduct_codes).to(self.device)
            )
            return bits.sigmoid().cpu().numpy(), separation.cpu().numpy()

    def predict(self, spectra: Sequence[Spectrum], formula: np.ndarray | None = None) -> np.ndarray:
        """Per-scan probabilities from already cleaned peaks, as in `BaseFingerprintPredictor`."""
        return self.outputs(spectrum_peak_arrays(spectra, self.peak_reader.config))[0]

    def predict_raw(self, spectra: Sequence[Spectrum]) -> np.ndarray:
        """Per-scan probabilities from raw intensities, applying the RTE's cleaning once."""
        return self.predict([self.peak_reader.cleaner.preprocess(s) for s in spectra])

    def read(self, spectra: Sequence[Spectrum]) -> np.ndarray:
        if not spectra:
            return np.zeros(self.fingerprint_size, dtype=np.float32)
        return self.predict(spectra).mean(axis=0)

    def read_slots(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        precursor_mzs: torch.Tensor,
        adduct_codes: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        if (
            mzs.ndim != 3
            or intensities.shape != mzs.shape
            or not (precursor_mzs.shape == adduct_codes.shape == present.shape == mzs.shape[:2])
            or present.dtype != torch.bool
        ):
            raise ValueError("Misaligned fingerprint measurement slots")
        slots = torch.zeros((*present.shape, self.fingerprint_size), dtype=torch.float32, device=mzs.device)
        if bool(present.any()):
            masses, heights, precursors = (
                values[present].detach().to(device="cpu", dtype=torch.float32).numpy()
                for values in (mzs, intensities, precursor_mzs)
            )
            adducts = adduct_codes[present].detach().to(device="cpu", dtype=torch.long).numpy()
            arrays = PeakArrays(
                rows=np.arange(len(masses)),
                mzs=masses,
                intensities=heights,
                precursor_mzs=precursors,
                adduct_codes=adducts,
            )
            slots[present] = torch.from_numpy(self.outputs(arrays)[0]).to(slots.device)
        return slots.sum(dim=1) / present.sum(dim=1).clamp_min(1)[:, None]
