"""Score candidate structures with an in-house RTE head over selected RDKit fingerprint bits."""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from src.fingerprint.datamodels import EmbeddingFingerprintConfig
from src.public_stack.fitted_bit_selection import pack_structures
from src.public_stack.selected_fingerprint import RAW_BITS, RAW_BLOCKS
from src.public_stack.selected_fingerprint import SELECTED_LAYOUT as SELECTED_LAYOUT
from src.round_trip_encoder.fingerprint_reader import PCA_CHANNEL, RteFingerprintNetwork, measured_rte_records
from src.round_trip_encoder.peak_reader import RoundTripPeakReader
from src.spectra.datamodels import PeakArrays


class SelectedRteFingerprintScorer:
    """Sum the spectrum's mean separation logits at the candidate's selected set bits."""

    def __init__(
        self,
        peak: RoundTripPeakReader,
        network: RteFingerprintNetwork,
        positions: np.ndarray,
        packed: Callable[[Sequence[str]], np.ndarray] = pack_structures,
    ):
        if (
            positions.ndim != 1
            or positions.dtype.kind not in "iu"
            or not len(positions)
            or np.any(positions[1:] <= positions[:-1])
            or positions[0] < 0
            or positions[-1] >= RAW_BITS
            or len(positions) != network.config.fingerprint_size
        ):
            raise ValueError("Selected bit positions must be distinct, increasing and aligned with the output head")
        if peak.config.preprocessing != network.config.preprocessing or peak.config.adducts != network.config.adducts:
            raise ValueError("The fingerprint head and released RTE expect different spectra")
        self.peak = peak
        self.network = network.to(peak.device).eval()
        self.positions = positions
        self.packed = packed

    @classmethod
    def load(
        cls,
        data: Path,
        checkpoint: Path,
        device: torch.device,
        packed: Callable = pack_structures,
        *,
        fit_manifest_sha256: str | None = None,
    ):
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if state["target_layout"] != SELECTED_LAYOUT or tuple(state["blocks"]) != RAW_BLOCKS:
            raise ValueError("Expected the seven-block fingerprint head")
        if fit_manifest_sha256 is not None and fit_manifest_sha256 != state["fit_manifest_sha256"]:
            raise ValueError("Fingerprint checkpoint was trained on a different fit release")
        peak = RoundTripPeakReader(data, PCA_CHANNEL, device)
        if peak.channel_sha256 != state["basis_sha256"]:
            raise ValueError("The RTE fingerprint head expects a different PCA channel")
        config = EmbeddingFingerprintConfig.model_validate(state["config"])
        network = RteFingerprintNetwork(config, use_peak_suffix=True)
        network.load_state_dict(state["weights"])
        return cls(peak, network, state["positions"].numpy(), packed)

    @torch.no_grad()
    def scores(self, arrays: PeakArrays, candidates: Sequence[str]) -> np.ndarray:
        if len(arrays.rows) == 0 or not len(candidates):
            return np.zeros(len(candidates), dtype=np.float64)
        values, _ = measured_rte_records(self.peak, arrays)
        _, logits = self.network.logits_and_separation(
            torch.from_numpy(values).to(self.peak.device),
            torch.as_tensor(arrays.adduct_codes, dtype=torch.long, device=self.peak.device),
        )
        weights = logits.mean(dim=0).cpu().numpy()
        return score_selected_bits(candidates, self.positions, weights, self.packed)


def score_selected_bits(
    candidates: Sequence[str], positions: np.ndarray, logits: np.ndarray, packed: Callable[[Sequence[str]], np.ndarray]
) -> np.ndarray:
    """Sum each candidate's selected set-bit logits, using the same structure encoding as its fit."""
    scores = np.empty(len(candidates), dtype=np.float64)
    for start in range(0, len(candidates), 256):
        part = slice(start, start + 256)
        raw = np.unpackbits(packed(candidates[part]), axis=1, count=RAW_BITS)
        scores[part] = np.einsum("ij,j->i", raw[:, positions], logits, dtype=np.float64)
    return scores
