"""A learned spectral channel beside the fixed RTE retrieval coordinates."""

from pathlib import Path

import numpy as np
import torch
from pydantic import ConfigDict

from src.common.datamodels import FrozenModel
from src.round_trip_encoder.peak_objective import FRAGMENT_BINS, fragment_histogram


def measured_bins(mzs, heights, precursor):
    """Nominal fragment-bin square-root intensities of cleaned, capped RTE inputs."""
    rows = len(precursor)
    output = np.empty((rows, FRAGMENT_BINS), dtype=np.float32)
    for first in range(0, rows, 256):
        group = slice(first, first + 256)
        masses, weights, parents = (torch.tensor(a[group]) for a in (mzs, heights, precursor))
        values = fragment_histogram(masses, weights, parents)
        output[group] = torch.nn.functional.normalize(values, dim=1).numpy()
    return output


class SpectralPeakChannel(FrozenModel):
    """Add fitted spectral coordinates to the measured scan, retaining its original structure query."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    peak_weights: np.ndarray
    parent_weights: np.ndarray
    offset: np.ndarray
    parent_sha256: str

    def from_bins(self, z: np.ndarray, bins: np.ndarray) -> np.ndarray:
        if z.ndim != 2 or bins.shape != (len(z), self.peak_weights.shape[0]) or z.shape[1] != len(self.parent_weights):
            raise ValueError("Incompatible parent vectors or fragment bins")
        if not np.isfinite(z).all() or not np.isfinite(bins).all():
            raise ValueError("Nonfinite spectrum inputs")
        return (bins @ self.peak_weights + z @ self.parent_weights + self.offset).astype(np.float32)

    def encode(self, z: np.ndarray, mzs: np.ndarray, heights: np.ndarray, precursor: np.ndarray) -> np.ndarray:
        """One row per genuine scan. Heights are the RTE preprocessor's normalized square-root intensities."""
        if mzs.ndim != 2 or mzs.shape != heights.shape or len(mzs) != len(z) or precursor.shape != (len(z),):
            raise ValueError("Misaligned spectrum inputs")
        coords = self.from_bins(z, measured_bins(mzs, heights, precursor))
        return np.concatenate((z, coords), axis=1)

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            peak_weights=self.peak_weights,
            parent_weights=self.parent_weights,
            offset=self.offset,
            parent_sha256=self.parent_sha256,
        )

    @classmethod
    def load(cls, path: Path, parent_sha256: str) -> "SpectralPeakChannel":
        with np.load(path, allow_pickle=False) as a:
            if a["parent_sha256"].item() != parent_sha256:
                raise ValueError("Spectral channel trained against different RTE weights")
            return cls(
                peak_weights=a["peak_weights"],
                parent_weights=a["parent_weights"],
                offset=a["offset"],
                parent_sha256=parent_sha256,
            )


class SpectrumBinDecoder(FrozenModel):
    """Predict root intensity on nominal fragment bins from one embedding."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    weights: np.ndarray
    bias: np.ndarray

    def predict(self, embedding: np.ndarray) -> np.ndarray:
        return np.maximum(embedding @ self.weights + self.bias, 0)

    def decode(self, embedding: np.ndarray, precursor_mzs: np.ndarray) -> dict[str, np.ndarray]:
        """Also return the normalized intensity distribution restricted to physical fragment bins."""
        roots = self.predict(embedding)
        masses = np.arange(roots.shape[1], dtype=np.float32)
        support = (masses > 0) & (masses[None, :] - 0.5 < precursor_mzs[:, None] - 2)
        intensity = np.where(support, roots**2, 0)
        intensity /= np.maximum(intensity.sum(axis=1, keepdims=True), np.finfo(np.float32).tiny)
        return {"decoded_root_intensity": roots, "fragment_mz": masses, "predicted_intensity": intensity}

    def save(self, path: Path) -> None:
        np.savez_compressed(path, weights=self.weights, bias=self.bias)

    @classmethod
    def load(cls, path: Path) -> "SpectrumBinDecoder":
        with np.load(path, allow_pickle=False) as a:
            return cls(weights=a["weights"], bias=a["bias"])
