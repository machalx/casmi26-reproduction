"""A compact spectral head that adds structural-bit residuals to a frozen fingerprint predictor."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import sparse

from src.public_stack.datamodels import SpectrumView
from src.spectra.binning import SpectrumBinner
from src.spectra.datamodels import BinnedSpectrumIndexConfig, SpectrumPreprocessingConfig

FRAGMENT_WIDTH, LOSS_WIDTH = 2048, 1024
FEATURE_WIDTH = FRAGMENT_WIDTH + LOSS_WIDTH
MAX_PEAKS = 64
PRECURSOR_EXCLUSION_DA = 1.0


def _binner(width: float) -> SpectrumBinner:
    return SpectrumBinner(SpectrumPreprocessingConfig(), BinnedSpectrumIndexConfig(bin_width=width, neighbour_bins=0))


class ResidualSpectrumFeatures:
    """Signed-hashed fragment and loss vectors on the fingerprint reader's physical acquisitions."""

    def __init__(
        self, *, split_fragments: bool = False, mode_deviation: bool = False, fragment_gaps: bool = False
    ) -> None:
        self.mode_deviation = mode_deviation
        self.fragments = _binner(0.02)
        self.losses = _binner(0.5)
        rng = np.random.default_rng(1083)
        self.fragment_map = self._projection(self.fragments.dimensions, FRAGMENT_WIDTH, rng)
        self.loss_map = self._projection(self.losses.dimensions, LOSS_WIDTH, rng)

        self.gap_map = (
            self._projection(self.fragments.dimensions, FRAGMENT_WIDTH, np.random.default_rng(20261205))
            if fragment_gaps
            else None
        )
        if split_fragments:
            # Child buckets retain the original coordinate and sign, so summing the
            # two children gives exactly the former feature before float32 rounding.
            parent = self.fragment_map
            child = np.random.default_rng(20261204).integers(2, size=self.fragments.dimensions)
            columns = parent.indices + FRAGMENT_WIDTH * child
            self.fragment_map = sparse.csr_matrix(
                (parent.data.copy(), columns, parent.indptr.copy()),
                shape=(parent.shape[0], 2 * FRAGMENT_WIDTH),
            )

    @classmethod
    def from_encoding(cls, encoding: str) -> "ResidualSpectrumFeatures":
        variants = {
            "original-v1": {},
            "split-fragments-v1": {"split_fragments": True},
            "polarity-v1": {"mode_deviation": True},
            "split-fragments-polarity-v1": {"split_fragments": True, "mode_deviation": True},
            "product-ion-gaps-v1": {"fragment_gaps": True},
        }
        if encoding not in variants:
            raise ValueError(f"Unknown spectral residual input encoding {encoding!r}")
        return cls(**variants[encoding])

    @property
    def width(self) -> int:
        width = self.fragment_map.shape[1] + LOSS_WIDTH
        if self.gap_map is not None:
            width += self.gap_map.shape[1]
        return 2 * width if self.mode_deviation else width

    @staticmethod
    def _projection(n_bins: int, width: int, rng: np.random.Generator) -> sparse.csr_matrix:
        columns = rng.integers(width, size=n_bins)
        signs = (rng.integers(2, size=n_bins) * 2 - 1).astype(np.float32)
        return sparse.csr_matrix((signs, (np.arange(n_bins), columns)), shape=(n_bins, width))

    def spectra(self, views: Sequence[SpectrumView]) -> sparse.csr_matrix:
        rows, masses, losses, strengths = [], [], [], []
        gap_rows, gap_masses, gap_strengths = [], [], []
        for i, view in enumerate(views):
            # Score both channels from the same rounded precursor as the base reader.
            precursor = round(view.precursor_mz, 1)
            use = np.flatnonzero((view.mzs <= precursor - PRECURSOR_EXCLUSION_DA) & (view.intensities > 0.0))
            use = use[np.argsort(-view.intensities[use], kind="stable")[:MAX_PEAKS]]
            mass = view.mzs[use].astype(np.float64)
            if self.gap_map is not None:
                top = use[:12]
                first, second = np.triu_indices(len(top), 1)
                gaps = np.abs(mass[first] - mass[second])
                include = gaps >= 1.0
                heights = view.intensities[top]
                gap_rows.extend([i] * int(include.sum()))
                gap_masses.extend(gaps[include])
                gap_strengths.extend(np.square(heights[first[include]] * heights[second[include]]))
            rows.extend([i] * len(use))
            masses.extend(mass)
            losses.extend(precursor - mass)
            # SpectrumView holds square-root intensities already. bin_peaks takes the ordinary intensities.
            strengths.extend(np.square(view.intensities[use]))
        row = np.asarray(rows, dtype=np.int64)
        intensity = np.asarray(strengths, dtype=np.float32)
        fragment = self.fragments.bin_peaks(len(views), row, np.asarray(masses), intensity)
        loss = self.losses.bin_peaks(len(views), row, np.asarray(losses), intensity)
        combined = sparse.hstack((fragment @ self.fragment_map, loss @ self.loss_map), format="csr")
        if self.gap_map is not None:
            gaps = self.fragments.bin_peaks(
                len(views),
                np.asarray(gap_rows, dtype=np.int64),
                np.asarray(gap_masses),
                np.asarray(gap_strengths, dtype=np.float32),
            )
            combined = sparse.hstack((combined, gaps @ self.gap_map), format="csr")
        combined.eliminate_zeros()
        combined = combined * np.float32(np.sqrt(0.5))
        if self.mode_deviation:
            mode = np.array([view.mode for view in views], np.float32)
            if not np.all(np.isin(mode, [-1, 1])):
                raise ValueError("A mode-specific spectral head needs the measured ionization sign")
            deviation = combined.multiply((0.5 * mode)[:, None])
            combined = sparse.hstack((combined, deviation), format="csr")
        return combined

    def molecule_means(self, views: Sequence[SpectrumView], counts: Sequence[int]) -> sparse.csr_matrix:
        counts = np.asarray(counts, dtype=np.int64)
        if np.any(counts <= 0) or counts.sum() != len(views):
            raise ValueError("Spectral features require the original nonempty acquisition groups in order")
        acquisition = np.arange(len(views))
        groups = np.repeat(np.arange(len(counts)), counts)
        weights = np.repeat((1 / counts).astype(np.float32), counts)
        pooling = sparse.csr_matrix((weights, (groups, acquisition)), shape=(len(counts), len(views)))
        return pooling @ self.spectra(views)


class SpectralFingerprintResidual:
    """One sparse-to-dense head in the s0 predictor, bound to its fingerprint axis order."""

    def __init__(
        self, weights: np.ndarray, axes: np.ndarray, positions: np.ndarray, *, encoding: str = "original-v1"
    ) -> None:
        self.features = ResidualSpectrumFeatures.from_encoding(encoding)
        self.encoding = encoding
        if (
            weights.shape != (self.features.width, len(axes))
            or axes.ndim != 1
            or axes.dtype.kind not in "iu"
            or not len(axes)
            or np.any(axes < 0)
            or np.any(axes >= len(positions))
            or len(set(axes)) != len(axes)
            or not np.isfinite(weights).all()
        ):
            raise ValueError("Spectral residual weights and fingerprint axes do not match")
        self.weights = np.ascontiguousarray(weights, dtype=np.float32)
        self.axes = axes
        self.positions = positions

    @classmethod
    def load(cls, path: Path, parent_sha256: str, positions: np.ndarray) -> "SpectralFingerprintResidual":
        with np.load(path, allow_pickle=False) as artifact:
            if str(artifact["parent_sha256"]) != parent_sha256 or not np.array_equal(artifact["positions"], positions):
                raise ValueError("Spectral residual artifact does not bind to this fingerprint checkpoint")
            return cls(
                artifact["weights"],
                artifact["axes"],
                positions,
                encoding=str(artifact["encoding"]) if "encoding" in artifact else "original-v1",
            )

    def attach(self, original: np.ndarray, features: sparse.csr_matrix, scale: float) -> np.ndarray:
        """Keep the original s0 logits and add the learned score only on the head's selected axes."""
        if (
            original.ndim != 2
            or original.shape[1] != len(self.positions)
            or features.shape != (len(original), self.features.width)
            or not np.isfinite(scale)
        ):
            raise ValueError("The head features and original logits must share the fingerprint query roster")
        if scale == 0.0:
            return original
        scores = original.copy()
        scores[:, self.axes] += np.float32(scale) * (features @ self.weights)
        return scores
