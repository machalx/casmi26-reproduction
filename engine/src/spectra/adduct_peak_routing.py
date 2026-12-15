"""Accurate-mass fragment anchors and source-only intensity transfer between adducts."""

import json
from pathlib import Path

import numpy as np
from pydantic import ConfigDict
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit

from src.chem.adduct import adduct_named
from src.common.datamodels import FrozenModel
from src.spectra.datamodels import BagOfPeaksConfig, PeakCleaningConfig, Spectrum
from src.spectra.peak_cleaning import PeakCleaner
from src.spectra.preprocessing import SpectrumPreprocessor

TARGET = "[M+H]+"
SOURCES = ("[M+Na]+", "[M-H2O+H]+")
ROUTE_TARGETS = {
    **dict.fromkeys(SOURCES, TARGET),
    "[M+NH4]+": TARGET,
    "[M+CH2O2-H]-": "[M-H]-",
    "[M-2H2O+H]+": TARGET,
}
TOP_PEAKS = 64
PRECURSOR_MARGIN = 1.6
MATCH_DA = 0.01
RANK_BUCKETS = 8
GAIN_PENALTY = 0.01
_PREPROCESS = SpectrumPreprocessor(BagOfPeaksConfig().preprocessing)
_CLEAN = PeakCleaner(PeakCleaningConfig(isotope_copies=False, precursor_margin_below=PRECURSOR_MARGIN))


class Anchors(FrozenModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    mzs: np.ndarray
    source_mzs: np.ndarray
    source_roots: np.ndarray
    source_ranks: np.ndarray
    shifted: np.ndarray
    source_precursor: float
    target_precursor: float


def clean_spectrum(mzs: np.ndarray, intensities: np.ndarray, precursor: float, adduct: str) -> Spectrum:
    if not np.isfinite(precursor) or precursor <= 0 or np.ndim(mzs) != 1 or np.ndim(intensities) != 1:
        raise ValueError("the measured precursor or peak vectors are malformed")
    raw = Spectrum(
        spectrum_id="adduct-acquisition",
        mzs=np.asarray(mzs, dtype=np.float64),
        intensities=np.asarray(intensities, dtype=np.float64),
        precursor_mz=precursor,
        adduct=adduct,
    )
    return _CLEAN.clean(_PREPROCESS.preprocess(raw))


def anchors_for(source: Spectrum, *, include_shift: bool) -> Anchors:
    """Preserve accurate measured m/z and select source peaks by amplitude before proposing masses."""
    if source.adduct not in ROUTE_TARGETS:
        raise ValueError(f"{source.adduct}: no paired routing model exists")
    neutral = adduct_named(source.adduct).neutral_mass(source.precursor_mz)
    target = adduct_named(ROUTE_TARGETS[source.adduct]).precursor_mz(neutral)
    selected = np.argsort(-source.intensities, kind="stable")[:TOP_PEAKS]
    original = source.mzs[selected]
    roots = source.intensities[selected]
    ranks = np.arange(len(original), dtype=np.int64)
    if include_shift:
        mzs = np.concatenate((original, original + (target - source.precursor_mz)))
        shifted = np.arange(len(mzs)) >= len(original)
        originals = np.tile(original, 2)
        roots = np.tile(roots, 2)
        ranks = np.tile(ranks, 2)
    else:
        mzs, originals = original, original
        shifted = np.zeros(len(original), dtype=bool)
    valid = (mzs > 0) & (mzs <= target - PRECURSOR_MARGIN)
    index = np.flatnonzero(valid)
    _, representatives = np.unique(mzs[index], return_index=True)
    rows = index[np.sort(representatives)]
    return Anchors(
        mzs=mzs[rows],
        source_mzs=originals[rows],
        source_roots=roots[rows],
        source_ranks=ranks[rows],
        shifted=shifted[rows],
        source_precursor=source.precursor_mz,
        target_precursor=target,
    )


def assigned_roots(anchors: Anchors, target: Spectrum) -> np.ndarray:
    """Target root weights captured by exact maximum-intensity one-to-one matching of anchors."""
    return assigned_roots_at(anchors.mzs, target)


def assigned_roots_at(mzs: np.ndarray, target: Spectrum) -> np.ndarray:
    """Assign the largest available target signal to the supplied accurate masses."""
    near = np.abs(mzs[:, None] - target.mzs[None, :]) <= MATCH_DA
    weight = near * (target.intensities**2)[None, :]
    ours, theirs = linear_sum_assignment(weight, maximize=True)
    matched = near[ours, theirs]
    result = np.zeros(len(mzs))
    result[ours[matched]] = target.intensities[theirs[matched]]
    return result


def emitted_spectrum(mzs: np.ndarray, root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Take the strongest valid candidate masses and output sorted m/z with linear intensities."""
    order = np.lexsort((mzs, -root))
    kept = order[root[order] > 0][:TOP_PEAKS]
    kept = kept[np.argsort(mzs[kept], kind="stable")]
    return mzs[kept], root[kept] ** 2


class AdductIntensityCorrection(FrozenModel):
    """Fixed-m/z amplitude gains trained separately for the eight source rank buckets."""

    source_adduct: str
    gains: tuple[float, ...]

    @classmethod
    def load(cls, path: Path) -> "AdductIntensityCorrection":
        return cls.model_validate_json(path.read_text())

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.model_dump(), indent=2) + "\n")

    def predict(
        self, mzs: np.ndarray, intensities: np.ndarray, precursor_mz: float, source_adduct: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Translate one measured source without using any target spectrum or gallery identity."""
        if source_adduct != self.source_adduct or len(self.gains) != RANK_BUCKETS:
            raise ValueError("the correction is for a different source adduct")
        source = clean_spectrum(mzs, intensities, precursor_mz, source_adduct)
        anchors = anchors_for(source, include_shift=False)
        return emitted_spectrum(anchors.mzs, anchors.source_roots * np.asarray(self.gains)[anchors.source_ranks // 8])


def routing_features(anchors: Anchors, energy_ev: float) -> np.ndarray:
    if energy_ev not in (20, 40, 60):
        raise ValueError("the measured collision energy is outside the paired conditions")
    return np.column_stack(
        (
            anchors.source_roots,
            anchors.source_ranks / (TOP_PEAKS - 1),
            anchors.source_mzs / anchors.source_precursor,
            anchors.mzs / anchors.target_precursor,
            (anchors.source_precursor - anchors.source_mzs) / 500,
            anchors.shifted,
            np.full(len(anchors.mzs), energy_ev / 60),
        )
    )


class AdductPeakRouting(FrozenModel):
    """Fit-only retained and shifted peak probabilities with conditional target amplitudes."""

    source_adduct: str
    means: tuple[float, ...]
    scales: tuple[float, ...]
    occurrence: tuple[float, ...]
    amplitude: tuple[float, ...]
    include_shift: bool = True

    @classmethod
    def from_fit(
        cls, source: str, features: np.ndarray, root: np.ndarray, *, include_shift: bool = True
    ) -> "AdductPeakRouting":
        positive = root > 0
        if not positive.any() or positive.all():
            raise ValueError("routing requires both matched and unmatched physical anchors")
        means = features.mean(axis=0)
        scales = features.std(axis=0)
        scales[scales == 0] = 1
        z = np.column_stack(((features - means) / scales, np.ones(len(features))))
        regularize = np.ones(z.shape[1])
        regularize[-1] = 0

        def loss_and_gradient(coefficients):
            raw = z @ coefficients
            penalty = regularize * coefficients
            loss = np.sum(np.logaddexp(0, raw) - positive * raw) + 0.5 * (coefficients @ penalty)
            return float(loss), z.T @ (expit(raw) - positive) + penalty

        fit = minimize(loss_and_gradient, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True)
        if not fit.success:
            raise ValueError(f"the fixed logistic routing head did not converge: {fit.message}")
        active = z[positive]
        amp = np.linalg.solve(active.T @ active + np.diag(regularize), active.T @ root[positive])
        return cls(
            source_adduct=source,
            means=tuple(means),
            scales=tuple(scales),
            occurrence=tuple(fit.x),
            amplitude=tuple(amp),
            include_shift=include_shift,
        )

    @classmethod
    def load(cls, path: Path) -> "AdductPeakRouting":
        return cls.model_validate_json(path.read_text())

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.model_dump(exclude_defaults=True), indent=2) + "\n")

    def predict(
        self, mzs: np.ndarray, intensities: np.ndarray, precursor_mz: float, source_adduct: str, energy_ev: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Emit accurate masses and linear intensities from one raw source spectrum."""
        if source_adduct != self.source_adduct:
            raise ValueError("the routing head is for a different source adduct")
        source = clean_spectrum(mzs, intensities, precursor_mz, source_adduct)
        anchors = anchors_for(source, include_shift=self.include_shift)
        features = routing_features(anchors, energy_ev)
        z = np.column_stack(((features - np.asarray(self.means)) / np.asarray(self.scales), np.ones(len(features))))
        root = expit(z @ np.asarray(self.occurrence)) * np.maximum(0, z @ np.asarray(self.amplitude))
        return emitted_spectrum(anchors.mzs, root)
