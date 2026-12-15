
import numpy as np

from src.common.datamodels import FrozenModel
from src.spectra.datamodels import Spectrum


class SameMeasurementRule(FrozenModel):
    """When a spectrum is the same measurement as another of its structure and adduct."""

    # The largest difference of the two precursor m/z, in Da.
    precursor_tolerance: float = 0.01
    # The largest m/z difference of two paired peaks, in Da.
    peak_tolerance: float = 0.01
    # The smallest cosine of the paired peaks.
    minimum_cosine: float = 0.99


def peak_agreement(
    query_mzs: np.ndarray,
    query_intensities: np.ndarray,
    reference_mzs: np.ndarray,
    reference_intensities: np.ndarray,
    tolerance: float,
) -> tuple[float, float]:
    """The cosine of two peak lists and the share of the query's peaks found in the reference. Each query peak is
    paired with the nearest reference peak within `tolerance`; a reference peak paired twice counts once, with its
    larger product. Two empty lists agree in nothing: (0.0, 0.0)."""
    if query_mzs.size == 0 or reference_mzs.size == 0:
        return 0.0, 0.0
    order = np.argsort(reference_mzs, kind="stable")
    sorted_mzs, sorted_intensities = reference_mzs[order], reference_intensities[order]
    position = np.searchsorted(sorted_mzs, query_mzs)
    left = np.clip(position - 1, 0, sorted_mzs.size - 1)
    right = np.clip(position, 0, sorted_mzs.size - 1)
    left_distance = np.abs(sorted_mzs[left] - query_mzs)
    right_distance = np.abs(sorted_mzs[right] - query_mzs)
    nearest = np.where(right_distance < left_distance, right, left)
    found = np.minimum(left_distance, right_distance) <= tolerance
    query_norm, reference_norm = np.linalg.norm(query_intensities), np.linalg.norm(sorted_intensities)
    if query_norm == 0 or reference_norm == 0:
        return 0.0, float(found.mean())
    products = np.zeros(sorted_mzs.size)
    np.maximum.at(
        products,
        nearest[found],
        query_intensities[found] / query_norm * sorted_intensities[nearest[found]] / reference_norm,
    )
    return min(float(products.sum()), 1.0), float(found.mean())


class MirrorCopyRule(FrozenModel):

    # The largest m/z difference of two paired peaks, in Da.
    peak_tolerance: float = 0.01
    # The largest difference of two paired peaks' heights, each a share of its spectrum's base peak.
    intensity_tolerance: float = 0.02
    # Peaks under this share of their base peak need no counterpart: libraries drop weak peaks differently.
    intensity_floor: float = 0.02
    # The fewest strong peaks (at the floor or above) each spectrum must have to be called a copy.
    minimum_strong_peaks: int = 2


def mirror_copy(first: Spectrum, second: Spectrum, rule: MirrorCopyRule) -> bool:
    """Whether `first` and `second` are one scan deposited twice, by `rule`."""
    if min(strong_peak_count(first, rule), strong_peak_count(second, rule)) < rule.minimum_strong_peaks:
        return False
    return _counterparts_agree(first, second, rule) and _counterparts_agree(second, first, rule)


def strong_peak_count(spectrum: Spectrum, rule: MirrorCopyRule) -> int:
    """How many peaks of `spectrum` reach `rule.intensity_floor` of its base peak: the peaks a mirror must repeat."""
    heights = _heights(spectrum)
    return int((heights >= rule.intensity_floor).sum()) if heights.size else 0


def _heights(spectrum: Spectrum) -> np.ndarray:
    intensities = np.nan_to_num(np.asarray(spectrum.intensities, dtype=np.float64), nan=0.0)
    top = intensities.max() if intensities.size else 0.0
    return intensities / top if top > 0 else np.zeros_like(intensities)


def _counterparts_agree(first: Spectrum, second: Spectrum, rule: MirrorCopyRule) -> bool:
    """Every peak of `first` at or above the floor has a counterpart in `second` of a height within the tolerance."""
    first_heights, second_heights = _heights(first), _heights(second)
    strong = first_heights >= rule.intensity_floor
    if not strong.any():
        return False
    first_mzs = np.asarray(first.mzs, dtype=np.float64)[strong]
    first_heights = first_heights[strong]
    if second_heights.size == 0:
        return False
    order = np.argsort(second.mzs, kind="stable")
    sorted_mzs, sorted_heights = np.asarray(second.mzs, dtype=np.float64)[order], second_heights[order]
    position = np.searchsorted(sorted_mzs, first_mzs)
    left = np.clip(position - 1, 0, sorted_mzs.size - 1)
    right = np.clip(position, 0, sorted_mzs.size - 1)
    left_distance = np.abs(sorted_mzs[left] - first_mzs)
    right_distance = np.abs(sorted_mzs[right] - first_mzs)
    nearest = np.where(right_distance < left_distance, right, left)
    found = np.minimum(left_distance, right_distance) <= rule.peak_tolerance
    counterpart = np.where(found, sorted_heights[nearest], 0.0)
    return bool(np.all(np.abs(counterpart - first_heights) <= rule.intensity_tolerance))
