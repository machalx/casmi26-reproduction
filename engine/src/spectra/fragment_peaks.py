
from collections.abc import Sequence

import numpy as np

# How far below the precursor a peak must lie to count as a fragment, in Da.
PRECURSOR_MARGIN = 2.0

FULL_WEIGHT_PEAKS = 5


def fragment_peak_count(precursor_mz: float, mzs: Sequence[float] | np.ndarray) -> int:
    """The peaks of `mzs` at least `PRECURSOR_MARGIN` below `precursor_mz`."""
    return int((np.asarray(mzs, dtype=float) <= precursor_mz - PRECURSOR_MARGIN).sum())


def peak_weights(fragment_peaks: Sequence[int], full_weight_peaks: int | None = FULL_WEIGHT_PEAKS) -> np.ndarray:
    """Each spectrum's weight in a molecule's weighted mean, from the spectra's fragment peaks n_s: min(n_s,
    `full_weight_peaks`) over their sum, or n_s over their sum when `full_weight_peaks` is None. When no spectrum has a
    fragment peak, every spectrum weighs alike (the plain mean).

    Example: (0, 2, 12) gives (0, 2/7, 5/7) at 5 and (0, 2/14, 12/14) at None; (7, 12) gives (1/2, 1/2) at 5."""
    counts = np.asarray(fragment_peaks, dtype=np.float64)
    if full_weight_peaks is not None:
        counts = np.minimum(counts, full_weight_peaks)
    if counts.sum() <= 0:
        counts = np.ones(len(counts))
    return counts / counts.sum()


def weight_shift(fragment_peaks: Sequence[int], full_weight_peaks: int | None = FULL_WEIGHT_PEAKS) -> float:
    """How far the peak weight is from the plain mean on a molecule: half the summed absolute difference of the two
    weightings (the share of the molecule's whole weight that moves between spectra), 0 for an untouched molecule and
    under 1. A molecule is touched when it is over 0: it has two or more spectra whose min(n_s, `full_weight_peaks`)
    differ.

    Example at 5: (12, 7) gives 0; (4, 30, 40) gives 0.048 (weights 4/14, 5/14, 5/14 against a third each); (0, 30)
    gives 0.5 (the first spectrum's half goes to the second)."""
    if len(fragment_peaks) == 0:
        return 0.0
    weights = peak_weights(fragment_peaks, full_weight_peaks)
    return float(0.5 * np.abs(weights - 1.0 / len(weights)).sum())
