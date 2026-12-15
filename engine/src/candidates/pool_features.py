
from collections.abc import Sequence

import numpy as np

from src.candidates.datamodels import LIBRARY_CONFIDENCE, PooledCandidate

FEATURE_NAMES = (
    # The spectral library's score, its square (so a strong match can count for more than twice a half match), and
    # whether the candidate has one at all.
    "library_score",
    "library_score_squared",
    "has_library_score",
    # A strong match of the candidate's own spectra (a library score of 0.8 or more), and how far above 0.8 it is: a
    # weighted sum can't otherwise say "a strong match settles it, a weak one says little".
    "library_confident",
    "library_excess",
    # The best library score among the pool's other candidates: a strong match elsewhere speaks against this one.
    "best_other_library_score",
    # 1 / the candidate's rank by library score among the pool's candidates that have one; 0 without one.
    "library_reciprocal_rank",
    "analog_score",
    "fingerprint_score",
    # Both at once: the analogs and the predicted fingerprint agree on the candidate.
    "analog_times_fingerprint",
    # Each score against the pool's other candidates: its distance from the pool's mean in spreads, and 1 / its rank.
    "analog_standardized",
    "fingerprint_standardized",
    "analog_reciprocal_rank",
    "fingerprint_reciprocal_rank",
    # The absolute median precursor error, in tens of ppm.
    "mass_error",
)


def pool_features(pool: Sequence[PooledCandidate]) -> np.ndarray:
    """One row of `FEATURE_NAMES` for each candidate of `pool`. A score a generator didn't give counts as 0.

    Example: in a pool of three with analog evidences 0.2, 0.4 and 0.6, the third has `analog_standardized` 1.22 and
    `analog_reciprocal_rank` 1; the first -1.22 and 1/3.
    """
    library = np.array([candidate.library_score or 0.0 for candidate in pool])
    analog = np.array([candidate.analog_score or 0.0 for candidate in pool])
    fingerprint = np.array([candidate.fingerprint_score or 0.0 for candidate in pool])
    mass_error = np.array([abs(candidate.mass_error_ppm) for candidate in pool]) / 10.0
    return np.column_stack(
        [
            library,
            library**2,
            (library > 0).astype(float),
            (library >= LIBRARY_CONFIDENCE).astype(float),
            np.maximum(library - LIBRARY_CONFIDENCE, 0.0),
            _best_other(library),
            np.where(library > 0, _reciprocal_ranks(library), 0.0),
            analog,
            fingerprint,
            analog * fingerprint,
            _standardized(analog),
            _standardized(fingerprint),
            _reciprocal_ranks(analog),
            _reciprocal_ranks(fingerprint),
            mass_error,
        ]
    ).reshape(len(pool), len(FEATURE_NAMES))


def _standardized(values: np.ndarray) -> np.ndarray:
    spread = values.std() if len(values) else 0.0
    return (values - values.mean()) / spread if spread > 0 else np.zeros(len(values))


def _reciprocal_ranks(values: np.ndarray) -> np.ndarray:
    """1 / the rank of each value among the pool's, the largest first; equal values share the better rank."""
    if len(values) == 0:
        return values
    ranks = np.array([1 + np.sum(values > value) for value in values], dtype=float)
    return 1.0 / ranks


def _best_other(values: np.ndarray) -> np.ndarray:
    """For each candidate, the largest value among the others; 0 in a pool of one."""
    if len(values) < 2:
        return np.zeros(len(values))
    order = np.argsort(values)
    largest, second = values[order[-1]], values[order[-2]]
    best_other = np.full(len(values), largest)
    best_other[order[-1]] = second
    return best_other
