
import numpy as np


def softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """The softmax of `scores` over `temperature`; a NaN score has no share, and when all are NaN they share alike."""
    finite = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=-np.inf) / temperature
    if not len(finite):
        return np.zeros(0)
    top = np.max(finite)
    weights = np.exp(finite - top) if np.isfinite(top) else np.ones(len(finite))
    return weights / weights.sum()
