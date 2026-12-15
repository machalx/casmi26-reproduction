
import numpy as np

from src.fingerprint.datamodels import FingerprintSimilarity


def fingerprint_similarities(
    probabilities: np.ndarray, candidate_bits: np.ndarray, similarity: FingerprintSimilarity
) -> np.ndarray:
    """The similarity of the predicted `probabilities` (one for each bit) to each row of `candidate_bits` (0 or 1).

    Tanimoto with probabilities for bits: predicted [0.9, 0.8, 0.1] against bits [1, 1, 0] share 1.7 of
    1.8 + 2 - 1.7 = 2.1, so 0.81; against [1, 0, 1] they share 1.0 of 2.8, so 0.36.
    """
    bits = candidate_bits.astype(np.float64)
    shared = bits @ probabilities
    if similarity == FingerprintSimilarity.COSINE:
        norms = np.linalg.norm(bits, axis=1) * np.linalg.norm(probabilities)
        return np.divide(shared, norms, out=np.zeros_like(shared), where=norms > 0)
    either = bits.sum(axis=1) + probabilities.sum() - shared
    return np.divide(shared, either, out=np.zeros_like(shared), where=either > 0)
