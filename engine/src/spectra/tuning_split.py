
import numpy as np


def tuning_structures(structure_codes: np.ndarray, share: float, seed: int) -> np.ndarray:
    """A random `share` of the distinct structures in `structure_codes`: never trained on, and used to tell when to
    stop and to compare networks.

    The same codes, share and seed give the same structures. Two networks trained on the same spectra then set the
    same structures aside, and neither has seen the other's.
    """
    structures = np.unique(structure_codes)
    return np.random.default_rng(seed).choice(structures, size=round(len(structures) * share), replace=False)
