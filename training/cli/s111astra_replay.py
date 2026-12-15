"""CASMI s111astra replay."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


DEV = (0, 1, 2)
KEY = ["split", "molecule_id"]


def fit(features, target):
    """L2 logistic fit, mean log-loss, standardized inside each training fold."""
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 0.01)
    x = np.column_stack((np.ones(len(features)), (features - mean) / scale))

    def objective(w):
        z = x @ w
        loss = (np.logaddexp(0, z) - target * z).mean() + 0.025 * (w[1:] @ w[1:])
        gradient = x.T @ (expit(z) - target) / len(z)
        gradient[1:] += 0.05 * w[1:]
        return loss, gradient

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS")
    if not result.success:
        raise ValueError(result.message)
    w = result.x
    w[1:] /= scale
    w[0] -= mean @ w[1:]
    return tuple(w.tolist())


def rr(keys, truth):
    return 1.0 / (keys.index(truth) + 1) if truth in keys else 0.0
