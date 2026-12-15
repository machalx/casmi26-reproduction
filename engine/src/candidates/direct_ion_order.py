"""Small conditional ranker for a fixed set of submitted B candidates."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import rankdata

ONE = ("one_whole", "one_cosine", "one_leg", "one_consensus", "one_delta")
NEURAL = (*ONE, "two_whole", "two_cosine", "two_leg", "two_consensus", "two_delta", "fp_score", "fp_delta")
FORWARD = ("forward_direct", "forward_idf", "forward_contrast")
ARCHIVED = (
    "fragment_explanation",
    "selector_score",
    "fingerprint_separation_score",
    "judge_contrast",
    "library_score",
    "analog_score",
    "tower_score",
)
SOURCE = ("from_pubchem", "from_writer", "from_edits", "from_database", "pubchem_rte", "pubchem_forward")
RICH = (*NEURAL, *FORWARD, *ARCHIVED)
PRIMARY = ("one", "neural", "forward", "all")
FOLLOWUP = ("source", "cheap", "cheap_forward")
FAMILIES = {
    "one": ONE,
    "neural": NEURAL,
    "forward": FORWARD,
    "all": RICH,
    "source": (*RICH, *SOURCE),
    "cheap": ARCHIVED,
    "cheap_forward": (*ARCHIVED, *FORWARD),
    "cheap_source": (*ARCHIVED, *SOURCE[:4]),
}
FEATURES = FAMILIES["source"]


def order_features(columns, names):
    """Within-list scores and midranks. Missing values are neutral and constant columns vanish."""
    columns = np.asarray(columns, dtype=float)
    built = []
    for j in range(len(names)):
        v = columns[:, j]
        valid = np.isfinite(v)
        z = np.zeros(len(v))
        rank = z.copy()
        if valid.sum() > 1 and v[valid].std() > 1e-10:
            subset = v[valid]
            z[valid] = np.clip((subset - subset.mean()) / subset.std(), -4, 4)
            r = -np.log(rankdata(-subset, method="average"))
            rank[valid] = r - r.mean()
        built.extend((z, rank))
    return np.column_stack(built)


def family_columns(family):
    return [2 * FEATURES.index(name) + j for name in FAMILIES[family] for j in (0, 1)]


def positions(scores, depth):
    depth = min(depth, len(scores))
    return np.r_[np.argsort(-scores[:depth], kind="stable"), np.arange(depth, len(scores))]


def fit_conditional(x, eligible, target, prior, penalty, query_weights=None):
    """Fit one query-weighted softmax. Ineligible pairs and unseen positives contribute no gradient."""
    use = eligible[np.arange(len(target)), target.clip(min=0)] & (target >= 0)
    x, prior, eligible, target = x[use], prior[use], eligible[use], target[use]
    if not len(x):
        raise ValueError("no eligible known answers in the training partition")
    yt = x[np.arange(len(x)), target]
    weights = None if query_weights is None else np.asarray(query_weights)[use]
    if weights is not None and (np.sum(weights) <= 0 or np.any(weights < 0)):
        raise ValueError("invalid fitting query weights")

    def objective(w):
        scores = prior + x @ w
        scores = np.where(eligible, scores, -np.inf)
        norm = logsumexp(scores, axis=1)
        p = np.exp(scores - norm[:, None])
        value = np.average(norm - scores[np.arange(len(x)), target], weights=weights) + 0.5 * penalty * (w @ w)
        gradient = np.average((p[:, :, None] * x).sum(axis=1) - yt, axis=0, weights=weights) + penalty * w
        return value, gradient

    fit = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B", options={"maxiter": 160})
    if not fit.success:
        raise ValueError(f"conditional ordering fit failed: {fit.message}")
    return fit.x
