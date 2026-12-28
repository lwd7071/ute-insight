"""Train-only imbalance policies; sparse input stays sparse."""
from collections import Counter
import numpy as np
from .data import require

POLICIES = ("none", "balanced_sample_weight", "capped_random_oversample")
SUPPORTED = {"naive_bayes": {"none", "balanced_sample_weight"}, "knn": {"none", "capped_random_oversample"}}


def training_adjustment(X, y, policy, seed):
    """Return train matrix/labels, fit kwargs, source indices, aggregate diagnostics.

    The held-out partition is deliberately not an argument. The caller must fit
    vectorizers before invoking this function; duplicates must not change IDF.
    """
    require(policy in POLICIES, "Unknown imbalance policy")
    y = np.asarray(y)
    require(len(y) == X.shape[0] and len(y) > 0, "Invalid training matrix/labels")
    counts = Counter(y.tolist())
    indices = np.arange(len(y))
    fit_kwargs = {}
    if policy == "balanced_sample_weight":
        weights = {c: len(y) / (len(counts) * n) for c, n in counts.items()}
        fit_kwargs["sample_weight"] = np.array([weights[c] for c in y])
    elif policy == "capped_random_oversample":
        rng = np.random.default_rng(seed)
        largest = max(counts.values())
        extra = []
        for c, count in sorted(counts.items()):
            target = min(largest, 3 * count)
            if target > count:
                extra.extend(rng.choice(np.flatnonzero(y == c), size=target-count, replace=True).tolist())
        indices = np.concatenate([indices, np.asarray(extra, dtype=int)])
    adjusted_y = y[indices]
    weights = fit_kwargs.get("sample_weight", np.ones(len(adjusted_y)))
    details = {"policy": policy, "original_train_count": len(y), "effective_train_count": len(adjusted_y), "original_class_counts": dict(counts), "effective_class_counts": dict(Counter(adjusted_y.tolist())), "effective_class_weight_sums": {c: float(weights[adjusted_y == c].sum()) for c in counts}}
    return X[indices], adjusted_y, fit_kwargs, indices, details
