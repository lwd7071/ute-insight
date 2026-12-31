"""Owner B: L2-regularized Logistic Regression for sparse text features."""
from math import isfinite
from sklearn.linear_model import LogisticRegression

MODEL_ID = "logistic_regression"
_DEFAULTS = {"C": 1.0, "class_weight": None, "max_iter": 2000, "tol": 1e-4,
             "solver": "lbfgs", "l1_ratio": 0.0}


def build_estimator(params: dict, seed: int) -> LogisticRegression:
    """Create an unfitted classifier. Feature fitting/data loading stay in the runner."""
    if not isinstance(params, dict):
        raise ValueError("params must be a dict")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    unknown = set(params) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"Unsupported Logistic Regression parameters: {sorted(unknown)}")
    cfg = _DEFAULTS | params
    for key in ("C", "tol"):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if isinstance(cfg["max_iter"], bool) or not isinstance(cfg["max_iter"], int) or cfg["max_iter"] <= 0:
        raise ValueError("max_iter must be a positive integer")
    weights = cfg["class_weight"]
    if weights is not None and weights != "balanced":
        if not isinstance(weights, dict) or any(
            not isinstance(label, str) or isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or value <= 0 for label, value in weights.items()
        ):
            raise ValueError("class_weight must be None, 'balanced' or a positive string-label weight map")
    if cfg["solver"] != "lbfgs" or cfg["l1_ratio"] != 0.0:
        raise ValueError("Owner-B baseline uses lbfgs with L2 regularization (l1_ratio=0)")
    return LogisticRegression(**cfg, random_state=seed)
