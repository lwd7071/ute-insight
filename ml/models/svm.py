"""Owner B: Linear SVM (LinearSVC), with decision margins, not probabilities."""
from math import isfinite
from sklearn.svm import LinearSVC

MODEL_ID = "svm"
_DEFAULTS = {"C": 1.0, "class_weight": None, "max_iter": 5000, "tol": 1e-4,
             "dual": "auto", "penalty": "l2", "loss": "squared_hinge"}


def build_estimator(params: dict, seed: int) -> LinearSVC:
    """Construct an unfitted linear SVM; the shared runner provides CSR input."""
    if not isinstance(params, dict):
        raise ValueError("params must be a dict")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    unknown = set(params) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"Unsupported Linear SVM parameters: {sorted(unknown)}")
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
    if not (isinstance(cfg["dual"], bool) or cfg["dual"] == "auto"):
        raise ValueError("dual must be auto or a boolean")
    if cfg["penalty"] != "l2" or cfg["loss"] != "squared_hinge":
        raise ValueError("Owner-B baseline uses L2 penalty and squared hinge loss")
    return LinearSVC(**cfg, random_state=seed)
