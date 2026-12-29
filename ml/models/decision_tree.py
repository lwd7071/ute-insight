"""Decision Tree adapter owned by Member C (Trần Lê Thái)."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.tree import DecisionTreeClassifier

MODEL_ID = "decision_tree"

_ALLOWED_PARAMS = frozenset(
    {
        "criterion",
        "splitter",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
        "class_weight",
        "ccp_alpha",
    }
)
_VALID_CRITERIA = frozenset({"gini", "entropy", "log_loss"})
_VALID_SPLITTERS = frozenset({"best", "random"})


def build_estimator(params: dict[str, Any], seed: int) -> DecisionTreeClassifier:
    """Return an unfitted sklearn DecisionTreeClassifier; never accesses dataset files."""
    if not isinstance(params, dict):
        raise ValueError("params must be a dict")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")

    unknown = sorted(set(params) - _ALLOWED_PARAMS)
    if unknown:
        raise ValueError(f"Unsupported DecisionTree parameters: {', '.join(unknown)}")

    validated = _validate_params(params)
    return DecisionTreeClassifier(**validated, random_state=seed)


def _validate_params(params: dict[str, Any]) -> dict[str, Any]:
    validated = dict(params)

    criterion = validated.get("criterion")
    if criterion is not None and criterion not in _VALID_CRITERIA:
        raise ValueError(f"Invalid criterion: {criterion!r}")

    splitter = validated.get("splitter")
    if splitter is not None and splitter not in _VALID_SPLITTERS:
        raise ValueError(f"Invalid splitter: {splitter!r}")

    max_depth = validated.get("max_depth")
    if max_depth is not None and (isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth <= 0):
        raise ValueError("max_depth must be a positive int or None")

    min_samples_split = validated.get("min_samples_split")
    if min_samples_split is not None:
        if isinstance(min_samples_split, bool):
            raise ValueError("min_samples_split cannot be bool")
        if isinstance(min_samples_split, int) and min_samples_split < 2:
            raise ValueError("min_samples_split int must be >= 2")
        if isinstance(min_samples_split, float) and not (0.0 < min_samples_split <= 1.0):
            raise ValueError("min_samples_split float must be in (0.0, 1.0]")

    min_samples_leaf = validated.get("min_samples_leaf")
    if min_samples_leaf is not None:
        if isinstance(min_samples_leaf, bool):
            raise ValueError("min_samples_leaf cannot be bool")
        if isinstance(min_samples_leaf, int) and min_samples_leaf < 1:
            raise ValueError("min_samples_leaf int must be >= 1")
        if isinstance(min_samples_leaf, float) and not (0.0 < min_samples_leaf <= 0.5):
            raise ValueError("min_samples_leaf float must be in (0.0, 0.5]")

    ccp_alpha = validated.get("ccp_alpha")
    if ccp_alpha is not None and (isinstance(ccp_alpha, bool) or not isinstance(ccp_alpha, (int, float)) or ccp_alpha < 0):
        raise ValueError("ccp_alpha must be >= 0")

    class_weight = validated.get("class_weight")
    if class_weight is not None and class_weight != "balanced" and not isinstance(class_weight, dict):
        raise ValueError("class_weight must be None, 'balanced', or a dict")

    return validated


def summarize_tree(
    estimator: DecisionTreeClassifier,
    feature_names: list[str] | None = None,
    top_k: int = 15,
) -> dict[str, Any]:
    """Extract tree structure statistics and top Gini/entropy importances after fitting."""
    if not hasattr(estimator, "tree_"):
        raise ValueError("Estimator must be fitted before summarizing")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")

    importances = np.asarray(estimator.feature_importances_, dtype=float)
    nonzero_indices = np.flatnonzero(importances > 0)
    ordered = nonzero_indices[np.argsort(importances[nonzero_indices])[::-1]][:top_k]

    top_features = []
    for idx in ordered:
        entry: dict[str, Any] = {
            "feature_index": int(idx),
            "importance": float(importances[idx]),
        }
        if feature_names is not None and idx < len(feature_names):
            entry["feature_name"] = feature_names[int(idx)]
        top_features.append(entry)

    return {
        "depth": int(estimator.get_depth()),
        "n_leaves": int(estimator.get_n_leaves()),
        "node_count": int(estimator.tree_.node_count),
        "n_features_in": int(estimator.n_features_in_),
        "nonzero_importance_count": int(len(nonzero_indices)),
        "top_importances": top_features,
    }
