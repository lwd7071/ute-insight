"""Random Forest adapter owned by Member C (Trần Lê Thái)."""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight

MODEL_ID = "random_forest"


class StringSafeRandomForestClassifier(RandomForestClassifier):
    """RandomForestClassifier subclass avoiding sklearn 1.9.1 class_weight='balanced' bug on numeric string labels."""

    def fit(self, X, y, sample_weight=None):
        if self.class_weight == "balanced":
            balanced_weights = compute_sample_weight("balanced", y)
            if sample_weight is not None:
                balanced_weights = balanced_weights * np.asarray(sample_weight, dtype=float)
            original = self.class_weight
            self.class_weight = None
            try:
                return super().fit(X, y, sample_weight=balanced_weights)
            finally:
                self.class_weight = original
        return super().fit(X, y, sample_weight=sample_weight)

_ALLOWED_PARAMS = frozenset(
    {
        "n_estimators",
        "criterion",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "max_features",
        "bootstrap",
        "max_samples",
        "class_weight",
        "ccp_alpha",
        "n_jobs",
    }
)
_VALID_CRITERIA = frozenset({"gini", "entropy", "log_loss"})
_VALID_CLASS_WEIGHT_STRS = frozenset({"balanced", "balanced_subsample"})


def build_estimator(params: dict[str, Any], seed: int) -> RandomForestClassifier:
    """Return an unfitted sklearn RandomForestClassifier; never accesses dataset files."""
    if not isinstance(params, dict):
        raise ValueError("params must be a dict")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an int")

    unknown = sorted(set(params) - _ALLOWED_PARAMS)
    if unknown:
        raise ValueError(f"Unsupported RandomForest parameters: {', '.join(unknown)}")

    validated = _validate_params(params)
    return StringSafeRandomForestClassifier(**validated, random_state=seed)


def _validate_params(params: dict[str, Any]) -> dict[str, Any]:
    validated = dict(params)

    n_estimators = validated.get("n_estimators")
    if n_estimators is not None and (isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators <= 0):
        raise ValueError("n_estimators must be a positive int")

    criterion = validated.get("criterion")
    if criterion is not None and criterion not in _VALID_CRITERIA:
        raise ValueError(f"Invalid criterion: {criterion!r}")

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
    if (
        class_weight is not None
        and class_weight not in _VALID_CLASS_WEIGHT_STRS
        and not isinstance(class_weight, (dict, list))
    ):
        raise ValueError("class_weight must be None, 'balanced', 'balanced_subsample', dict, or list")

    return validated


def summarize_forest(
    estimator: RandomForestClassifier,
    feature_names: list[str] | None = None,
    top_k: int = 15,
) -> dict[str, Any]:
    """Extract forest structure statistics and top Gini/entropy importances after fitting."""
    if not hasattr(estimator, "estimators_"):
        raise ValueError("Estimator must be fitted before summarizing")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")

    depths = [int(tree.get_depth()) for tree in estimator.estimators_]
    leaves = [int(tree.get_n_leaves()) for tree in estimator.estimators_]
    nodes = [int(tree.tree_.node_count) for tree in estimator.estimators_]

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
        "n_estimators": int(len(estimator.estimators_)),
        "mean_depth": float(np.mean(depths)),
        "max_depth": int(np.max(depths)),
        "mean_leaves": float(np.mean(leaves)),
        "mean_nodes": float(np.mean(nodes)),
        "n_features_in": int(estimator.n_features_in_),
        "nonzero_importance_count": int(len(nonzero_indices)),
        "top_importances": top_features,
    }
