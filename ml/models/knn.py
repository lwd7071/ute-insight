"""Owner A: sparse-compatible K-nearest neighbors classification."""
from numbers import Integral
from sklearn.neighbors import KNeighborsClassifier

MODEL_ID = "knn"


class GuardedKNeighborsClassifier(KNeighborsClassifier):
    """Reject impossible K at fit time rather than on held-out prediction."""

    def fit(self, X, y):
        n_samples = X.shape[0] if hasattr(X, "shape") else len(X)
        if isinstance(self.n_neighbors, Integral) and self.n_neighbors > n_samples:
            raise ValueError(f"n_neighbors={self.n_neighbors} exceeds fit sample count={n_samples}")
        return super().fit(X, y)


def build_estimator(params: dict, seed: int):
    """Return an unfitted brute-force KNN; no data access or dense conversion."""
    unknown = set(params) - {"n_neighbors", "weights", "metric", "algorithm", "n_jobs"}
    if unknown:
        raise ValueError(f"Unsupported KNN parameters: {sorted(unknown)}")
    config = {"n_neighbors": 5, "weights": "uniform", "metric": "cosine", "algorithm": "brute", "n_jobs": 1} | params
    if config["algorithm"] != "brute" or config["metric"] not in {"cosine", "euclidean"}:
        raise ValueError("KNN requires sparse-compatible brute force and cosine/euclidean distance")
    if config["weights"] not in {"uniform", "distance"}:
        raise ValueError("KNN weights must be uniform or distance")
    return GuardedKNeighborsClassifier(**config)
