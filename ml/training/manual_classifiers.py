"""Independent classifier implementations for the V6 paired teaching benchmark.

Only general numerical primitives (NumPy/SciPy) are used in fit/predict.
Feature extraction, performance metrics and sklearn reference arms live in
manual_benchmark.py, not here.
"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


def class_weights(y, n_classes, balanced):
    if not balanced:
        return np.ones(n_classes)
    counts = np.bincount(y, minlength=n_classes)
    if np.any(counts == 0):
        raise ValueError("Training must contain every class")
    return len(y) / (n_classes * counts)


class ManualBernoulliNB:
    """Count feature presence by class, Laplace smooth, and use log posteriors."""

    def __init__(self, alpha=1.0, fit_prior=False):
        self.alpha, self.fit_prior = alpha, fit_prior

    def fit(self, X, y):
        self.classes_, labels = np.unique(y, return_inverse=True)
        binary = sparse.csr_matrix(X).copy()
        binary.data[:] = binary.data > 0
        binary.eliminate_zeros()
        counts = np.bincount(labels)
        present = np.asarray([np.asarray(binary[labels == c].sum(axis=0)).ravel()
                              for c in range(len(counts))])
        probability = (present + self.alpha) / (counts[:, None] + 2 * self.alpha)
        absent = np.log1p(-probability)
        prior = counts / counts.sum() if self.fit_prior else np.full(len(counts), 1 / len(counts))
        self.intercept_ = absent.sum(axis=1) + np.log(prior)
        self.coef_ = np.log(probability) - absent
        return self

    def joint_log_likelihood(self, X):
        binary = sparse.csr_matrix(X).copy()
        binary.data[:] = binary.data > 0
        return binary @ self.coef_.T + self.intercept_

    def predict_proba(self, X):
        score = self.joint_log_likelihood(X)
        return np.exp(score - logsumexp(score, axis=1, keepdims=True))

    def predict(self, X):
        return self.classes_[self.joint_log_likelihood(X).argmax(axis=1)]


def unit_rows(X):
    X = sparse.csr_matrix(X, dtype=np.float64)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    return X.multiply(np.divide(1., norms, out=np.zeros_like(norms), where=norms > 0)[:, None]).tocsr()


class ManualKNN:
    """Compute cosine distances and weighted neighbor votes directly."""

    def __init__(self, n_neighbors=7, weights="distance"):
        self.k, self.weights = n_neighbors, weights

    def fit(self, X, y):
        self.X_ = unit_rows(X)
        self.classes_, self.y_ = np.unique(y, return_inverse=True)
        if len(self.y_) < self.k:
            raise ValueError("Not enough neighbors")
        return self

    def vote_weights(self, X):
        X = unit_rows(X)
        blocks = []
        for offset in range(0, X.shape[0], 64):
            distances = np.clip(1. - (X[offset:offset + 64] @ self.X_.T).toarray(), 0., 2.)
            # Stable sorting makes exact distance ties deterministic by training order.
            index = np.argsort(distances, axis=1, kind="stable")[:, :self.k]
            distances = np.take_along_axis(distances, index, axis=1)
            if self.weights == "distance":
                zero = distances <= 1e-12
                weights = np.divide(1.0, distances, out=np.zeros_like(distances), where=~zero)
                weights[zero.any(axis=1)] = zero[zero.any(axis=1)]
            else:
                weights = np.ones_like(distances)
            votes = np.zeros((len(index), len(self.classes_)))
            np.add.at(votes, (np.arange(len(index))[:, None], self.y_[index]), weights)
            blocks.append(votes)
        return np.vstack(blocks)

    def predict_proba(self, X):
        votes = self.vote_weights(X)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.vote_weights(X).argmax(axis=1)]


class ManualLogisticRegression:
    """Own logistic/softmax objective and analytical gradient, numerical L-BFGS."""

    def __init__(self, C=4., balanced=True, max_iter=300, tol=1e-7):
        self.C, self.balanced, self.max_iter, self.tol = C, balanced, max_iter, tol

    def fit(self, X, y):
        self.classes_, y = np.unique(y, return_inverse=True)
        n, d = X.shape
        k = len(self.classes_)
        weights = class_weights(y, k, self.balanced)[y]
        total = weights.sum()
        if k == 2:
            def objective(v):
                w, b = v[:-1], v[-1]
                score = X @ w + b
                loss = weights @ (np.logaddexp(0, score) - y * score)
                error = weights * (expit(score) - y)
                gradient = np.r_[X.T @ error + w / self.C, error.sum()]
                return (loss + .5 * np.dot(w, w) / self.C) / total, gradient / total
            size = d + 1
        else:
            def objective(v):
                W = v.reshape(d + 1, k)
                w, b = W[:-1], W[-1]
                score = X @ w + b
                log_norm = logsumexp(score, axis=1)
                loss = weights @ (log_norm - score[np.arange(n), y])
                error = np.exp(score - log_norm[:, None])
                error[np.arange(n), y] -= 1.
                error *= weights[:, None]
                gradient = np.vstack((X.T @ error + w / self.C, error.sum(axis=0)))
                return (loss + .5 * np.sum(w * w) / self.C) / total, gradient.ravel() / total
            size = (d + 1) * k
        result = minimize(objective, np.zeros(size), jac=True, method="L-BFGS-B",
                          options={"maxiter": self.max_iter, "gtol": self.tol, "ftol": 1e-12})
        self.n_iter_ = int(result.nit)
        self.converged_ = bool(result.success)
        self.weight_ = result.x.reshape(d + 1, -1)
        return self

    def decision_function(self, X):
        scores = X @ self.weight_[:-1] + self.weight_[-1]
        return scores[:, 0] if len(self.classes_) == 2 else scores

    def predict_proba(self, X):
        scores = self.decision_function(X)
        if len(self.classes_) == 2:
            positive = expit(scores)
            return np.column_stack((1 - positive, positive))
        return np.exp(scores - logsumexp(scores, axis=1, keepdims=True))

    def predict(self, X):
        scores = self.decision_function(X)
        indices = (scores > 0).astype(int) if len(self.classes_) == 2 else scores.argmax(1)
        return self.classes_[indices]


class ManualLinearSVM:
    """Linear one-vs-rest, squared hinge loss, own objective and gradient."""

    def __init__(self, C=1., balanced=True, max_iter=300, tol=1e-7):
        self.C, self.balanced, self.max_iter, self.tol = C, balanced, max_iter, tol

    def fit(self, X, y):
        self.classes_, y = np.unique(y, return_inverse=True)
        n, d = X.shape
        k = len(self.classes_)
        weights = class_weights(y, k, self.balanced)[y]
        total = weights.sum()
        models = []
        self.n_iter_, self.converged_ = [], []
        for c in ([1] if k == 2 else range(k)):
            target = np.where(y == c, 1., -1.)
            def objective(v):
                score = X @ v[:-1] + v[-1]
                margin = np.maximum(0., 1. - target * score)
                loss = .5 * np.dot(v, v) + self.C * np.dot(weights, margin * margin)
                error = -2. * self.C * weights * target * margin
                gradient = v + np.r_[X.T @ error, error.sum()]
                return loss / total, gradient / total
            result = minimize(objective, np.zeros(d + 1), jac=True, method="L-BFGS-B",
                              options={"maxiter": self.max_iter,"gtol": self.tol,"ftol": 1e-12})
            models.append(result.x)
            self.n_iter_.append(int(result.nit))
            self.converged_.append(bool(result.success))
        self.weight_ = np.column_stack(models)
        return self

    def decision_function(self, X):
        scores = X @ self.weight_[:-1] + self.weight_[-1]
        return scores[:, 0] if len(self.classes_) == 2 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        indices = (scores > 0).astype(int) if len(self.classes_) == 2 else scores.argmax(1)
        return self.classes_[indices]


@dataclass
class Node:
    proba: np.ndarray
    feature: int = -1
    threshold: float = 0.
    left: "Node | None" = None
    right: "Node | None" = None


def best_split(X, Y, candidate_features, min_leaf, total):
    """Sorted candidate thresholds, cumulative weighted class counts, Gini gain."""
    n = X.shape[0]
    best = (-np.inf, -1, 0.)
    for start in range(0, len(candidate_features), 32):
        features = candidate_features[start:start + 32]
        values = X[:, features]
        order = np.argsort(values, axis=0, kind="stable")
        sorted_x = np.take_along_axis(values, order, axis=0)
        left = np.cumsum(Y[order], axis=0)[:-1]
        right = total[None, None, :] - left
        lw, rw = left.sum(axis=2), right.sum(axis=2)
        # Minimizing weighted child impurity equals maximizing this score.
        quality = (np.sum(left * left, axis=2) / np.maximum(lw, 1e-15)
                   + np.sum(right * right, axis=2) / np.maximum(rw, 1e-15))
        valid = sorted_x[:-1] < sorted_x[1:]
        valid[:min_leaf - 1] = False
        valid[n - min_leaf:] = False
        quality[~valid] = -np.inf
        row, col = np.unravel_index(quality.argmax(), quality.shape)
        gain = float(quality[row, col])
        if gain > best[0]:
            threshold = float((sorted_x[row, col] + sorted_x[row + 1, col]) * .5)
            best = gain, int(features[col]), threshold
    return best


class ManualDecisionTree:
    """Classification CART: Gini, recursive splitting, leaf distributions."""

    def __init__(self, max_depth=12, min_samples_leaf=3, max_features=None,
                 balanced=True, random_state=42):
        self.max_depth, self.min_leaf = max_depth, min_samples_leaf
        self.max_features, self.balanced, self.random_state = max_features, balanced, random_state

    def fit(self, X, y, sample_weight=None, classes=None):
        X = np.asarray(X, dtype=np.float32)
        self.classes_ = np.unique(y) if classes is None else np.asarray(classes)
        y = np.searchsorted(self.classes_, y)
        k = len(self.classes_)
        weight = class_weights(y, k, self.balanced)[y] if sample_weight is None else sample_weight
        Y = np.eye(k)[y] * weight[:, None]
        rng = np.random.default_rng(self.random_state)
        d = X.shape[1]
        candidates = d if self.max_features is None else max(1, int(np.sqrt(d)))
        def grow(X, Y, depth):
            n = len(X)
            total = Y.sum(axis=0)
            node = Node(total / total.sum())
            if depth >= self.max_depth or n < 2 * self.min_leaf or np.count_nonzero(total) == 1:
                return node
            features = rng.permutation(d)
            # If the random subset has no valid split, inspect more features.
            split = best_split(X, Y, features[:candidates], self.min_leaf, total)
            if split[1] == -1 and candidates < d:
                split = best_split(X, Y, features[candidates:], self.min_leaf, total)
            score, feature, threshold = split
            if feature < 0 or score <= np.dot(total, total) / total.sum() + 1e-10:
                return node
            left = X[:, feature] <= threshold
            node.feature, node.threshold = feature, threshold
            node.left = grow(X[left], Y[left], depth + 1)
            node.right = grow(X[~left], Y[~left], depth + 1)
            return node
        self.root_ = grow(X, Y, 0)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        result = np.empty((len(X), len(self.classes_)))
        def descend(node, indices):
            if not len(indices):
                return
            if node.feature < 0:
                result[indices] = node.proba
                return
            left = X[indices, node.feature] <= node.threshold
            descend(node.left, indices[left])
            descend(node.right, indices[~left])
        descend(self.root_, np.arange(len(X)))
        return result

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class ManualRandomForest:
    """Bootstrap CART ensemble with sqrt feature sampling and averaged probabilities."""

    def __init__(self, n_estimators=20, max_depth=12, min_samples_leaf=3, random_state=42):
        self.n_estimators, self.max_depth, self.min_leaf = n_estimators, max_depth, min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        self.classes_, index = np.unique(y, return_inverse=True)
        weight = class_weights(index, len(self.classes_), True)[index]
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(self.n_estimators):
            ids = rng.integers(len(X), size=len(X))
            tree = ManualDecisionTree(self.max_depth, self.min_leaf, max_features="sqrt",
                                      random_state=int(rng.integers(2**31)))
            tree.fit(X[ids], y[ids], sample_weight=weight[ids], classes=self.classes_)
            self.trees_.append(tree)
        return self

    def predict_proba(self, X):
        return sum(tree.predict_proba(X) for tree in self.trees_) / len(self.trees_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
