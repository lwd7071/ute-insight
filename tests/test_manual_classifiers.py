"""Synthetic unit tests for the independent educational implementations."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from ml.training.manual_classifiers import (
    ManualBernoulliNB, ManualKNN, ManualLogisticRegression, ManualLinearSVM,
    ManualDecisionTree, ManualRandomForest, best_split,
)


def toy(k=3):
    rng = np.random.default_rng(42)
    y = np.repeat(np.arange(k), 18).astype(str)
    X = .02 * rng.random((len(y), k + 2))
    X[np.arange(len(y)), np.arange(len(y)) // 18] += 1.
    return X, y


def test_bernoulli_matches_library_and_uses_absence():
    X = csr_matrix([[1, 0, 0], [2, 1, 0], [0, 1, 1], [0, 0, 2]])
    y = np.array(["a", "a", "b", "b"])
    Q = csr_matrix([[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 1, 1]])
    actual = ManualBernoulliNB().fit(X, y).predict(Q)
    expected = BernoulliNB(alpha=1., fit_prior=False).fit(X, y).predict(Q)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[1:3], ["a", "b"])


def test_knn_matches_library_and_handles_duplicate_zero_distance():
    X, y = toy()
    X = csr_matrix(X)
    Q = X[[4, 19, 35, 39]]
    actual = ManualKNN(7).fit(X, y).predict(Q)
    expected = KNeighborsClassifier(n_neighbors=7, metric="cosine", weights="distance").fit(X, y).predict(Q)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, y[[4, 19, 35, 39]])


@pytest.mark.parametrize("k", [2, 3])
def test_gradient_models_match_simple_separable_classes(k):
    X, y = toy(k)
    X = csr_matrix(X)
    pairs = [
        (ManualLogisticRegression(), LogisticRegression(C=4., class_weight="balanced")),
        (ManualLinearSVM(), LinearSVC(C=1., class_weight="balanced", dual=False)),
    ]
    for manual, reference in pairs:
        actual = manual.fit(X, y).predict(X)
        expected = reference.fit(X, y).predict(X)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual, y)


def test_gini_best_threshold_and_leaf_distribution():
    values = np.array([[0.], [.1], [.7], [1.]])
    one_hot = np.eye(2)[[0, 0, 1, 1]]
    _, feature, threshold = best_split(values, one_hot, np.array([0]), 1, one_hot.sum(0))
    assert feature == 0 and np.isclose(threshold, .4)
    labels = np.array(["a", "a", "b", "b"])
    tree = ManualDecisionTree(max_depth=2, min_samples_leaf=1).fit(values, labels)
    np.testing.assert_array_equal(tree.predict(values), labels)
    np.testing.assert_allclose(tree.predict_proba(values).sum(1), 1.)


def test_forest_is_reproducible_and_averages_probabilities():
    X, y = toy()
    f1 = ManualRandomForest(n_estimators=5).fit(X, y)
    f2 = ManualRandomForest(n_estimators=5).fit(X, y)
    p = f1.predict_proba(X)
    np.testing.assert_allclose(p, sum(t.predict_proba(X) for t in f1.trees_) / 5)
    np.testing.assert_allclose(p, f2.predict_proba(X))
    np.testing.assert_allclose(p.sum(1), 1.)
    assert np.mean(f1.predict(X) == y) > .9
