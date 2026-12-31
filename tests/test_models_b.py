"""B01/B02 synthetic tests: sparse, binary/multiclass, deterministic, score semantics."""
import numpy as np
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
from ml.preprocessing.data import ROOT
from ml.training.config import registries, estimator_factory, default_params
from ml.training.runner import evaluate_scores

MODELS = ("logistic_regression", "svm")


@pytest.mark.parametrize("model_id", MODELS)
def test_unfitted_clone_and_binary(model_id):
    _, models, _ = registries()
    factory = estimator_factory(model_id, models)
    params = default_params(ROOT, model_id)
    est = factory(params, 42)
    assert clone(est).get_params() == est.get_params()
    with pytest.raises(NotFittedError):
        check_is_fitted(est)
    X = sparse.csr_matrix([[3, 0], [2, 0], [4, 0], [0, 3], [0, 2], [0, 4]], dtype=float)
    y = np.array(["0", "0", "0", "1", "1", "1"])
    q = sparse.csr_matrix([[4, 0], [0, 4]], dtype=float)
    est.fit(X, y)
    pred = est.predict(q)
    np.testing.assert_array_equal(pred, ["0", "1"])
    np.testing.assert_array_equal(factory(params, 42).fit(X, y).predict(q), pred)
    assert est.coef_.shape == (1, 2)
    assert est.intercept_.shape == (1,)
    scores, positive = evaluate_scores(est, q, pred, models[model_id]["score_type"])
    assert len(scores) == 2 and positive[0] < positive[1]
    if model_id == "logistic_regression":
        np.testing.assert_allclose(est.predict_proba(q).sum(axis=1), 1)
        assert all(0 <= s <= 1 for s in scores)
    else:
        assert est.decision_function(q).shape == (2,)
        assert not hasattr(est, "predict_proba")
        assert all(s >= 0 for s in scores)


@pytest.mark.parametrize("model_id", MODELS)
def test_multiclass(model_id):
    _, models, _ = registries()
    est = estimator_factory(model_id, models)({}, 42)
    X = sparse.csr_matrix(np.repeat(np.eye(3) * 5, 4, axis=0))
    y = np.repeat(["academic", "events", "other"], 4)
    q = sparse.csr_matrix(np.eye(3) * 5)
    est.fit(X, y)
    pred = est.predict(q)
    np.testing.assert_array_equal(pred, ["academic", "events", "other"])
    assert est.coef_.shape == (3, 3)
    scores, positive = evaluate_scores(est, q, pred, models[model_id]["score_type"])
    assert len(scores) == 3 and np.isfinite(scores).all() and positive is None
    if model_id == "svm":
        assert est.decision_function(q).shape == (3, 3)
    else:
        np.testing.assert_allclose(est.predict_proba(q).sum(axis=1), 1)


@pytest.mark.parametrize("model_id", MODELS)
@pytest.mark.parametrize("bad", [{"unknown": 1}, {"C": 0}, {"C": float("nan")},
                                {"max_iter": True}, {"class_weight": "invalid"}])
def test_invalid_params(model_id, bad):
    _, models, _ = registries()
    with pytest.raises(ValueError):
        estimator_factory(model_id, models)(bad, 42)


@pytest.mark.parametrize("model_id", MODELS)
def test_balanced_is_supported(model_id):
    _, models, _ = registries()
    est = estimator_factory(model_id, models)({"class_weight": "balanced"}, 42)
    X = sparse.csr_matrix([[2, 0], [3, 0], [4, 0], [0, 3]], dtype=float)
    est.fit(X, ["a", "a", "a", "b"])
    assert est.predict(sparse.csr_matrix([[0, 3]]))[0] == "b"
