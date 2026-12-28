"""Owner-A adapter tests, including sparse input and no held-out data access."""
import unittest
import numpy as np
from scipy import sparse
from sklearn.base import clone
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError
from ml.preprocessing.data import ROOT
from ml.training.config import registries, estimator_factory, default_params
from ml.models.naive_bayes import build_estimator as build_nb
from ml.models.knn import build_estimator as build_knn


class OwnerAdapterTests(unittest.TestCase):
    def setUp(self):
        self.X = sparse.csr_matrix([[3, 0], [2, 0], [4, 0], [0, 3], [0, 2], [0, 4]], dtype=float)
        self.y = np.array(["0", "0", "0", "1", "1", "1"])
        self.query = sparse.csr_matrix([[4, 0], [0, 4]], dtype=float)

    def test_factories_registered_and_unfitted(self):
        _, models, _ = registries()
        for model_id in ("naive_bayes", "knn"):
            params = default_params(ROOT, model_id)
            estimator = estimator_factory(model_id, models)(params, 42)
            with self.assertRaises(NotFittedError):
                check_is_fitted(estimator)
            self.assertEqual(clone(estimator).get_params(), estimator.get_params())
            estimator.fit(self.X, self.y)
            np.testing.assert_array_equal(estimator.classes_, ["0", "1"])
            np.testing.assert_allclose(estimator.predict_proba(self.query).sum(axis=1), 1)

    def test_nb_sparse_predictions_and_prior_counts(self):
        model = build_nb({"alpha": 1.0, "fit_prior": True}, 42).fit(self.X, self.y)
        np.testing.assert_array_equal(model.predict(self.query), ["0", "1"])
        np.testing.assert_array_equal(model.class_count_, [3, 3])
        np.testing.assert_array_equal(model.feature_count_, [[9, 0], [0, 9]])

    def test_nb_rejects_negative_features(self):
        with self.assertRaises(ValueError):
            build_nb({}, 42).fit(sparse.csr_matrix([[-1, 0], [0, 1]]), ["0", "1"])

    def test_knn_sparse_predictions_two_metrics(self):
        for metric in ("cosine", "euclidean"):
            for weights in ("uniform", "distance"):
                model = build_knn({"n_neighbors": 3, "metric": metric, "weights": weights}, 42).fit(self.X, self.y)
                np.testing.assert_array_equal(model.predict(self.query), ["0", "1"])
                self.assertTrue(sparse.issparse(model._fit_X))
                self.assertEqual(model.n_samples_fit_, 6)
                np.testing.assert_allclose(model.predict_proba(self.query).sum(axis=1), 1)

    def test_knn_k_guard(self):
        with self.assertRaisesRegex(ValueError, "exceeds fit sample count"):
            build_knn({"n_neighbors": 7}, 42).fit(self.X, self.y)

    def test_invalid_params_rejected(self):
        with self.assertRaises(ValueError):
            build_nb({"unknown": 1}, 42)
        with self.assertRaises(ValueError):
            build_knn({"metric": "mahalanobis"}, 42)
        with self.assertRaises(ValueError):
            build_knn({"algorithm": "kd_tree"}, 42)


if __name__ == "__main__":
    unittest.main()
