import unittest
import numpy as np
from scipy import sparse
from ml.preprocessing.data import ROOT
from ml.preprocessing.feature_pipeline import META
from ml.training.config import default_params, estimator_factory, registries
from ml.training.runner import fit_evaluate


def _synthetic_row(i: int, split: str, text: str, label: str, group: str | None = None) -> dict:
    return {
        **dict.fromkeys(META, 0),
        "entity_id": f"E{i}",
        "post_id": f"P{i}",
        "split_group_id": group or f"G{i}",
        "split": split,
        "text_basic": text,
        "text_clean": text,
        "label": label,
    }


class RandomForestAdapterTests(unittest.TestCase):
    def test_registry_and_default_config(self):
        _, models, _ = registries(ROOT)
        factory = estimator_factory("random_forest", models)
        params = default_params(ROOT, "random_forest")
        estimator = factory(params, 42)
        self.assertEqual(estimator.random_state, 42)
        self.assertEqual(estimator.n_estimators, params["n_estimators"])

    def test_sparse_binary_and_multiclass_fit_predict_proba(self):
        from ml.models.random_forest import MODEL_ID, build_estimator, summarize_forest

        self.assertEqual(MODEL_ID, "random_forest")
        X_bin = sparse.csr_matrix(
            [
                [1.0, 0.0, 0.2],
                [0.9, 0.0, 0.1],
                [0.8, 0.0, 0.0],
                [0.0, 1.0, 0.3],
                [0.0, 0.8, 0.2],
                [0.0, 0.9, 0.1],
            ]
        )
        y_bin = np.asarray(["0", "0", "0", "1", "1", "1"])
        clf = build_estimator({"n_estimators": 20, "max_depth": 5, "class_weight": "balanced", "n_jobs": 1}, 42)
        clf.fit(X_bin, y_bin)
        preds = clf.predict(X_bin)
        proba = clf.predict_proba(X_bin)
        self.assertEqual(list(clf.classes_), ["0", "1"])
        self.assertEqual(preds.tolist(), ["0", "0", "0", "1", "1", "1"])
        self.assertEqual(proba.shape, (6, 2))
        self.assertTrue(np.allclose(proba.sum(axis=1), 1.0))

        summary = summarize_forest(clf, feature_names=["w_a", "w_b", "w_c"], top_k=2)
        self.assertEqual(summary["n_estimators"], 20)
        self.assertGreaterEqual(summary["max_depth"], 1)
        self.assertEqual(summary["n_features_in"], 3)
        self.assertLessEqual(len(summary["top_importances"]), 2)

        X_multi = sparse.csr_matrix(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.8, 0.1, 0.0],
                [0.0, 0.9, 0.1],
                [0.1, 0.0, 0.9],
            ]
        )
        y_multi = np.asarray(["study", "events", "other", "study", "events", "other"])
        multi_clf = build_estimator({"n_estimators": 15, "criterion": "entropy", "n_jobs": 1}, 42)
        multi_clf.fit(X_multi, y_multi)
        self.assertEqual(set(multi_clf.classes_), {"study", "events", "other"})
        self.assertEqual(multi_clf.predict_proba(X_multi).shape, (6, 3))

    def test_deterministic_seed(self):
        from ml.models.random_forest import build_estimator

        rng = np.random.default_rng(7)
        X = sparse.csr_matrix(rng.random((30, 12)))
        y = np.asarray(["0" if i % 2 == 0 else "1" for i in range(30)])
        est_a = build_estimator({"n_estimators": 25, "max_depth": 5, "n_jobs": 1}, 42).fit(X, y)
        est_b = build_estimator({"n_estimators": 25, "max_depth": 5, "n_jobs": 1}, 42).fit(X, y)
        self.assertTrue(np.allclose(est_a.predict_proba(X), est_b.predict_proba(X)))

    def test_invalid_params_rejected(self):
        from ml.models.random_forest import build_estimator

        with self.assertRaises(ValueError):
            build_estimator({"unknown_param": 1}, 42)
        with self.assertRaises(ValueError):
            build_estimator({"n_estimators": 0}, 42)
        with self.assertRaises(ValueError):
            build_estimator({"max_depth": 0}, 42)
        with self.assertRaises(ValueError):
            build_estimator({"min_samples_leaf": 0}, 42)
        with self.assertRaises(ValueError):
            build_estimator({"class_weight": "invalid"}, 42)

    def test_shared_runner_fit_evaluate_integration(self):
        _, models, _ = registries(ROOT)
        factory = estimator_factory("random_forest", models)
        params = {**default_params(ROOT, "random_forest"), "n_estimators": 20, "n_jobs": 1}
        fit_rows = [
            _synthetic_row(1, "train", "mua ban quang cao lien he", "1"),
            _synthetic_row(2, "train", "quang cao ban hang gia re", "1"),
            _synthetic_row(3, "train", "hoi lich thi cuoi ky mon toan", "0"),
            _synthetic_row(4, "train", "xin tai lieu on tap hoc phan", "0"),
        ]
        held_rows = [
            _synthetic_row(5, "validation", "quang cao ban hang", "1"),
            _synthetic_row(6, "validation", "lich thi hoc phan", "0"),
        ]
        _, estimator, metrics, predictions = fit_evaluate(
            factory,
            params,
            42,
            {"labels": ["0", "1"]},
            fit_rows,
            held_rows,
            feature_id="tfidf_word",
            variant="basic",
            context=False,
            score_type=models["random_forest"]["score_type"],
        )
        self.assertEqual(metrics["evaluation_count"], 2)
        self.assertEqual(len(predictions), 2)
        self.assertIsNotNone(metrics["roc_auc"])
        self.assertEqual(len(estimator.estimators_), 20)


if __name__ == "__main__":
    unittest.main()
