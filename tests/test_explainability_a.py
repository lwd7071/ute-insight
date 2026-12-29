"""Synthetic tests for explanation mathematics and locked Validation error analysis."""
import json
import unittest

import numpy as np
from scipy import sparse
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier

from ml.inference.error_analysis_a import compare_errors, reconcile_predictions, summarize_errors
from ml.inference.explain import explain_prediction, feature_blocks
from ml.training.features import SparseFeatures


class ExplanationTests(unittest.TestCase):
    def test_nb_sparse_margin_reconstruction_and_zero_features(self):
        rows = [{"split": "train", "text_basic": t, "post_text_basic": p} for t, p in
                [("private apple red", "post fruit"), ("apple green", "post fruit"), ("private stone grey", "post rock"), ("stone grey", "post rock")]]
        tr = SparseFeatures("tfidf_hybrid", context=True).fit(rows)
        x = tr.transform(rows)
        estimator = MultinomialNB(alpha=.5).fit(x, ["a", "a", "b", "b"])
        bundle = {"model_id": "naive_bayes", "features": tr, "estimator": estimator}
        self.assertEqual([b[0] for b in feature_blocks(tr)], ["input_word", "input_char", "post_context_word", "post_context_char"])
        for matrix in (x[0], sparse.csr_matrix((1, x.shape[1]))):
            predicted = estimator.predict(matrix)[0]
            result = explain_prediction(bundle, matrix, predicted)
            expected = result["prior_log_odds"] + sum(b["log_odds_contribution"] for b in result["block_contributions"])
            self.assertAlmostEqual(result["log_odds_margin"], expected)
            displayed = sum(b["log_odds_contribution"] for key in ("supporting_features", "opposing_features") for b in result[key])
            self.assertAlmostEqual(result["log_odds_margin"], result["prior_log_odds"] + displayed + result["other_feature_contribution"])
            self.assertAlmostEqual(result["class_probabilities"][predicted], estimator.predict_proba(matrix)[0, list(estimator.classes_).index(predicted)])
            self.assertNotIn("private", json.dumps(result, allow_nan=False))
            self.assertEqual(result["active_feature_count"], matrix.nnz)

    def test_knn_uniform_distance_zero_and_duplicate_effective_samples(self):
        # Two coincident fit samples can occur after train-only oversampling.
        x = sparse.csr_matrix([[1., 0.], [1., 0.], [0., 1.], [0., 2.]])
        for weights in ("uniform", "distance"):
            estimator = KNeighborsClassifier(n_neighbors=3, weights=weights, metric="euclidean", algorithm="brute").fit(x, ["a", "a", "b", "b"])
            bundle = {"model_id": "knn", "estimator": estimator}
            for query in (x[0], sparse.csr_matrix([[.8, .2]])):
                label = estimator.predict(query)[0]
                result = explain_prediction(bundle, query, label)
                np.testing.assert_allclose(list(result["class_vote_shares"].values()), estimator.predict_proba(query)[0])
                self.assertAlmostEqual(sum(n["vote_share"] for n in result["neighbors"]), 1.)
                self.assertEqual(len(result["neighbors"]), 3)
                self.assertFalse(result["unique_original_rows_guaranteed"])
                self.assertEqual(set(result["neighbors"][0]), {"rank", "label", "distance", "vote_share"})
                if weights == "distance" and query is not None and result["neighbors"][0]["distance"] == 0:
                    self.assertTrue(all(n["vote_share"] == 0 for n in result["neighbors"] if n["distance"] > 0))

    def test_invalid_batch_and_unsupported_model(self):
        with self.assertRaises(ValueError):
            explain_prediction({}, sparse.csr_matrix((2, 3)), "a")
        self.assertIsNone(explain_prediction({"model_id": "svm"}, sparse.csr_matrix((1, 3)), "a"))


class ErrorAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.held = [{"entity_id": "a", "post_id": "p", "label": "0", "split": "validation"}, {"entity_id": "b", "post_id": "q", "label": "1", "split": "validation"}]
        self.saved = [{"entity_id": r["entity_id"], "post_id": r["post_id"], "true_label": r["label"], "predicted_label": "0", "split": "validation"} for r in self.held]

    def test_validation_reconciliation_and_order(self):
        self.assertEqual(reconcile_predictions(self.saved[::-1], self.held, ["0", "1"]), self.held[::-1])

    def test_reject_nonvalidation_wrong_id_duplicate_parent_label(self):
        for key, value in (("split", "test"), ("entity_id", "unknown"), ("entity_id", "b"), ("post_id", "wrong"), ("true_label", "1"), ("predicted_label", "unknown")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                reconcile_predictions([{**self.saved[0], key: value}, self.saved[1]], self.held, ["0", "1"])
        with self.assertRaises(ValueError):
            reconcile_predictions(self.saved, [{**self.held[0], "split": "train"}, self.held[1]], ["0", "1"])
        with self.assertRaises(ValueError):
            reconcile_predictions(self.saved[:1], self.held, ["0", "1"])

    def test_aggregate_errors_slices_zero_support_and_pairing(self):
        result = summarize_errors(["0", "1", "2"], ["0", "1", "1"], ["0", "0", "1"], [.7, .9, .6], {"signal": ["low", "normal", "normal"]}, {"margin": [1., 2., 3.]})
        self.assertEqual(result["overall"]["errors"], 1)
        self.assertIsNone(result["per_true_class"]["2"]["error_rate"])
        self.assertEqual(result["confusion_errors"], [{"true_label": "1", "predicted_label": "0", "count": 1}])
        self.assertEqual(result["incorrect"]["mean_margin"], 2.)
        self.assertEqual(result["slices"]["signal"]["normal"]["support"], 2)
        paired = compare_errors({"a": False, "b": True, "c": True}, {"a": True, "b": False, "c": True})
        self.assertEqual(paired, {"support": 3, "both_correct": 0, "nb_only_correct": 1, "knn_only_correct": 1, "both_wrong": 1})
        with self.assertRaises(ValueError):
            compare_errors({"a": True}, {"b": True})


if __name__ == "__main__":
    unittest.main()
