from contextlib import contextmanager
from uuid import uuid4
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch
import joblib
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from ml.preprocessing.data import ROOT
from ml.preprocessing.feature_pipeline import META
from ml.training.config import registries, estimator_factory
from ml.training.data import LockedDataset
from ml.training.features import SparseFeatures
from ml.training.runner import evaluate_scores, fit_evaluate, run
from ml.evaluation.metrics import classification_metrics


@contextmanager
def workspace_temp(parent):
    parent = parent.resolve()
    path = parent / ("training-test-" + uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        if path.resolve().parent == parent:
            shutil.rmtree(path)


def row(i, split, text, label, group=None):
    return {**dict.fromkeys(META, 0), "entity_id": str(i), "post_id": str(i), "split_group_id": group or str(i), "split": split, "text_basic": text, "text_clean": text, "label": label}


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.fit = [row(1, "train", "class alpha", "0"), row(2, "train", "class beta", "1")]
        self.held = [row(3, "validation", "alpha holdoutsentinel", "0"), row(4, "validation", "beta holdoutsentinel", "1")]
        self.task = {"labels": ["0", "1"]}

    def test_registries(self):
        tasks, models, protocol = registries()
        self.assertEqual((len(tasks), len(models)), (6, 6))
        self.assertEqual(tasks["post_spam"]["labels"], ["0", "1"])
        self.assertFalse(protocol["test"]["enabled"])

    def train(self, held=None, fit=None):
        return fit_evaluate(lambda p, s: MultinomialNB(**p), {}, 42, self.task, fit or self.fit, held or self.held, feature_id="tfidf_word", variant="basic", context=False, score_type="probability_uncalibrated")

    def test_smoke_and_vocabulary(self):
        transformer, model, metrics, predictions = self.train()
        self.assertNotIn("holdoutsentinel", transformer.blocks[0][1].vocabulary_)
        self.assertEqual(metrics["evaluation_count"], 2)
        self.assertEqual(metrics["macro_f1"], 1)
        self.assertEqual(len(predictions), 2)
        self.assertIsNotNone(metrics["roc_auc"])

    def test_fit_guard(self):
        with self.assertRaises(ValueError):
            SparseFeatures().fit(self.held)
        with self.assertRaises(ValueError):
            self.train(fit=[*self.fit, self.held[0]])

    def test_overlap_and_test_guard(self):
        with self.assertRaises(ValueError):
            self.train(held=[{**self.held[0], "split_group_id": "1"}, self.held[1]])
        with self.assertRaises(ValueError):
            self.train(held=[{**self.held[0], "split": "test"}, self.held[1]])
        with self.assertRaises(ValueError):
            run("knn", "post_spam", mode="test")

    def test_context_vocabulary_and_sparse(self):
        fit = [{**r, "post_text_basic": "parent known", "post_text_clean": "parent known"} for r in self.fit]
        held = [{**r, "post_text_basic": "parent secretword", "post_text_clean": "parent secretword"} for r in self.held]
        trans = SparseFeatures("tfidf_meta", "basic", True).fit(fit)
        for _, vec in trans.blocks:
            if vec.analyzer == "word":
                self.assertNotIn("secretword", vec.vocabulary_)
        self.assertEqual(trans.transform(held).shape[1], trans.transform(fit).shape[1])

    def test_svm_margin_score_orientation(self):
        X = np.array([[1, 0], [0, 1]])
        model = LinearSVC(random_state=42).fit(X, ["0", "1"])
        labels = model.predict(X)
        scores, positive = evaluate_scores(model, X, labels, "decision_score")
        self.assertTrue(all(score >= 0 for score in scores))
        self.assertLess(positive[0], positive[1])

    def test_fixed_labels_and_missing_support(self):
        m = classification_metrics(["0"], ["0"], ["0", "1"])
        self.assertEqual(m["confusion_matrix"], [[1, 0], [0, 0]])
        self.assertIsNone(m["per_class"]["1"]["recall"])
        self.assertIsNone(m["roc_auc"])

    def test_missing_adapter(self):
        # Patch import to simulate an unimplemented owner regardless of later additions.
        _, models, _ = registries()
        with patch("ml.training.config.import_module", side_effect=ModuleNotFoundError(name="ml.models.knn")):
            with self.assertRaisesRegex(RuntimeError, "owner A"):
                estimator_factory("knn", models)


@unittest.skipUnless((ROOT / "data/processed/posts_processed.csv").exists() and (ROOT / "data/processed/comments_processed.csv").exists(), "local dataset not prepared")
class LocalIntegrationTests(unittest.TestCase):
    def test_all_tasks_partitions(self):
        tasks, _, protocol = registries()
        dataset = LockedDataset(dataset_version=protocol["dataset_version"])
        self.assertTrue(all(r["split"] != "test" for r in dataset.rows.values()))
        for task_id, task in tasks.items():
            fit, held, _ = dataset.partitions(task_id, task)
            expected = (667, 141) if task["entity"] == "post" else (2300, 475)
            self.assertEqual((len(fit), len(held)), expected)
            ids = []
            for fold in range(3):
                _, fold_held, dictionary = dataset.partitions(task_id, task, fold=fold, context=task_id == "comment_role")
                ids.extend(r["entity_id"] for r in fold_held)
                self.assertNotIn("mik", dictionary["safe_mappings"])
                if task_id == "comment_role":
                    self.assertTrue(all("post_text_basic" in r and "topic" not in r for r in fold_held))
            self.assertEqual(sorted(ids), sorted(r["entity_id"] for r in fit))

    def test_cli_runner_artifacts_and_cv_smoke(self):
        # A temporary sklearn NB fixture tests runner plumbing, not an owner model result.
        temp_root = ROOT / "artifacts"; temp_root.mkdir(exist_ok=True)
        with workspace_temp(temp_root) as tmp, patch("ml.training.runner.estimator_factory", return_value=lambda params, seed: MultinomialNB(**params)):
            out, meta = run("naive_bayes", "post_spam", params={}, output_root=Path(tmp))
            self.assertIsNone(meta["metrics"]["test"])
            self.assertEqual(meta["metrics"]["validation"]["evaluation_count"], 141)
            pipeline = joblib.load(out / "pipeline.joblib")
            self.assertEqual(pipeline["task_id"], "post_spam")
            self.assertTrue((out / "predictions.csv").exists())
            out, meta = run("naive_bayes", "comment_role", mode="cv", params={}, variant="teencode", context=True, output_root=Path(tmp))
            self.assertIsNone(meta["metrics"]["validation"])
            self.assertEqual(len(meta["metrics"]["cv"]["folds"]), 3)
            self.assertFalse((out / "pipeline.joblib").exists())


if __name__ == "__main__":
    unittest.main()
