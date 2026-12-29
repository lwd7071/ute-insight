"""Isolated synthetic registry fixtures; never modify project artifacts or Test."""
import copy
import json
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from ml.inference import InferenceCore, InferenceError
from ml.inference.core import MAX_TEXT_CHARS, agreement, prepare_row
from ml.preprocessing.data import ROOT, digest, write_json
from ml.preprocessing.text import load_dictionary
from ml.registry import ModelRegistry, RegistryError
from ml.training.config import registries
from ml.training.features import SparseFeatures


class WorkspaceTemp:
    """Use the workspace's normal inherited ACL rather than tempfile's private ACL."""
    def __init__(self):
        self.root = (ROOT / "artifacts").resolve()
        self.root.mkdir(exist_ok=True)
        if not self.root.is_relative_to(ROOT.resolve()):
            raise RuntimeError("Test fixture root must remain in the workspace")
        self.name = self.root / ("registry-test-" + uuid4().hex)
        self.name.mkdir()

    def cleanup(self):
        target = self.name.resolve()
        if target.parent != self.root or not target.name.startswith("registry-test-") or target != self.name:
            raise RuntimeError("Unsafe fixture cleanup target")
        if target.exists():
            shutil.rmtree(target)


class RegistryInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = WorkspaceTemp()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.fixture = Path(cls.temp.name) / "fixture"
        shutil.copytree(ROOT / "configs", cls.fixture / "configs")
        split = cls.fixture / "data/splits/split_manifest.csv"
        split.parent.mkdir(parents=True)
        split.write_text("synthetic fixture only\n", encoding="utf-8")
        cv = split.with_name("cv_manifest.csv")
        cv.write_text("synthetic CV fixture only\n", encoding="utf-8")
        tasks, models, protocol = registries(cls.fixture)
        cls.dictionary = load_dictionary(cls.fixture / "configs/teencode.json")
        cls.provenance = {"dataset_version": protocol["dataset_version"], "split_version": digest(split), "cv_version": digest(cv), "dictionary_sha256": digest(cls.fixture / "configs/teencode.json"), "preprocessing_config_sha256": digest(cls.fixture / "configs/preprocessing.yaml"), "preprocess_version": "1.0.0", "dictionary_version": cls.dictionary["dictionary_version"], "raw_sha256": {"synthetic": "b" * 64}, "processed_sha256": {"synthetic": "c" * 64}}
        estimators = {"naive_bayes": MultinomialNB, "knn": lambda: KNeighborsClassifier(n_neighbors=1, algorithm="brute"), "logistic_regression": LogisticRegression, "svm": LinearSVC, "decision_tree": lambda: DecisionTreeClassifier(random_state=42), "random_forest": lambda: RandomForestClassifier(n_estimators=3, random_state=42)}

        def make_run(model, task, run, context=False, macro=.5, teencode=False):
            tr = SparseFeatures("tfidf_meta", "teencode" if teencode else "basic", context)
            labels = tasks[task]["labels"]
            bundle = {"model_id": model, "task_id": task, "labels": labels, "score_type": models[model]["score_type"], "dictionary": cls.dictionary, "features": tr}
            rows = [{**prepare_row(f"synthetic demo {label} {j} ko 40k!", bundle, post_text="synthetic post context" if context else None), "split": "train"} for label in labels for j in range(2)]
            tr.fit(rows)
            x = tr.transform(rows)
            estimator = estimators[model]().fit(x, [label for label in labels for _ in range(2)])
            bundle["estimator"] = estimator
            path = cls.fixture / "artifacts/models" / model / task / run
            path.mkdir(parents=True)
            joblib.dump(bundle, path / "pipeline.joblib", compress=3)
            metrics = {"validation": {"macro_f1": macro, "feature_dimension": x.shape[1]}, "test": None, "cv": None}
            m = {**cls.provenance, "schema_version": 1, "run_id": run, "model_id": model, "task_id": task, "owner": models[model]["owner"], "status": "completed", "mode": "validation", "model_version": "fixture", "feature_id": "tfidf_meta", "feature_version": digest(cls.fixture / "configs/features.yaml"), "teencode_enabled": teencode, "context_required": context, "hyperparameters": {}, "imbalance_policy": "none", "labels": labels, "score_type": models[model]["score_type"], "metrics": metrics, "artifact_path": "pipeline.joblib", "artifact_sha256": digest(path / "pipeline.joblib"), "environment": {"sklearn": sklearn.__version__}}
            write_json(path / "metadata.json", m); write_json(path / "metrics.json", metrics)
            return {"model_id": model, "task_id": task, "run_id": run, "artifact_sha256": m["artifact_sha256"], "feature_id": m["feature_id"], "variant": tr.variant, "context": context, "params": {}, "imbalance": "none", "validation_macro_f1": macro, "fallback_validation_run_id": None, "test": None}

        selected = [make_run(m, "post_spam", f"{m}-spam", macro=.9 if m == "svm" else .5) for m in models]
        make_run("knn", "comment_role", "knn-fallback", macro=.6)
        primary = make_run("knn", "comment_role", "knn-context", context=True, macro=.7, teencode=True)
        primary["fallback_validation_run_id"] = "knn-fallback"
        selected += [primary, make_run("naive_bayes", "comment_role", "nb-context", context=True)]
        cls.selection = {**cls.provenance, "status": "provisional_pending_team_freeze", "test_enabled": False, "configurations": selected}
        write_json(cls.fixture / "reports/models_fixture/provisional_config_fixture.json", cls.selection)

    def setUp(self):
        self.case = WorkspaceTemp()
        self.addCleanup(self.case.cleanup)
        self.root = Path(self.case.name) / "project"
        shutil.copytree(self.fixture, self.root)

    def metadata_path(self, run="naive_bayes-spam", model="naive_bayes", task="post_spam"):
        return self.root / "artifacts/models" / model / task / run / "metadata.json"

    def selection_path(self):
        return self.root / "reports/models_fixture/provisional_config_fixture.json"

    def test_inventory_selection_and_index(self):
        r = ModelRegistry(self.root)
        i = r.index()
        self.assertEqual((i["run_count"], i["selected_count"], len(i["coverage"])), (9, 8, 36))
        self.assertFalse(i["test_enabled"])
        self.assertFalse(i["issues"])
        self.assertNotIn("artifact_path", r.metadata("naive_bayes-spam"))
        self.assertEqual(json.loads(r.publish().read_text(encoding="utf-8")), i)
        self.assertEqual(r.selected("knn", "comment_role")["fallback_run_id"], "knn-fallback")
        self.assertIsNone(r.selected("knn", "post_topic"))

    def test_no_implicit_selection(self):
        r = ModelRegistry(self.root, selection_files=[])
        self.assertEqual(r.index()["selected_count"], 0)
        self.assertEqual(r.index()["run_count"], 9)

    def test_cv_and_planned_runs_are_inventory_only(self):
        template = json.loads(self.metadata_path().read_text(encoding="utf-8"))
        for run, updates in (("cv-run", {"mode": "cv", "metrics": {"cv": {"macro_f1_mean": .5}, "validation": None, "test": None}}), ("planned-run", {"status": "planned", "metrics": {"validation": None, "cv": None, "test": None}})):
            path = self.metadata_path(run=run)
            m = {**template, **updates, "run_id": run, "artifact_path": None, "artifact_sha256": None}
            write_json(path, m); write_json(path.parent / "metrics.json", m["metrics"])
        r = ModelRegistry(self.root)
        self.assertEqual(r.index()["run_count"], 11)
        self.assertEqual(r.index()["selected_count"], 8)
        with self.assertRaises(RegistryError):
            r.load_pipeline("cv-run")
        with self.assertRaises(RegistryError):
            r.load_pipeline("planned-run")

    def test_metrics_mismatch_and_missing_artifact(self):
        self.metadata_path().parent.joinpath("metrics.json").write_text("{}", encoding="utf-8")
        other = self.metadata_path(run="knn-spam", model="knn")
        other.parent.joinpath("pipeline.joblib").unlink()
        r = ModelRegistry(self.root)
        self.assertIn("metrics_mismatch", [x["code"] for x in r.index()["issues"]])
        self.assertIn("artifact_missing", [x["code"] for x in r.index()["issues"]])
        self.assertIsNone(r.selected("knn", "post_spam"))

    def test_conflicting_selection_rejected(self):
        second = self.selection_path().with_name("provisional_config_duplicate.json")
        write_json(second, self.selection)
        r = ModelRegistry(self.root)
        self.assertEqual(r.index()["selected_count"], 0)
        self.assertIn("duplicate_selection", [x["code"] for x in r.index()["issues"]])

    def test_reject_corrupted_artifact_and_fail_closed(self):
        r = ModelRegistry(self.root)
        path = self.metadata_path().parent / "pipeline.joblib"
        with path.open("ab") as f:
            f.write(b"tampered")
        with patch("ml.registry.registry.joblib.load") as load:
            with self.assertRaisesRegex(RegistryError, "checksum"):
                r.load_pipeline("naive_bayes-spam")
            load.assert_not_called()
        rebuilt = ModelRegistry(self.root)
        self.assertIsNone(rebuilt.selected("naive_bayes", "post_spam"))
        self.assertIn("checksum_mismatch", [x["code"] for x in rebuilt.index()["issues"]])

    def test_reject_duplicate_run_id(self):
        src = self.metadata_path().parent
        dst = self.root / "artifacts/models/knn/post_spam/naive_bayes-spam"
        shutil.copytree(src, dst)
        r = ModelRegistry(self.root)
        self.assertIsNone(r.selected("naive_bayes", "post_spam"))
        self.assertIn("duplicate_run_id", [x["code"] for x in r.index()["issues"]])

    def test_reject_unsafe_artifact_path(self):
        p = self.metadata_path(); m = json.loads(p.read_text(encoding="utf-8"))
        m["artifact_path"] = "../../external.joblib"; write_json(p, m)
        r = ModelRegistry(self.root)
        self.assertIn("unsafe_path", [i["code"] for i in r.index()["issues"]])
        self.assertIsNone(r.selected("naive_bayes", "post_spam"))

    def test_test_bearing_metadata_excluded(self):
        p = self.metadata_path(); m = json.loads(p.read_text(encoding="utf-8"))
        m["metrics"]["test"] = {"macro_f1": .99}; write_json(p, m)
        r = ModelRegistry(self.root)
        self.assertIn("test_locked", [i["code"] for i in r.index()["issues"]])
        self.assertIsNone(r.selected("naive_bayes", "post_spam"))
        self.assertTrue(all(x["metrics"]["test"] is None for x in r.list_runs()))

    def test_invalid_fallback_and_selection_provenance(self):
        doc = copy.deepcopy(self.selection)
        next(x for x in doc["configurations"] if x["run_id"] == "knn-context")["fallback_validation_run_id"] = "naive_bayes-spam"
        write_json(self.selection_path(), doc)
        r = ModelRegistry(self.root)
        self.assertIsNone(r.selected("knn", "comment_role"))
        self.assertIn("invalid_fallback", [i["code"] for i in r.index()["issues"]])

    def test_malformed_metadata_does_not_block_other_models(self):
        self.metadata_path().write_text("not-json", encoding="utf-8")
        r = ModelRegistry(self.root)
        self.assertIsNotNone(r.selected("svm", "post_spam"))
        self.assertIsNone(r.selected("naive_bayes", "post_spam"))

    def test_wrong_version_rejected_before_load(self):
        p = self.metadata_path(); m = json.loads(p.read_text(encoding="utf-8"))
        m["environment"]["sklearn"] = "0.0"; write_json(p, m)
        r = ModelRegistry(self.root)
        with patch("ml.registry.registry.joblib.load") as load:
            with self.assertRaisesRegex(RegistryError, "version differs"):
                r.load_pipeline("naive_bayes-spam")
            load.assert_not_called()

    def test_six_families_and_score_semantics_no_fit(self):
        c = InferenceCore(ModelRegistry(self.root))
        with patch.object(SparseFeatures, "fit", side_effect=AssertionError("fit forbidden")):
            result = c.predict_post("synthetic demo 0", task_ids=["post_spam"])
        self.assertFalse(result["errors"])
        self.assertEqual(len(result["predictions"]), 6)
        for p in result["predictions"]:
            self.assertIn(p["label"], ("0", "1"))
            self.assertEqual(p["score_type"], "decision_score" if p["model_id"] == "svm" else "probability_uncalibrated")
        self.assertEqual(result["agreement_by_task"]["post_spam"]["successful_models"], 6)

    def test_g1_bridge_compare_and_best(self):
        from types import SimpleNamespace
        from backend.app.prediction import PredictionService
        service = PredictionService(self.root, self.provenance['dataset_version'])
        req = SimpleNamespace(text='synthetic demo 0', entity_type='post', model_ids=['naive_bayes', 'knn', 'svm'],
                              task_ids=['post_spam'], selection='compare', include_explanation=True, parent_text=None)
        got = service.predict_payload(req)
        self.assertEqual([p['status'] for p in got['predictions']], ['ok', 'ok', 'ok'])
        self.assertEqual([p['explanation_status'] for p in got['predictions']], ['ok', 'ok', 'not_available'])
        self.assertEqual(got['predictions'][0]['run_id'], 'naive_bayes-spam')
        req.selection = 'best'
        best = service.predict_payload(req)
        self.assertEqual([p['model_id'] for p in best['predictions']], ['svm'])

    def test_g1_bridge_missing_context_fallback_and_mismatch(self):
        from types import SimpleNamespace
        from backend.app.prediction import PredictionService
        service = PredictionService(self.root, self.provenance['dataset_version'])
        req = SimpleNamespace(text='synthetic', entity_type='comment', model_ids=['naive_bayes', 'knn'],
                              task_ids=['comment_role', 'post_spam'], selection='compare', include_explanation=True, parent_text=None)
        got = service.predict_payload(req)
        self.assertEqual(got['predictions'][0]['status'], 'unavailable')
        self.assertEqual(got['errors'][0]['code'], 'context_required')
        self.assertTrue(got['predictions'][1]['fallback_used'])
        self.assertEqual(got['predictions'][1]['run_id'], 'knn-fallback')
        self.assertEqual(got['predictions'][1]['explanation_status'], 'ok')
        self.assertEqual(got['errors'][1]['code'], 'entity_task_mismatch')

    def test_g1_bridge_refuses_unselected_and_test_enabled(self):
        from types import SimpleNamespace
        from backend.app.prediction import PredictionService
        service = PredictionService(self.root, self.provenance['dataset_version'])
        req = SimpleNamespace(text='synthetic', entity_type='post', model_ids=['knn'], task_ids=['post_topic'],
                              selection='compare', include_explanation=False, parent_text=None)
        got = service.predict_payload(req)
        self.assertEqual(got['predictions'][0]['status'], 'unavailable')
        self.assertEqual(got['errors'][0]['code'], 'artifact_unavailable')
        cfg = self.root / 'configs/experiments.yaml'
        cfg.write_text(cfg.read_text(encoding='utf-8').replace('enabled: false', 'enabled: true'), encoding='utf-8')
        with self.assertRaises(RegistryError):
            PredictionService(self.root, self.provenance['dataset_version'])

    def test_optional_explanation_is_private_and_preserves_predictions(self):
        c = InferenceCore(ModelRegistry(self.root))
        options = dict(task_ids=["post_spam"])
        plain = c.predict_post("synthetic demo 0", **options)["predictions"]
        with patch.object(SparseFeatures, "fit", side_effect=AssertionError("fit forbidden")):
            explained = c.predict_post("synthetic demo 0", include_explanation=True, **options)["predictions"]
        for a, b in zip(plain, explained):
            self.assertEqual((a["label"], a["score_value"], a["run_id"]), (b["label"], b["score_value"], b["run_id"]))
            self.assertNotIn("explanation", a)
            if b["model_id"] in {"naive_bayes", "knn"}:
                self.assertEqual(b["explanation_status"], "ok")
                self.assertNotIn("synthetic", json.dumps(b["explanation"], allow_nan=False))
                self.assertNotIn("entity_id", str(b["explanation"]))
            else:
                self.assertEqual(b["explanation_status"], "not_available")
                self.assertIsNone(b["explanation"])

    def test_explanation_failure_is_not_prediction_failure(self):
        c = InferenceCore(ModelRegistry(self.root))
        with patch("ml.inference.core.explain_prediction", side_effect=ValueError("sensitive detail")):
            result = c.predict_post("synthetic", model_ids=["knn"], task_ids=["post_spam"], include_explanation=True)
        p = result["predictions"][0]
        self.assertFalse(result["errors"])
        self.assertEqual(p["status"], "ok")
        self.assertEqual(p["explanation_status"], "explanation_failed")
        self.assertNotIn("sensitive detail", str(result))

    def test_explain_context_and_fallback_actual_pipeline(self):
        c = InferenceCore(ModelRegistry(self.root))
        opts = dict(model_ids=["knn"], task_ids=["comment_role"], include_explanation=True)
        for post, expected in [(None, "knn-fallback"), ("synthetic context", "knn-context")]:
            p = c.predict_comment("synthetic", post_text=post, **opts)["predictions"][0]
            self.assertEqual(p["run_id"], expected)
            self.assertEqual(p["explanation_status"], "ok")
            self.assertEqual(p["label"], p["explanation"]["predicted_label"])

    def test_best_by_validation_and_missing_models(self):
        c = InferenceCore(ModelRegistry(self.root))
        result = c.predict_post("synthetic", task_ids=["post_spam"], selection="best_per_task")
        self.assertEqual(result["predictions"][0]["model_id"], "svm")
        result = c.predict_post("synthetic", model_ids=["naive_bayes"])
        self.assertEqual(len(result["predictions"]), 3)
        self.assertEqual(len(result["errors"]), 2)
        self.assertTrue(all(p["label"] is None for p in result["predictions"] if p["status"] != "ok"))

    def test_context_fallback_and_required_error(self):
        c = InferenceCore(ModelRegistry(self.root))
        opts = dict(model_ids=["naive_bayes", "knn"], task_ids=["comment_role"])
        no_context = c.predict_comment("synthetic", **opts)["predictions"]
        self.assertEqual(no_context[0]["status"], "context_required")
        self.assertTrue(no_context[1]["fallback_used"])
        self.assertEqual(no_context[1]["run_id"], "knn-fallback")
        self.assertFalse(no_context[1]["context_used"])
        with_context = c.predict_comment("synthetic", post_text="synthetic context", **opts)["predictions"]
        self.assertTrue(all(p["context_used"] and not p["fallback_used"] for p in with_context))

    def test_input_errors_and_thread(self):
        c = InferenceCore(ModelRegistry(self.root))
        for text in ("", "\x00  ", None, "a" * (MAX_TEXT_CHARS + 1)):
            with self.assertRaises(InferenceError):
                c.predict_post(text)
        with self.assertRaises(InferenceError):
            c.predict_post("valid", task_ids=["comment_role"])
        with self.assertRaises(InferenceError):
            c.predict_post("valid", model_ids=["unknown"])
        with self.assertRaises(InferenceError):
            c.predict_post("valid", model_ids=["knn", "knn"])
        with self.assertRaises(InferenceError):
            c.predict_thread("valid", [""])
        out = c.predict_thread("valid", ["synthetic", "another comment"], model_ids=["knn"])
        self.assertEqual(len(out["comments"]), 2)
        self.assertTrue(out["comments"][0]["predictions"][0]["context_used"])

    def test_preprocessing_uses_bundle_dictionary_and_masks_pii(self):
        r = ModelRegistry(self.root)
        b = r.load_pipeline("knn-context")
        row = prepare_row("ko KNN 40k 0912345678 a@b.com", b, post_text="www.example.com")
        self.assertIn("[PHONE]", row["text_basic"])
        self.assertIn("[EMAIL]", row["text_clean"])
        self.assertIn("KNN 40k", row["text_clean"])
        self.assertEqual(row["post_text_basic"], "[URL]")
        self.assertNotIn("0912345678", str(row))
        self.assertNotEqual(row["text_basic"], row["text_clean"])

    def test_agreement_ties_and_no_scores(self):
        rows = [{"status": "ok", "task_id": "post_spam", "model_id": "knn", "label": "0"}, {"status": "ok", "task_id": "post_spam", "model_id": "svm", "label": "1"}, {"status": "missing", "task_id": "post_topic", "model_id": "knn", "label": None}]
        a = agreement(rows)
        self.assertEqual(a["post_spam"]["mode_labels"], ["0", "1"])
        self.assertTrue(a["post_spam"]["tie"])
        self.assertEqual(a["post_spam"]["agreement_ratio"], .5)
        self.assertIsNone(a["post_topic"]["agreement_ratio"])


if __name__ == "__main__":
    unittest.main()
