"""Train A's 12 fixed baselines, then independently audit saved artifacts.

Only aggregate reports are published under reports/models_a. No Test metrics,
text, individual predictions, learned vocabulary or model binaries are published.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
from scipy import sparse
from sklearn.base import clone
from ml.preprocessing.data import ROOT, LABELS, digest, raw_hashes, read_csv, write_csv, write_json
from ml.preprocessing.text import anonymize
from ml.preprocessing.verify import ORIGINAL_HASHES
from ml.training.config import registries, default_params
from ml.training.data import LockedDataset, require
from ml.training.runner import run, evaluate_scores
from ml.evaluation.metrics import classification_metrics

MODELS = ("naive_bayes", "knn")


def sha_ids(rows):
    return hashlib.sha256("\n".join(r["entity_id"] for r in rows).encode()).hexdigest()


def audit_inputs(dataset):
    """Confirm source correspondence on Train/Validation; Test IDs only."""
    raw_files = {"post": "post - Sheet1.csv", "comment": "comment - Sheet1.csv"}
    counts = Counter()
    for kind, filename in raw_files.items():
        seen = set()
        for raw in read_csv(ROOT / "data/raw" / filename):
            key = (kind, raw[f"{kind}_id"])
            require(key in dataset.manifest and key not in seen, "Invalid source ID")
            seen.add(key)
            if dataset.manifest[key]["split"] == "test":
                continue
            row = dataset.rows[key]
            require(row["text_basic"] == anonymize(raw["text"]), "Basic text differs from source")
            require(all(row[label] == raw[label] for label in LABELS[kind]), "Source label mismatch")
            counts[kind] += 1
        require(seen == {k for k in dataset.manifest if k[0] == kind}, "Source ID coverage mismatch")
    edges = [r for r in read_csv(ROOT / "configs/duplicate_decisions.csv") if r["decision"] == "accept"]
    # Decisions store candidate IDs; the reviewed report contains parent IDs.
    accepted = [r for r in read_csv(ROOT / "reports/duplicate_report.csv") if r["decision"] == "accept"]
    require({r["candidate_id"] for r in edges} == {r["candidate_id"] for r in accepted}, "Duplicate review mismatch")
    for r in accepted:
        a, b = (dataset.manifest[("post", r[k])] for k in ("post_a", "post_b"))
        require(a["split"] == b["split"] and a["split_group_id"] == b["split_group_id"], "Reviewed duplicate crossing partitions")
    split_counts = Counter((r["entity_type"], r["split"]) for r in dataset.manifest.values())
    require(not any(r["split"] == "test" for r in dataset.rows.values()), "Test retained in trainer")
    return {"source_train_validation_rows_verified": dict(counts), "accepted_duplicate_edges_verified": len(accepted), "duplicate_edge_crossings": 0, "split_group_overlap": 0, "post_group_overlap": 0, "split_counts": {k: {s: split_counts[k, s] for s in ("train", "validation", "test")} for k in raw_files}, "test_rows_retained_by_trainer": 0}


def audit_run(path, meta, dataset, task):
    model_id, task_id = meta["model_id"], meta["task_id"]
    fit, val, _ = dataset.partitions(task_id, task)
    require(meta["mode"] == "validation" and meta["metrics"]["test"] is None and meta["metrics"]["cv"] is None, "Unexpected evaluation split")
    require(meta["feature_id"] == "tfidf_word" and not meta["teencode_enabled"] and not meta["context_required"] and meta["low_signal"] == "LS01", "Baseline protocol differs")
    require(all(meta[k] == v for k, v in dataset.provenance.items()), "Run provenance differs from locked inputs")
    require(digest(path / "pipeline.joblib") == meta["artifact_sha256"], "Artifact checksum mismatch")
    bundle = joblib.load(path / "pipeline.joblib")  # only the artifact just generated locally
    transformer, model = bundle["features"], bundle["estimator"]
    require(bundle["model_id"] == model_id and bundle["task_id"] == task_id and bundle["labels"] == task["labels"], "Pipeline identity mismatch")
    require(transformer.field == "text_basic" and transformer.scaler is None and len(transformer.blocks) == 1, "Non-baseline feature path")
    field, vec = transformer.blocks[0]
    require(field == "text_basic" and vec.analyzer == "word", "Non-baseline text feature")
    # Independently refit vocabulary and IDF using strictly Train docs, not cached matrices.
    reference = clone(vec).fit([r["text_basic"] for r in fit])
    require(vec.vocabulary_ == reference.vocabulary_, "Vocabulary differs from Train-only refit")
    np.testing.assert_allclose(vec.idf_, reference.idf_)
    X_train = transformer.transform(fit)
    df = np.asarray(X_train.getnnz(axis=0))
    np.testing.assert_allclose(vec.idf_, np.log((1 + len(fit)) / (1 + df)) + 1)
    require(sparse.isspmatrix_csr(X_train) and (X_train.data >= 0).all(), "Invalid training feature format")
    y_train = np.asarray([r["label"] for r in fit])
    # Check sufficient statistics for NB and exact stored training neighbors for KNN.
    if model_id == "naive_bayes":
        np.testing.assert_array_equal(model.class_count_, [np.sum(y_train == c) for c in model.classes_])
        expected = np.stack([np.asarray(X_train[y_train == c].sum(axis=0)).ravel() for c in model.classes_])
        np.testing.assert_allclose(model.feature_count_, expected)
        estimator_audit = "class counts and per-class feature sums match Train only"
    else:
        require(model.n_samples_fit_ == len(fit) and sparse.issparse(model._fit_X), "KNN stored sample count/format differs")
        require(model._fit_X.shape == X_train.shape, "KNN matrix shape differs")
        delta = model._fit_X - X_train
        np.testing.assert_allclose(delta.data, 0, atol=1e-12)
        np.testing.assert_array_equal(model.classes_[model._y], y_train)
        estimator_audit = "stored sparse training matrix and encoded labels match Train only"
    X_val = transformer.transform(val)
    predicted = model.predict(X_val)
    scores, spam_scores = evaluate_scores(model, X_val, predicted, meta["score_type"])
    stored = read_csv(path / "predictions.csv")
    require(len(stored) == len(val) and [r["entity_id"] for r in stored] == [r["entity_id"] for r in val], "Prediction IDs do not match Validation")
    require(all(r["split"] == "validation" for r in stored), "Non-Validation prediction")
    require(all(a["true_label"] == b["label"] and a["post_id"] == b["post_id"] for a, b in zip(stored, val)), "Prediction label/parent mismatch")
    np.testing.assert_array_equal([r["predicted_label"] for r in stored], predicted)
    np.testing.assert_allclose([float(r["score_value"]) for r in stored], scores)
    recomputed = classification_metrics([r["label"] for r in val], predicted, task["labels"], spam_scores=spam_scores)
    metrics = meta["metrics"]["validation"]
    require(all(metrics[k] == v for k, v in recomputed.items()), "Saved metrics differ from reloaded model")
    require(metrics["train_count"] == len(fit) and metrics["evaluation_count"] == len(val) and metrics["feature_dimension"] == X_train.shape[1], "Saved row counts or feature dimension differ")
    test_ids = {eid for (kind, eid), row in dataset.manifest.items() if kind == task["entity"] and row["split"] == "test"}
    require(not ({r["entity_id"] for r in fit + val} & test_ids), "Test IDs in actual input partitions")
    require(not ({r["post_id"] for r in fit} & {r["post_id"] for r in val}), "Post crosses actual fit/Validation")
    require(not ({r["split_group_id"] for r in fit} & {r["split_group_id"] for r in val}), "Group crosses actual fit/Validation")
    return {"model_id": model_id, "task_id": task_id, "run_id": meta["run_id"], "status": "pass", "train_count": len(fit), "validation_count": len(val), "training_ids_sha256": sha_ids(fit), "validation_ids_sha256": sha_ids(val), "vocabulary_refit_match": True, "idf_train_document_frequency_match": True, "estimator_training_state": estimator_audit, "prediction_reload_match": True, "metrics_recomputed_match": True, "train_validation_post_overlap": 0, "train_validation_group_overlap": 0, "test_ids_in_fit_or_evaluation": 0}


def main():
    tasks, _, protocol = registries()
    require(protocol["baseline"] == {"variant": "basic", "feature_id": "tfidf_word", "context": False, "low_signal": "LS01"}, "Baseline protocol changed; review before training")
    dataset = LockedDataset(dataset_version=protocol["dataset_version"])
    inputs = audit_inputs(dataset)
    provenance_before = dataset.provenance.copy()
    audits, summaries, results = [], [], []
    for model_id in MODELS:
        for task_id, task in tasks.items():
            path, meta = run(model_id, task_id)
            audits.append(audit_run(path, meta, dataset, task))
            metrics = meta["metrics"]["validation"]
            results.append({"run_id": meta["run_id"], "model_id": model_id, "task_id": task_id, "params": meta["hyperparameters"], "artifact_sha256": meta["artifact_sha256"], "validation": metrics, "test": None})
            summaries.append({"model_id": model_id, "task_id": task_id, "run_id": meta["run_id"], "dataset_version": meta["dataset_version"], "split": "validation", **{k: metrics[k] for k in ("train_count", "evaluation_count", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "feature_dimension", "fit_time_ms", "evaluation_batch_ms", "pipeline_size_bytes")}, "majority_baseline_accuracy": max(v["support"] for v in metrics["per_class"].values()) / metrics["evaluation_count"]})
            print(f"{model_id:12} {task_id:20} macro_f1={metrics['macro_f1']:.4f} accuracy={metrics['accuracy']:.4f} audit=PASS", flush=True)
    require(len(audits) == len(MODELS) * len(tasks) == 12, "Incomplete baseline matrix")
    require(raw_hashes() == ORIGINAL_HASHES, "Raw changed during training")
    require(LockedDataset(dataset_version=protocol["dataset_version"]).provenance == provenance_before, "Dataset or configuration changed during batch")
    report_dir = ROOT / "reports/models_a"
    code_paths = ["ml/models/naive_bayes.py", "ml/models/knn.py", "ml/training/runner.py", "ml/training/features.py", "ml/training/data.py", "ml/training/baseline_a.py", "ml/evaluation/metrics.py", "configs/models/naive_bayes.yaml", "configs/models/knn.yaml", "configs/experiments.yaml", "configs/tasks.yaml"]
    report = {"scope": "owner A baseline, Validation only", **provenance_before, "baseline": protocol["baseline"], "seed": protocol["seed"], "run_count": len(results), "source_sha256": {p: digest(ROOT / p) for p in code_paths}, "parameters": {m: default_params(ROOT, m) for m in MODELS}, "runs": results, "limitations": ["No hyperparameter tuning or Test evaluation yet.", "Post sentiment positive has only one Validation example; per-class metrics are unstable.", "KNN uses uncalibrated neighbor-vote fractions; NB probabilities are not calibrated.", "Majority-class accuracy is a descriptive Validation prevalence reference, not a competing trained model.", "Batch evaluation timing is not single-request latency p50/p95."]}
    prior = json.loads((ROOT / "reports/leakage_report.json").read_text(encoding="utf-8"))
    audit = {"status": "pass", **inputs, **provenance_before, "raw_unchanged": True, "inputs_unchanged_during_batch": True, "run_count": len(audits), "test_evaluated": False, "documented_benign_normalized_duplicate_exceptions": len(prior["normalized_long_text_cross_split_exceptions"]), "limitation": "Group/known duplicate checks cannot guarantee detection of all semantic paraphrases; generic short/template overlap is retained per preprocessing policy.", "runs": audits}
    write_csv(report_dir / "baseline_summary.csv", summaries)
    write_json(report_dir / "baseline_report.json", report)
    write_json(report_dir / "baseline_leakage.json", audit)
    print("12/12 baseline runs; 12/12 artifact leakage audits passed. Aggregate reports: reports/models_a/", flush=True)


if __name__ == "__main__":
    main()
