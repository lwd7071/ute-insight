"""Owner B: run and audit all 12 fixed baselines with the shared runner."""
import warnings
from datetime import datetime, timezone
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from ml.preprocessing.data import ROOT, digest, read_csv, write_csv, write_json
from ml.training.config import registries, default_params
from ml.training.data import LockedDataset, require
from ml.training.runner import run, evaluate_scores
from ml.evaluation.metrics import classification_metrics

MODELS = ("logistic_regression", "svm")


def audit_run(output, meta, dataset, task, warning_messages):
    fit, held, _ = dataset.partitions(meta["task_id"], task)
    require(all(r["split"] == "train" for r in fit), "Unexpected fit split")
    require(all(r["split"] == "validation" for r in held), "Unexpected evaluation split")
    require(not ({r["split_group_id"] for r in fit} & {r["split_group_id"] for r in held}), "Group overlap")
    require(meta["mode"] == "validation" and meta["metrics"]["test"] is None
            and meta["metrics"]["cv"] is None, "Unexpected evaluation mode")
    require(meta["feature_id"] == "tfidf_word" and not meta["teencode_enabled"]
            and not meta["context_required"] and meta["low_signal"] == "LS01", "Protocol mismatch")
    require(all(meta[k] == v for k, v in dataset.provenance.items()), "Provenance mismatch")
    path = output / "pipeline.joblib"
    require(digest(path) == meta["artifact_sha256"], "Artifact hash mismatch")
    bundle = joblib.load(path)  # just produced locally by the trusted shared runner
    transform, est = bundle["features"], bundle["estimator"]
    require(bundle["model_id"] == meta["model_id"] and bundle["task_id"] == meta["task_id"]
            and bundle["labels"] == task["labels"] and bundle["score_type"] == meta["score_type"], "Bundle identity mismatch")
    require(len(transform.blocks) == 1 and transform.scaler is None, "Unexpected transform")
    field, vectorizer = transform.blocks[0]
    require(field == "text_basic", "Unexpected text field")
    reference = clone(vectorizer).fit([r["text_basic"] for r in fit])
    require(reference.vocabulary_ == vectorizer.vocabulary_, "Vocabulary differs from Train-only refit")
    np.testing.assert_allclose(reference.idf_, vectorizer.idf_)
    X = transform.transform(held)
    labels = est.predict(X)
    scores, positive = evaluate_scores(est, X, labels, meta["score_type"])
    stored = read_csv(output / "predictions.csv")
    require(len(stored) == len(held) and all(r["split"] == "validation" for r in stored), "Invalid predictions")
    require([r["entity_id"] for r in stored] == [r["entity_id"] for r in held], "Prediction IDs mismatch")
    require([r["true_label"] for r in stored] == [r["label"] for r in held], "Ground truth mismatch")
    np.testing.assert_array_equal([r["predicted_label"] for r in stored], labels)
    np.testing.assert_allclose([float(r["score_value"]) for r in stored], scores, rtol=1e-10, atol=1e-10)
    reference_metrics = classification_metrics([r["label"] for r in held], labels, task["labels"], spam_scores=positive)
    m = meta["metrics"]["validation"]
    for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        np.testing.assert_allclose(m[metric], reference_metrics[metric])
    np.testing.assert_array_equal(m["confusion_matrix"], reference_metrics["confusion_matrix"])
    require(m["train_count"] == len(fit) and m["evaluation_count"] == len(held), "Count mismatch")
    coefficients = np.asarray(est.coef_)
    intercepts = np.asarray(est.intercept_)
    require(np.isfinite(coefficients).all() and np.isfinite(intercepts).all(), "Non-finite coefficients")
    iterations = np.asarray(est.n_iter_).reshape(-1)
    rows = [str(est.classes_[1])] if len(est.classes_) == 2 else [str(c) for c in est.classes_]
    return {
        "model_id": meta["model_id"], "task_id": meta["task_id"], "run_id": meta["run_id"],
        "artifact_dir": output.relative_to(ROOT).as_posix(), "artifact_sha256": meta["artifact_sha256"],
        "hyperparameters": meta["hyperparameters"], "score_type": meta["score_type"],
        "metrics": m, "environment": meta["environment"],
        "parameters": {"class_order": [str(c) for c in est.classes_], "coefficient_rows": rows,
            "coef_shape": list(coefficients.shape), "coef_l2_norms": np.linalg.norm(coefficients, axis=1).tolist(),
            "intercept": intercepts.tolist(), "n_iter": iterations.tolist(), "max_iter": int(est.max_iter),
            "converged": not warning_messages and bool(np.all(iterations < est.max_iter)),
            "convergence_warnings": warning_messages,
            "note": "LinearSVC exposes coefficients and margins, not support vectors." if meta["model_id"] == "svm"
                    else "Logistic Regression exposes uncalibrated predicted probabilities."},
        "audit": {"train_only_vocabulary_idf": True, "validation_predictions_reproduced": True,
                  "metrics_recomputed": True, "artifact_checksum_verified": True,
                  "group_overlap": 0, "test_evaluated": False}
    }


def main():
    tasks, models, protocol = registries()
    dataset = LockedDataset(ROOT, dataset_version=protocol["dataset_version"])
    require(all(r["split"] != "test" for r in dataset.rows.values()), "Test retained")
    # Fixed shared baseline; no CV/tuning or Test in this script.
    runs = []
    for model_id in MODELS:
        for task_id, task in tasks.items():
            print(f"Training {model_id}/{task_id}...", flush=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                output, meta = run(model_id, task_id, mode="validation",
                                   params=default_params(ROOT, model_id),
                                   variant="basic", feature_id="tfidf_word", context=False, imbalance="none")
            convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
            entry = audit_run(output, meta, dataset, task, convergence)
            runs.append(entry)
            print(f"OK {model_id}/{task_id} F1={entry['metrics']['macro_f1']:.4f} "
                  f"ACC={entry['metrics']['accuracy']:.4f} converged={entry['parameters']['converged']} "
                  f"run={meta['run_id']}", flush=True)
    require(len(runs) == 12 and len({(r["model_id"], r["task_id"]) for r in runs}) == 12, "Incomplete baseline")
    out = ROOT / "reports/models_b"
    rows = []
    for r in runs:
        m, p = r["metrics"], r["parameters"]
        rows.append({"model_id": r["model_id"], "task_id": r["task_id"], "run_id": r["run_id"],
                     "train_count": m["train_count"], "validation_count": m["evaluation_count"],
                     "accuracy": m["accuracy"], "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                     "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
                     "fit_time_ms": m["fit_time_ms"], "evaluation_batch_ms": m["evaluation_batch_ms"],
                     "feature_dimension": m["feature_dimension"], "pipeline_size_bytes": m["pipeline_size_bytes"],
                     "converged": p["converged"], "iterations": ";".join(map(str, p["n_iter"])),
                     "artifact_dir": r["artifact_dir"], "score_type": r["score_type"]})
    write_csv(out / "baseline_summary.csv", rows)
    write_json(out / "baseline_report.json", {"owner": "B", "created_at": datetime.now(timezone.utc).isoformat(),
               **dataset.provenance, "baseline": protocol["baseline"], "seed": protocol["seed"],
               "test_evaluated": False, "tuning_performed": False, "completed_pairs": len(runs), "runs": runs})
    lines = ["# Owner B: Kết quả baseline LR và Linear SVM", "",
             f"Dataset: `{dataset.version}`. Seed {protocol['seed']}. TF-IDF word, text_basic, không teencode/context; "
             "chỉ fit Train và đánh giá Validation. Chưa tuning, chưa đánh giá Test.", "",
             "| Thuật toán | Task | Train | Val | Accuracy | Macro F1 | Weighted F1 | Hội tụ |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['model_id']} | {r['task_id']} | {r['train_count']} | {r['validation_count']} | "
                     f"{r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['weighted_f1']:.4f} | {'Có' if r['converged'] else 'Kiểm tra'} |")
    lines += ["", "Xem baseline_report.json để biết confusion matrix, từng lớp, hệ số tổng hợp, run ID và kiểm tra "
              "pipeline. Artifacts/predictions chỉ lưu cục bộ, không commit. Các lớp ít mẫu cần thận trọng; "
              "không chọn model chỉ dựa vào Accuracy. Chưa phải kết quả báo cáo cuối.", "",
              "Chạy lại từ root: `python -m ml.training.baseline_b`.", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Completed {len(runs)} pairs; aggregate reports: {out}", flush=True)


if __name__ == "__main__":
    main()
