"""Audit selected NB/KNN Validation errors without fitting or changing selections."""
from collections import Counter
from pathlib import Path

import numpy as np

from ml.evaluation.metrics import classification_metrics
from ml.inference.explain import SUPPORTED, explain_prediction
from ml.preprocessing.data import ROOT, digest, read_csv, write_json, write_csv
from ml.registry import ModelRegistry
from ml.registry.registry import confined
from ml.training.data import LockedDataset, require
from ml.training.runner import evaluate_scores


def reconcile_predictions(saved, held, labels):
    """Fail closed on non-Validation, duplicate, missing, or mislabeled records."""
    require(all(r["split"] == "validation" for r in held), "Expected locked Validation rows")
    locked = {r["entity_id"]: r for r in held}
    require(len(locked) == len(held) == len(saved) and len({r["entity_id"] for r in saved}) == len(saved), "Prediction count or duplicate mismatch")
    require({r["entity_id"] for r in saved} == set(locked), "Prediction IDs differ from locked Validation")
    for row in saved:
        source = locked[row["entity_id"]]
        require(row["split"] == "validation" and row["post_id"] == source["post_id"] and row["true_label"] == source["label"] and row["predicted_label"] in labels, "Prediction split, parent or label mismatch")
    return [locked[r["entity_id"]] for r in saved]


def summarize_errors(labels, truth, predicted, scores, slices, diagnostics):
    truth, predicted, scores = np.asarray(truth), np.asarray(predicted), np.asarray(scores, dtype=float)
    require(len(truth) > 0 and len(truth) == len(predicted) == len(scores) and np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(), "Invalid error-analysis inputs")
    wrong = truth != predicted

    def summarize(mask):
        support = int(mask.sum())
        errors = int((wrong & mask).sum())
        return {"support": support, "errors": errors, "error_rate": errors / support if support else None,
                "mean_predicted_class_score": float(scores[mask].mean()) if support else None,
                **{f"mean_{key}": float(np.asarray(values)[mask].mean()) if support else None for key, values in diagnostics.items()}}

    pairs = Counter(zip(truth[wrong], predicted[wrong]))
    confusion = [{"true_label": str(a), "predicted_label": str(b), "count": count} for (a, b), count in sorted(pairs.items(), key=lambda p: (-p[1], p[0]))]
    return {"overall": summarize(np.ones(len(truth), dtype=bool)),
            "correct": summarize(~wrong), "incorrect": summarize(wrong),
            "per_true_class": {label: summarize(truth == label) for label in labels},
            "confusion_errors": confusion,
            "slices": {name: {str(value): summarize(np.asarray(values) == value) for value in sorted(set(values))} for name, values in slices.items()}}


def compare_errors(a, b):
    require(set(a) == set(b), "Pairwise Validation coverage differs")
    counts = Counter((a[k], b[k]) for k in a)
    return {"support": len(a), "both_correct": counts[False, False], "nb_only_correct": counts[False, True], "knn_only_correct": counts[True, False], "both_wrong": counts[True, True]}


def run_analysis(root=ROOT):
    root = Path(root).resolve()
    registry = ModelRegistry(root)  # fails closed if Test enabled
    dataset = LockedDataset(root, dataset_version=registry.protocol["dataset_version"])
    paths = [root / "data/splits" / name for name in ("split_manifest.csv", "cv_manifest.csv", "train_eligibility.csv")]
    paths += [root / "configs/experiments.yaml", root / "reports/models_a/provisional_config_a.json"]
    paths += list((root / "data/raw").glob("*.csv")) + [root / "data/processed" / f"{e}_processed.csv" for e in ("posts", "comments")]
    before = {p: digest(p) for p in paths}
    results, comparisons, summaries = [], {}, []
    for model in sorted(SUPPORTED):
        for task_id, task in registry.tasks.items():
            primary = registry.selected(model, task_id)
            require(primary is not None, "Missing selected NB/KNN Validation artifact")
            choices = [("selected", primary)]
            if primary.get("fallback_run_id"):
                choices.append(("fallback", registry.metadata(primary["fallback_run_id"])))
            for purpose, meta in choices:
                require(meta["mode"] == "validation" and meta["metrics"]["test"] is None, "Non-Validation artifact rejected")
                run_id = meta["run_id"]
                bundle = registry.load_pipeline(run_id)
                _, held, _ = dataset.partitions(task_id, task, context=meta["context_required"])
                path = confined(registry.model_root / model / task_id / run_id / "predictions.csv", root)
                before[path] = digest(path)
                artifact_path = confined(path.parent / "pipeline.joblib", root)
                before[artifact_path] = digest(artifact_path)
                saved = read_csv(path)
                held = reconcile_predictions(saved, held, task["labels"])
                require(all(r["score_type"] == meta["score_type"] == "probability_uncalibrated" for r in saved), "Unexpected score semantics")
                matrix = bundle["features"].transform(held)
                estimator = bundle["estimator"]
                predicted = estimator.predict(matrix)
                scores, positive = evaluate_scores(estimator, matrix, predicted, meta["score_type"])
                truth = [r["label"] for r in held]
                require(list(predicted) == [r["predicted_label"] for r in saved], "Saved prediction differs from fitted artifact")
                np.testing.assert_allclose(scores, [float(r["score_value"]) for r in saved], rtol=1e-10, atol=1e-12)
                metrics = classification_metrics(truth, predicted, task["labels"], spam_scores=positive)
                expected = meta["metrics"]["validation"]
                require(all(metrics[key] == expected[key] for key in ("macro_f1", "accuracy", "confusion_matrix", "per_class")), "Stored metrics differ from verified Validation")
                if model == "naive_bayes":
                    logs = np.sort(estimator.predict_log_proba(matrix), axis=1)
                    diagnostics = {"top_two_log_odds_margin": logs[:, -1] - logs[:, -2]}
                else:
                    distances, _ = estimator.kneighbors(matrix)
                    diagnostics = {"nearest_distance": distances[:, 0], "kth_neighbor_distance": distances[:, -1]}
                source = [dataset.rows[(task["entity"], r["entity_id"])] for r in held]
                slices = {"signal": ["low_signal" if r["low_signal_reason"] else "normal" for r in source],
                          "word_count": ["0-3" if int(r["word_count"]) <= 3 else "4-10" if int(r["word_count"]) <= 10 else "11+" for r in source],
                          "predicted_class_score": ["0.0-0.5" if s < .5 else "0.5-0.8" if s < .8 else "0.8-1.0" for s in scores]}
                analysis = summarize_errors(task["labels"], truth, predicted, scores, slices, diagnostics)
                # Independently exercise actual explanation payloads on one correct and
                # one erroneous held-out example per run when present; never publish rows.
                checks = []
                for category, mask in (("correct", np.asarray(truth) == predicted), ("incorrect", np.asarray(truth) != predicted)):
                    matches = np.flatnonzero(mask)
                    if not len(matches):
                        continue
                    i = int(matches[0])
                    explanation = explain_prediction(bundle, matrix[i], str(predicted[i]))
                    probabilities = explanation["class_probabilities" if model == "naive_bayes" else "class_vote_shares"]
                    require(np.isclose(probabilities[str(predicted[i])], scores[i], rtol=1e-9, atol=1e-12), "Explanation score mismatch")
                    checks.append(category)
                info = {"model_id": model, "task_id": task_id, "run_id": run_id, "purpose": purpose,
                        "artifact_sha256": meta["artifact_sha256"], "predictions_sha256": before[path],
                        "feature_id": meta["feature_id"], "context_required": meta["context_required"], "imbalance_policy": meta["imbalance_policy"],
                        "validation_macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"]}
                results.append({**info, **analysis, "per_class_metrics": metrics["per_class"], "explanation_checks": checks})
                largest = analysis["confusion_errors"][0] if analysis["confusion_errors"] else {}
                summaries.append({**info, "support": analysis["overall"]["support"], "errors": analysis["overall"]["errors"],
                                  "error_rate": analysis["overall"]["error_rate"], "largest_confusion_true": largest.get("true_label"),
                                  "largest_confusion_predicted": largest.get("predicted_label"), "largest_confusion_count": largest.get("count", 0)})
                if purpose == "selected":
                    comparisons[model, task_id] = {r["entity_id"]: bool(a != b) for r, a, b in zip(held, truth, predicted)}
                print(f"PASS {model} {task_id} {purpose}: {analysis['overall']['errors']}/{len(held)} errors", flush=True)
    require(all(digest(p) == h for p, h in before.items()), "Locked input or existing artifact changed")
    report = {"schema_version": 1, "stage": "validation_only", "test_evaluated": False, "training_performed": False,
              "locked_inputs_unchanged": True, "selected_pairs": len(comparisons), "runs_analyzed": len(results),
              "selection_unchanged": True, "explanations_verified": sum(len(r["explanation_checks"]) for r in results),
              "dataset_version": registry.protocol["dataset_version"], "split_version": dataset.provenance["split_version"],
              "score_type": "probability_uncalibrated", "results": results,
              "paired_selected_errors": {task: compare_errors(comparisons["naive_bayes", task], comparisons["knn", task]) for task in registry.tasks}}
    write_json(root / "reports/models_a/error_analysis.json", report)
    write_csv(root / "reports/models_a/error_analysis_summary.csv", summaries)
    return report


if __name__ == "__main__":
    run_analysis()
