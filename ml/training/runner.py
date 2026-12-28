"""Run one model/task on locked Validation or three Train-only CV folds."""
import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import joblib
import numpy as np
import scipy
import sklearn
from ml.preprocessing.data import ROOT, digest, write_csv, write_json
from ml.evaluation.metrics import classification_metrics
from .config import registries, estimator_factory, default_params
from .data import LockedDataset, require
from .features import SparseFeatures, FEATURES
from .imbalance import POLICIES, SUPPORTED, training_adjustment


def evaluate_scores(estimator, X, predicted, score_type):
    classes = list(estimator.classes_)
    if score_type == "probability_uncalibrated":
        values = estimator.predict_proba(X)
        scores = [float(values[i, classes.index(label)]) for i, label in enumerate(predicted)]
        positive = values[:, classes.index("1")] if set(classes) == {"0", "1"} else None
    elif score_type == "decision_score":
        margins = np.asarray(estimator.decision_function(X))
        if margins.ndim == 1:
            scores = [float(margins[i] if label == classes[1] else -margins[i]) for i, label in enumerate(predicted)]
            positive = (margins if classes[1] == "1" else -margins) if set(classes) == {"0", "1"} else None
        else:
            scores = [float(margins[i, classes.index(label)]) for i, label in enumerate(predicted)]
            positive = None
    else:
        scores, positive = [None] * len(predicted), None
    return scores, positive


def prepare_partitions(fit, held, *, feature_id, variant, context):
    """Fit features once per exact Train partition; cache only for its own trials."""
    require(fit and held and all(r["split"] == "train" for r in fit), "Estimator fit must be Train-only")
    require(all(r["split"] in {"validation", "cv_validation"} for r in held), "Test evaluation disabled until group freeze")
    require(not ({r["split_group_id"] for r in fit} & {r["split_group_id"] for r in held}), "Fit/holdout group overlap")
    start = time.perf_counter()
    transformer = SparseFeatures(feature_id, variant, context).fit(fit)
    X_train = transformer.transform(fit)
    feature_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    X_held = transformer.transform(held)
    held_ms = (time.perf_counter() - start) * 1000
    return {"transformer": transformer, "X_train": X_train, "y_train": np.asarray([r["label"] for r in fit]), "X_held": X_held, "held": held, "fit_feature_ms": feature_ms, "held_feature_ms": held_ms}


def evaluate_prepared(factory, params, seed, task, prepared, *, score_type, imbalance="none"):
    start = time.perf_counter()
    X, y, fit_kwargs, _, adjustment = training_adjustment(prepared["X_train"], prepared["y_train"], imbalance, seed)
    estimator = factory(dict(params), seed)
    estimator.fit(X, y, **fit_kwargs)
    fit_ms = prepared["fit_feature_ms"] + (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    X_held, held = prepared["X_held"], prepared["held"]
    predicted = estimator.predict(X_held)
    scores, spam_scores = evaluate_scores(estimator, X_held, predicted, score_type)
    elapsed = prepared["held_feature_ms"] + (time.perf_counter() - start) * 1000
    require(set(predicted) <= set(task["labels"]), "Adapter returned unknown labels")
    metrics = classification_metrics([r["label"] for r in held], predicted, task["labels"], spam_scores=spam_scores)
    metrics.update({"fit_time_ms": fit_ms, "evaluation_batch_ms": elapsed, "feature_dimension": prepared["X_train"].shape[1], "train_count": len(prepared["y_train"]), "evaluation_count": len(held), "imbalance_adjustment": adjustment})
    predictions = [{"entity_id": row["entity_id"], "post_id": row["post_id"], "true_label": row["label"], "predicted_label": str(label), "score_type": score_type, "score_value": score, "split": row["split"]} for row, label, score in zip(held, predicted, scores)]
    return prepared["transformer"], estimator, metrics, predictions


def fit_evaluate(factory, params, seed, task, fit, held, *, feature_id, variant, context, score_type, imbalance="none"):
    prepared = prepare_partitions(fit, held, feature_id=feature_id, variant=variant, context=context)
    return evaluate_prepared(factory, params, seed, task, prepared, score_type=score_type, imbalance=imbalance)


def run(model_id, task_id, *, mode="validation", params=None, variant=None, feature_id=None, context=False, imbalance="none", root=ROOT, output_root=None):
    tasks, models, protocol = registries(root)
    require(mode in {"validation", "cv"}, "Only Validation and Train CV allowed")
    task, model = tasks[task_id], models[model_id]
    require(imbalance in SUPPORTED.get(model_id, {"none"}), "Imbalance policy unsupported by this model")
    seed = protocol["seed"]
    variant = variant or protocol["baseline"]["variant"]
    feature_id = feature_id or protocol["baseline"]["feature_id"]
    factory = estimator_factory(model_id, models)
    params = default_params(root, model_id) if params is None else params
    require(isinstance(params, dict), "Hyperparameters must be an object")
    dataset = LockedDataset(root, dataset_version=protocol["dataset_version"])
    folds = range(protocol["cv"]["folds"]) if mode == "cv" else [None]
    metrics_by_fold, predictions = [], []
    for fold in folds:
        fit, held, dictionary = dataset.partitions(task_id, task, fold=fold, context=context)
        transformer, estimator, metrics, rows = fit_evaluate(factory, params, seed, task, fit, held, feature_id=feature_id, variant=variant, context=context, score_type=model["score_type"], imbalance=imbalance)
        metrics_by_fold.append(metrics)
        predictions.extend([{**row, "cv_fold": fold} for row in rows])
    if mode == "cv":
        validation = None
        cv_metrics = {"folds": metrics_by_fold, "macro_f1_mean": float(np.mean([m["macro_f1"] for m in metrics_by_fold])), "macro_f1_std": float(np.std([m["macro_f1"] for m in metrics_by_fold]))}
    else:
        validation, cv_metrics = metrics_by_fold[0], None
    run_id = uuid4().hex
    output = (output_root or root / "artifacts/models") / model_id / task_id / run_id
    output.mkdir(parents=True, exist_ok=False)
    pipeline_path = output / "pipeline.joblib"
    if mode == "validation":
        joblib.dump({"features": transformer, "estimator": estimator, "dictionary": dictionary, "task_id": task_id, "model_id": model_id, "labels": task["labels"], "score_type": model["score_type"]}, pipeline_path, compress=3)
        validation["pipeline_size_bytes"] = pipeline_path.stat().st_size
    report = {"validation": validation, "cv": cv_metrics, "test": None}
    write_json(output / "metrics.json", report)
    write_csv(output / "predictions.csv", predictions)
    metadata = {"schema_version": 1, "run_id": run_id, "model_id": model_id, "task_id": task_id, "owner": model["owner"], "status": "completed", "model_version": "0.1.0", "mode": mode, **dataset.provenance, "dictionary_policy": "independent_seed" if mode == "cv" else "full_train_reviewed", "feature_version": digest(root / "configs/features.yaml"), "feature_id": feature_id, "teencode_enabled": variant == "teencode", "context_required": context, "low_signal": "LS01", "imbalance_policy": imbalance, "seed": seed, "labels": task["labels"], "hyperparameters": params, "score_type": model["score_type"], "metrics": report, "artifact_path": "pipeline.joblib" if mode == "validation" else None, "artifact_sha256": digest(pipeline_path) if mode == "validation" else None, "created_at": datetime.now(timezone.utc).isoformat(), "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__, "platform": platform.platform()}}
    write_json(output / "metadata.json", metadata)  # Publish completed marker last.
    return output, metadata


def main():
    tasks, models, _ = registries()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=models, required=True)
    parser.add_argument("--task", choices=tasks, required=True)
    parser.add_argument("--mode", choices=("validation", "cv"), default="validation")
    parser.add_argument("--variant", choices=("basic", "teencode"))
    parser.add_argument("--feature", choices=sorted(FEATURES))
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--imbalance", choices=POLICIES, default="none")
    parser.add_argument("--params-json", help="JSON object; omit to use owner baseline_params")
    args = parser.parse_args()
    params = json.loads(args.params_json) if args.params_json else None
    output, metadata = run(args.model, args.task, mode=args.mode, params=params, variant=args.variant, feature_id=args.feature, context=args.context, imbalance=args.imbalance)
    metrics = metadata["metrics"]
    score = metrics["validation"]["macro_f1"] if args.mode == "validation" else metrics["cv"]["macro_f1_mean"]
    print(f"Completed {args.mode}: macro F1={score:.4f}; {output}")


if __name__ == "__main__":
    main()
