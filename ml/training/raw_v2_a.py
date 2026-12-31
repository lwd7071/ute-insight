"""Reproduce the Member A V1 baselines and measure a Train-only Raw V2 overlay."""
from collections import Counter, defaultdict
import hashlib
import platform

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.preprocessing import MaxAbsScaler

from ml.inference.core import predict_rows
from ml.preprocessing.data import ROOT, digest, entity_id, read_csv, write_csv, write_json
from ml.preprocessing.feature_pipeline import metadata
from ml.preprocessing.text import load_dictionary
from ml.training.config import default_params, estimator_factory, registries
from ml.training.data import index_unique, require
from ml.training.raw_v2_data_a import (
    BASELINE, CV, EXPORTS, REPORT, audit_inputs, curate, fingerprint, local_run_dir, read_json,
)
from ml.training.runner import evaluate_prepared, prepare_partitions

MODELS = ("naive_bayes", "knn")
METRICS = ("macro_f1", "accuracy", "macro_precision", "macro_recall")


def task_items(rows, task):
    return [
        {
            "entity_id": entity_id(task["entity"], row), "post_id": row["post_id"],
            "split_group_id": row["split_group_id"], "split": row["split"],
            "text_basic": row["text_basic"], "label": row[task["target"]],
        }
        for row in rows if row[task["target"]] in task["labels"]
    ]


def extend_folds(task, original, extra, assignments, n_folds):
    labels = task["labels"]
    rows_by_group = defaultdict(list)
    group_fold = {}
    fold_counts = np.zeros((n_folds, len(labels)), dtype=int)
    require({row["entity_id"] for row in original} == set(assignments), "V1 CV coverage mismatch")
    for row in original:
        entry = assignments[row["entity_id"]]
        group, fold = entry["split_group_id"], int(entry["cv_validation_fold"])
        require(group == row["split_group_id"] and entry["entity_type"] == task["entity"]
                and 0 <= fold < n_folds, "V1 CV assignment mismatch")
        require(group_fold.setdefault(group, fold) == fold, "V1 CV group crosses folds")
        fold_counts[fold, labels.index(row["label"])] += 1
    for row in extra:
        rows_by_group[row["split_group_id"]].append(row)
    extra_counts = {
        group: np.array([count[label] for label in labels])
        for group, rows in rows_by_group.items()
        for count in [Counter(row["label"] for row in rows)]
    }
    target = (fold_counts.sum(axis=0) + sum(extra_counts.values())) / n_folds
    require(np.all(target > 0), "Task does not have all configured labels in Train")
    for group, counts in extra_counts.items():
        if group in group_fold:
            fold_counts[group_fold[group]] += counts
    # Keep V1 folds fixed. Place the largest rare-label groups first and minimize
    # squared relative class imbalances. Resolve ties by fold number.
    free = sorted(extra_counts.keys() - group_fold.keys(),
                  key=lambda group: (-float(np.sum(extra_counts[group] / target)), group))
    for group in free:
        counts = extra_counts[group]
        costs = np.sum(((fold_counts + counts - target) / target) ** 2
                       - ((fold_counts - target) / target) ** 2, axis=1)
        fold = int(costs.argmin())
        group_fold[group] = fold
        fold_counts[fold] += counts
    original_folds = {row["entity_id"]: group_fold[row["split_group_id"]] for row in original}
    extended_folds = {row["entity_id"]: group_fold[row["split_group_id"]] for row in original + extra}
    return original_folds, extended_folds


def audit_partition(fit, held, task, baseline):
    for field in ("entity_id", "post_id", "split_group_id"):
        require(not ({row[field] for row in fit} & {row[field] for row in held}), f"Overlap in {field}")
    require({row["label"] for row in fit} == {row["label"] for row in held} == set(task["labels"]),
            "Partition missing a configured label")
    prepared = prepare_partitions(
        fit, held, feature_id=baseline["feature_id"], variant=baseline["variant"], context=baseline["context"],
    )
    transformer = prepared["transformer"]
    field = "text_clean" if baseline["variant"] == "teencode" else "text_basic"
    fields = [field, "post_" + field] if baseline["context"] else [field]
    analyzers = {
        "tfidf_word": ["word"], "tfidf_char": ["char"], "tfidf_hybrid": ["word", "char"],
        "tfidf_meta": ["word", "char"],
    }[baseline["feature_id"]]
    require([(name, vec.analyzer) for name, vec in transformer.blocks]
            == [(name, analyzer) for name in fields for analyzer in analyzers], "Unexpected TF-IDF transformer")
    require((transformer.scaler is not None) == (baseline["feature_id"] == "tfidf_meta"),
            "Unexpected metadata scaler")
    for field, vectorizer in transformer.blocks:
        documents = [row[field] for row in fit]
        independent = clone(vectorizer).fit(documents)
        require(vectorizer.vocabulary_ == independent.vocabulary_, "Vocabulary differs from Train-only replay")
        np.testing.assert_allclose(vectorizer.idf_, independent.idf_, atol=0, rtol=0)
        train_document_frequency = vectorizer.transform(documents).getnnz(axis=0)
        np.testing.assert_allclose(vectorizer.idf_, np.log((1 + len(fit)) / (1 + train_document_frequency)) + 1)
    if transformer.scaler is not None:
        reference = MaxAbsScaler().fit(metadata(fit, baseline["variant"]))
        np.testing.assert_array_equal(transformer.scaler.max_abs_, reference.max_abs_)
        np.testing.assert_array_equal(transformer.scaler.scale_, reference.scale_)
        require(transformer.scaler.n_samples_seen_ == len(fit), "Scaler fit count differs from fold Train")
    audit = {
        "fit_count": len(fit), "held_count": len(held),
        "fit_class_support": dict(Counter(row["label"] for row in fit)),
        "held_class_support": dict(Counter(row["label"] for row in held)),
        "fit_ids_sha256": fingerprint([row["entity_id"] for row in fit]),
        "held_ids_sha256": fingerprint([row["entity_id"] for row in held]),
        "entity_id_overlap": 0, "post_id_overlap": 0, "split_group_id_overlap": 0,
        "tfidf_train_only_vocabulary_and_idf_verified": True,
        "metadata_scaler_train_only_verified": transformer.scaler is not None,
    }
    return prepared, audit


def phase_results(task_id, task, models, protocol, fit, held, *, save_to=None, validation_text=None, dictionary=None):
    prepared, audit = audit_partition(fit, held, task, protocol["baseline"])
    results = {}
    for model_id in MODELS:
        score_type = models[model_id]["score_type"]
        params = default_params(ROOT, model_id)
        transformer, estimator, metrics, predictions = evaluate_prepared(
            estimator_factory(model_id, models), params, protocol["seed"], task, prepared, score_type=score_type,
        )
        if save_to is not None:
            path = save_to / model_id / task_id
            path.mkdir(parents=True)
            pipeline = path / "pipeline.joblib"
            joblib.dump({"features": transformer, "estimator": estimator, "model_id": model_id, "task_id": task_id,
                         "dictionary": dictionary,
                         "labels": task["labels"], "score_type": score_type}, pipeline, compress=3)
            restored = joblib.load(pipeline)
            raw_predictions = predict_rows(restored, validation_text)
            np.testing.assert_array_equal([row["label"] for row in raw_predictions],
                                          [row["predicted_label"] for row in predictions])
            np.testing.assert_allclose([row["score_value"] for row in raw_predictions],
                                       [row["score_value"] for row in predictions])
            write_csv(path / "predictions.csv", predictions)
            metrics["artifact_sha256"] = digest(pipeline)
            metrics["artifact_path"] = pipeline.relative_to(save_to.parent).as_posix()
            metrics["raw_validation_inference_replay_verified"] = True
        results[model_id] = metrics
    return results, audit


def class_detail(metrics, label):
    labels = metrics["labels"]
    position = labels.index(label)
    matrix = metrics["confusion_matrix"]
    tp = matrix[position][position]
    fp = sum(row[position] for row in matrix) - tp
    support = sum(matrix[position])
    return {
        "tp": tp, "fp": fp, "fn": support - tp, "support": support,
        "precision": metrics["per_class"][label]["precision"] if support > 1 and tp + fp else None,
        "recall": metrics["per_class"][label]["recall"] if support > 1 else None,
    }


def cv_results(task_id, task, models, protocol, train, folds):
    output = []
    for fold in range(protocol["cv"]["folds"]):
        fit = [row for row in train if folds[row["entity_id"]] != fold]
        held = [{**row, "split": "cv_validation"} for row in train if folds[row["entity_id"]] == fold]
        metrics, audit = phase_results(task_id, task, models, protocol, fit, held)
        output.append({"fold": fold, "models": metrics, "audit": audit})
    return output


def same_as_baseline(replayed, archived):
    fields = (*METRICS, "weighted_f1", "per_class", "confusion_matrix",
              "train_count", "evaluation_count", "feature_dimension")
    require(all(replayed[key] == archived[key] for key in fields), "V1 replay differs from baseline")


def main():
    tasks, models, protocol = registries()
    baseline = read_json(BASELINE)
    require(not protocol["test"]["enabled"] and protocol["baseline"] == baseline["baseline"]
            and protocol["seed"] == baseline["seed"] and protocol["dataset_version"] == baseline["dataset_version"],
            "Baseline protocol drift or Test unlocked")
    require(all(default_params(ROOT, model) == baseline["parameters"][model] for model in MODELS),
            "NB/KNN default parameters changed")
    manifest, original_digests = audit_inputs(baseline)
    export_digests = {path: digest(path) for path in EXPORTS.values()}
    run_dir = local_run_dir()
    version, old, new, comparison, near_count = curate(manifest, run_dir)
    dictionary = load_dictionary(ROOT / "configs/teencode.json")
    validation_texts = {
        kind: {entity_id(kind, row): row["text"] for row in read_csv(run_dir / "raw" / (stem + ".csv"))
               if manifest.get((kind, entity_id(kind, row)), {}).get("split") == "validation"}
        for kind, stem in (("post", "posts"), ("comment", "comments"))
    }
    cv_manifest = index_unique(read_csv(CV), lambda row: (row["task_id"], row["entity_id"]))
    reference = {(row["model_id"], row["task_id"]): row for row in baseline["runs"]}
    baseline_audit = index_unique(
        read_json(BASELINE.with_name("baseline_leakage.json"))["runs"],
        lambda row: (row["model_id"], row["task_id"]),
    )
    results, summary, classes, new_folds = {}, [], [], []
    for task_id, task in tasks.items():
        kind = task["entity"]
        original = task_items([row for row in old[kind] if row["split"] == "train"], task)
        held = task_items([row for row in old[kind] if row["split"] == "validation"], task)
        added = task_items(new[kind], task)
        expected = (667, 141) if kind == "post" else (2300, 475)
        require((len(original), len(held)) == expected, "Unexpected V1 Train/Validation counts")
        combined = original + added
        require(len({row["entity_id"] for row in (*combined, *held)}) == len(combined) + len(held),
                "Repeated ID in task")
        require(all(manifest.get((kind, row["entity_id"]), {}).get("split") != "test"
                    for row in (*combined, *held)), "Locked ID reached task")
        original_folds, extended_folds = extend_folds(
            task, original, added, {eid: row for (tid, eid), row in cv_manifest.items() if tid == task_id},
            protocol["cv"]["folds"],
        )
        for row in combined:
            new_folds.append({"task_id": task_id, "entity_type": kind, "entity_id": row["entity_id"],
                              "split_group_id": row["split_group_id"],
                              "cv_validation_fold": extended_folds[row["entity_id"]]})
        cv1 = cv_results(task_id, task, models, protocol, original, original_folds)
        cv2 = cv_results(task_id, task, models, protocol, combined, extended_folds)
        v1, val1_audit = phase_results(task_id, task, models, protocol, original, held)
        v2, val2_audit = phase_results(
            task_id, task, models, protocol, combined, held, save_to=run_dir / "models",
            validation_text=[validation_texts[kind][row["entity_id"]] for row in held], dictionary=dictionary,
        )
        validation_ids = "\n".join(row["entity_id"] for row in held).encode()
        for model in MODELS:
            archived = reference[model, task_id]
            require(hashlib.sha256(validation_ids).hexdigest() == baseline_audit[model, task_id]["validation_ids_sha256"],
                    "Validation ID/order differs from baseline")
            same_as_baseline(v1[model], archived["validation"])
            pair = {
                "task_id": task_id, "model_id": model, "baseline_v1_run_id": archived["run_id"],
                "train_v1": len(original), "train_v2": len(combined), "added_train": len(added),
                "validation_support": len(held),
                "v1_cv_macro_f1_mean": float(np.mean([fold["models"][model]["macro_f1"] for fold in cv1])),
                "v2_cv_macro_f1_mean": float(np.mean([fold["models"][model]["macro_f1"] for fold in cv2])),
            }
            for metric in METRICS:
                pair.update({f"v1_{metric}": v1[model][metric], f"v2_{metric}": v2[model][metric],
                             f"delta_{metric}": v2[model][metric] - v1[model][metric]})
            summary.append(pair)
            for label in task["labels"]:
                count1 = class_detail(v1[model], label)
                count2 = class_detail(v2[model], label)
                classes.append({
                    "task_id": task_id, "model_id": model, "label": label,
                    "train_v1_support": sum(row["label"] == label for row in original),
                    "train_v2_support": sum(row["label"] == label for row in combined),
                    "validation_support": count1["support"],
                    **{f"v1_{key}": value for key, value in count1.items() if key != "support"},
                    **{f"v2_{key}": value for key, value in count2.items() if key != "support"},
                })
        results[task_id] = {
            "v1_cv": cv1, "v2_cv": cv2, "v1_validation": v1, "v2_validation": v2,
            "v1_final_fit_audit": val1_audit, "v2_final_fit_audit": val2_audit,
            "new_rows_skipped_for_task_label": len(new[kind]) - len(added),
            "validation_rows_sha256": fingerprint([row for row in old[kind] if row["split"] == "validation"]),
            "v1_validation_reproduced": True,
        }
        require(val1_audit["held_ids_sha256"] == val2_audit["held_ids_sha256"], "Validation IDs changed")
        print(f"{task_id}: Train {len(original)} -> {len(combined)}, Validation {len(held)}", flush=True)
    require(len(summary) == 12, "Incomplete NB/KNN matrix")
    require(all(digest(path) == sha for path, sha in (original_digests | export_digests).items()),
            "Input snapshot changed during run")
    cv_output = run_dir / "cv_manifest.csv"
    write_csv(cv_output, new_folds)
    provenance = {
        "dataset_version": version, "v1_dataset_version": protocol["dataset_version"],
        "source_sha256": {path.relative_to(ROOT).as_posix(): sha for path, sha in
                          (original_digests | export_digests).items()},
        "v2_file_sha256": {
            path.relative_to(run_dir).as_posix(): digest(path)
            for path in run_dir.rglob("*.csv")
        },
        "test_policy": "V1 Test is referenced only by the locked V1 manifest and whole-file integrity digests. "
                       "Test text and labels were excluded from comparison, curation, fit, scoring and V2 outputs.",
        "test_evaluated": False,
        "new_near_duplicate_pairs": near_count,
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "local_artifact_dir": run_dir.relative_to(ROOT).as_posix(),
        "baseline_protocol": protocol["baseline"],
        "model_parameters": baseline["parameters"],
        "cv_policy": "3 group-aware folds per task, preserve V1 fold IDs and assign added groups using Train "
                     "label counts. Fixed baseline parameters; report CV without selecting on Validation.",
        "rare_class_policy": "Use class counts for singleton Validation support. Undefined precision and singleton "
                             "recall/precision are blank in the per-class CSV.",
    }
    report_path = REPORT / run_dir.name
    report_path.mkdir(parents=True)
    write_csv(report_path / "validation_comparison.csv", summary)
    write_csv(report_path / "validation_per_class.csv", classes)
    write_json(report_path / "data_comparison.json", comparison)
    write_json(report_path / "experiment.json", {**provenance, "tasks": results})
    print(f"Completed 12 model/task comparisons: {report_path.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
