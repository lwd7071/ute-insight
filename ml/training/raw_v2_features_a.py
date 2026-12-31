"""Confirm additional NB/KNN feature configurations on locked Raw V2 Train groups."""
import argparse
from pathlib import Path
from uuid import uuid4

import numpy as np

from ml.preprocessing.data import ROOT, digest, entity_id, read_csv, write_csv, write_json
from ml.preprocessing.feature_pipeline import META
from ml.preprocessing.text import independent_seed, load_dictionary, normalize
from ml.preprocessing.verify import build_cv
from ml.training.config import registries
from ml.training.data import index_unique, require
from ml.training.raw_v2_a import METRICS, MODELS, audit_partition, class_detail, same_as_baseline, task_items
from ml.training.raw_v2_data_a import LOCAL, REPORT, assert_no_crossing, fingerprint, read_json
from ml.training.raw_v2_tuning_a import (
    evaluate_trial, prepare_cv, read_partition, save_winner, snapshot_inputs, with_parent,
)

FEATURES = ("tfidf_char", "tfidf_hybrid", "tfidf_meta")
SELECTION = "Highest original-fold mean Macro F1; switch only if the challenger also gains on alternate Train folds."


def items(partition, task, feature, seed_dictionary):
    kind = task["entity"]
    prepared = task_items(partition[kind], task)
    rows = index_unique(partition[kind], lambda row: entity_id(kind, row))
    for item in prepared:
        source = rows[item["entity_id"]]
        item.update({field: source[field] for field in META})
        if feature["variant"] == "teencode":
            item["text_clean"] = normalize(item["text_basic"], seed_dictionary)[0]
    if feature["context"]:
        prepared = with_parent(prepared, partition["post"])
        if feature["variant"] == "teencode":
            for item in prepared:
                item["post_text_clean"] = normalize(item["post_text_basic"], seed_dictionary)[0]
    return prepared


def grid(task_id, anchor, protocol):
    base = {**protocol["baseline"], "context": anchor["context"]}
    yield base
    for feature_id in FEATURES:
        yield {**base, "feature_id": feature_id}
    if task_id.endswith("_sentiment"):
        yield {**base, "feature_id": "tfidf_hybrid", "variant": "teencode"}
    if task_id == "comment_role":
        yield {**base, "feature_id": "tfidf_hybrid", "context": not base["context"]}


def key(feature):
    return feature["feature_id"], feature["variant"], feature["context"]


def assignments(rows, task_id):
    return index_unique((row for row in rows if row["task_id"] == task_id), lambda row: row["entity_id"])


def partition_signature(entries):
    return {frozenset(eid for eid, row in entries.items() if row["cv_validation_fold"] == str(fold))
            for fold in range(3)}


def score_folds(model_id, model, config, task, matrices, protocol):
    results = [evaluate_trial(model_id, model, config, task, matrix, protocol) for matrix in matrices]
    scores = [result[2]["macro_f1"] for result in results]
    return {
        "mean_macro_f1": float(np.mean(scores)), "std_macro_f1": float(np.std(scores)), "fold_macro_f1": scores,
    }, [row for result in results for row in result[3]]


def prepare_round(tasks, models, protocol, train, cv_rows, plan, seed_dictionary, output):
    alt_rows = []
    for kind, rows in train.items():
        new_rows, _ = build_cv(rows, kind)
        alt_rows.extend(new_rows)
    confirmation_manifest = output / "confirmation_cv_manifest.csv"
    write_csv(confirmation_manifest, alt_rows)
    alt_rows = read_csv(confirmation_manifest)
    selected, trials, audits, errors = {}, [], {}, {}
    for task_id, task in tasks.items():
        original = assignments(cv_rows, task_id)
        alternate = assignments(alt_rows, task_id)
        require(partition_signature(original) != partition_signature(alternate),
                "Confirmation folds unexpectedly match the original folds")
        selected[task_id], audits[task_id], errors[task_id] = {}, [], {}
        cache = {}
        for model_id in MODELS:
            anchor = plan[task_id][model_id]["cv_winner"]
            entries = []
            for feature in grid(task_id, anchor, protocol):
                index = ("original", key(feature))
                if index not in cache:
                    cache[index], checks = prepare_cv(items(train, task, feature, seed_dictionary), original,
                                                      task, feature["context"], protocol, feature=feature)
                    audits[task_id].extend({"cv": "original", "feature": feature, **row} for row in checks)
                scores, _ = score_folds(model_id, models[model_id], anchor, task, cache[index], protocol)
                entries.append({"feature": feature, **scores})
                trials.append({"task_id": task_id, "model_id": model_id, "cv": "original", "feature": feature, **scores})
            incumbent = entries[0]
            np.testing.assert_array_equal(incumbent["fold_macro_f1"], anchor["fold_macro_f1"])
            challenger = max(entries[1:], key=lambda row: (row["mean_macro_f1"], -row["std_macro_f1"]))
            confirmation, predictions = {}, {}
            for name, trial in (("incumbent", incumbent), ("challenger", challenger)):
                feature = trial["feature"]
                index = ("alternate", key(feature))
                if index not in cache:
                    cache[index], checks = prepare_cv(items(train, task, feature, seed_dictionary), alternate,
                                                      task, feature["context"], protocol, feature=feature)
                    audits[task_id].extend({"cv": "alternate", "feature": feature, **row} for row in checks)
                scores, predictions[name] = score_folds(model_id, models[model_id], anchor, task, cache[index], protocol)
                confirmation[name] = scores
                trials.append({"task_id": task_id, "model_id": model_id, "cv": "alternate", "feature": feature, **scores})
            keep = (challenger["mean_macro_f1"] > incumbent["mean_macro_f1"]
                    and confirmation["challenger"]["mean_macro_f1"] > confirmation["incumbent"]["mean_macro_f1"])
            choice = "challenger" if keep else "incumbent"
            selected[task_id][model_id] = {
                "model_config": anchor, "incumbent": incumbent, "challenger": challenger,
                "confirmation": confirmation, "selected": choice,
            }
            errors[task_id][model_id] = index_unique(
                (row for row in predictions[choice] if row["predicted_label"] != row["true_label"]),
                lambda row: row["entity_id"],
            )
            print(f"{task_id} {model_id}: {challenger['feature']['feature_id']} alternate CV "
                  f"{confirmation['incumbent']['mean_macro_f1']:.4f} -> "
                  f"{confirmation['challenger']['mean_macro_f1']:.4f}; {choice}", flush=True)
    return selected, trials, audits, errors


def score_validation(tasks, models, protocol, train, val, raw_texts, reference, tuning, selected, seed_dictionary, output):
    comparisons, classes, all_metrics = [], [], {}
    for task_id, task in tasks.items():
        kind = task["entity"]
        prior = reference["tasks"][task_id]
        require(fingerprint(val[kind]) == prior["validation_rows_sha256"], "Validation fingerprint changed")
        prepared = {}
        all_metrics[task_id] = {}
        for model_id, selection in selected[task_id].items():
            all_metrics[task_id][model_id] = {}
            incumbent = tuning["validation"][task_id]["models"][model_id]["cv_winner"]["validation"]
            for arm in ("incumbent", "challenger"):
                feature = selection[arm]["feature"]
                index = key(feature)
                if index not in prepared:
                    fit = items(train, task, feature, seed_dictionary)
                    held = items(val, task, feature, seed_dictionary)
                    matrix, audit = audit_partition(fit, held, task, feature)
                    require(audit["fit_ids_sha256"] == prior["v2_final_fit_audit"]["fit_ids_sha256"]
                            and audit["held_ids_sha256"] == prior["v2_final_fit_audit"]["held_ids_sha256"],
                            "V2 training or Validation IDs changed")
                    prepared[index] = matrix, audit
                matrix, audit = prepared[index]
                fitted = evaluate_trial(model_id, models[model_id], selection["model_config"], task, matrix, protocol)
                metrics = fitted[2]
                if arm == "incumbent":
                    same_as_baseline(metrics, incumbent)
                detail = {"validation": metrics, "feature_audit": audit}
                if arm == selection["selected"]:
                    held = matrix["held"]
                    detail["artifact"] = save_winner(
                        output, task_id, model_id, models[model_id], task, seed_dictionary, feature["context"], fitted,
                        [raw_texts[kind][row["entity_id"]] for row in held],
                        [raw_texts["post"][row["post_id"]] for row in held],
                    )
                all_metrics[task_id][model_id][arm] = detail
                comparisons.append({
                    "task_id": task_id, "model_id": model_id, "arm": arm,
                    "cv_selected": arm == selection["selected"], **feature,
                    "validation_count": metrics["evaluation_count"],
                    "original_cv_macro_f1": selection[arm]["mean_macro_f1"],
                    "alternate_cv_macro_f1": selection["confirmation"][arm]["mean_macro_f1"],
                    **{metric: metrics[metric] for metric in METRICS},
                    **{f"delta_{metric}": metrics[metric] - incumbent[metric] for metric in METRICS},
                })
                for label in task["labels"]:
                    classes.append({
                        "task_id": task_id, "model_id": model_id, "arm": arm,
                        "cv_selected": arm == selection["selected"], "label": label,
                        "train_support": audit["fit_class_support"][label], **class_detail(metrics, label),
                    })
        print(f"Validation complete: {task_id}", flush=True)
    return comparisons, classes, all_metrics


def write_review_queue(output, errors, train, tasks):
    queue = []
    for task_id, by_model in errors.items():
        task = tasks[task_id]
        rows = index_unique(train[task["entity"]], lambda row: entity_id(task["entity"], row))
        for eid in by_model["naive_bayes"].keys() & by_model["knn"].keys():
            nb, knn = by_model["naive_bayes"][eid], by_model["knn"][eid]
            require(nb["true_label"] == knn["true_label"] == rows[eid][task["target"]], "Review label mismatch")
            queue.append({
                "task_id": task_id, "entity_id": eid, "post_id": rows[eid]["post_id"],
                "split_group_id": rows[eid]["split_group_id"], "existing_label": nb["true_label"],
                "nb_oof_label": nb["predicted_label"], "knn_oof_label": knn["predicted_label"],
            })
    queue.sort(key=lambda row: (row["task_id"], row["split_group_id"], row["entity_id"]))
    write_csv(output / "train_review_queue.csv", queue)
    return len(queue)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-report", required=True, type=Path)
    args = parser.parse_args()
    tuning_path = args.tuning_report.resolve()
    tuning = read_json(tuning_path)
    baseline_path = ROOT / tuning["v2_baseline_report"]
    require(digest(baseline_path) == tuning["v2_baseline_report_sha256"], "Baseline report changed")
    reference = read_json(baseline_path)
    tasks, models, protocol = registries()
    require(not protocol["test"]["enabled"] and not tuning["test_evaluated"]
            and tuning["dataset_version"] == reference["dataset_version"]
            and protocol["baseline"] == reference["baseline_protocol"], "Protocol or Test lock changed")
    source = (ROOT / reference["local_artifact_dir"]).resolve()
    require(source.is_relative_to(LOCAL.resolve()), "Expected the local V2 snapshot")
    digests = snapshot_inputs(reference, source)
    plan_path = ROOT / tuning["local_artifact_dir"] / "cv_selection.json"
    require(digest(plan_path) == tuning["selection_sha256"], "Previous CV plan changed")
    plan = read_json(plan_path)["arms"]
    for path in [plan_path, tuning_path, baseline_path, *(ROOT / p for p in tuning["source_sha256"] if p.startswith("configs/"))]:
        sha = tuning["source_sha256"].get(path.relative_to(ROOT).as_posix(), digest(path))
        require(digest(path) == sha, "Previous experiment configuration changed")
        digests[path] = sha
    metadata_path = ROOT / "configs/features.yaml"
    digests[metadata_path] = digest(metadata_path)
    manifest = index_unique(read_csv(source / "split_manifest_train_validation.csv"),
                            lambda row: (row["entity_type"], row["entity_id"]))
    require(all(row["split"] in {"train", "validation"} for row in manifest.values()), "Unexpected V2 split")
    assert_no_crossing(manifest.values())
    train = read_partition(source, manifest, "train")
    dictionary = independent_seed(load_dictionary(ROOT / "configs/teencode.json"))
    batch = uuid4().hex
    output = LOCAL / "features" / batch
    selected, trials, audits, review = prepare_round(
        tasks, models, protocol, train, read_csv(source / "cv_manifest.csv"), plan, dictionary, output,
    )
    require(sum(map(len, selected.values())) == 12 and len(trials) == 78, "Incomplete feature trials")
    frozen = output / "cv_selection.json"
    write_json(frozen, {"selection_rule": SELECTION, "results": selected})
    frozen_digest = digest(frozen)
    review_count = write_review_queue(output, review, train, tasks)

    val = read_partition(source, manifest, "validation")
    raw_texts = {
        kind: {entity_id(kind, row): row["text"] for row in read_csv(source / "raw" / f"{stem}.csv")
               if manifest.get((kind, entity_id(kind, row)), {}).get("split") == "validation"}
        for kind, stem in (("post", "posts"), ("comment", "comments"))
    }
    comparisons, classes, validation = score_validation(
        tasks, models, protocol, train, val, raw_texts, reference, tuning, selected, dictionary, output / "models",
    )
    require(digest(frozen) == frozen_digest and all(digest(path) == sha for path, sha in digests.items()),
            "Inputs or CV selection changed")
    report_dir = REPORT / "features" / batch
    write_csv(report_dir / "validation_comparison.csv", comparisons)
    write_csv(report_dir / "validation_per_class.csv", classes)
    write_csv(report_dir / "cv_trials.csv", [
        {"task_id": row["task_id"], "model_id": row["model_id"], "cv": row["cv"], **row["feature"],
         "mean_macro_f1": row["mean_macro_f1"], "std_macro_f1": row["std_macro_f1"],
         **{f"fold_{i}_macro_f1": score for i, score in enumerate(row["fold_macro_f1"])}}
        for row in trials
    ])
    write_json(report_dir / "experiment.json", {
        "dataset_version": reference["dataset_version"], "tuning_report": tuning_path.relative_to(ROOT).as_posix(),
        "test_evaluated": False, "selection_rule": SELECTION, "selection_sha256": frozen_digest,
        "train_review_count": review_count, "local_artifact_dir": output.relative_to(ROOT).as_posix(),
        "alternate_cv_manifest_sha256": digest(output / "confirmation_cv_manifest.csv"),
        "source_sha256": {path.relative_to(ROOT).as_posix(): sha for path, sha in digests.items()},
        "cv_estimator_fits": len(trials) * 3, "cv_feature_audits": audits, "selection": selected,
        "validation": validation,
    })
    print(f"Completed feature confirmation: {report_dir.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
