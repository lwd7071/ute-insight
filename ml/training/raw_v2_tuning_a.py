"""Fold-local imbalance, parent context and tuning on the locked Raw V2 snapshot."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np

from ml.inference.core import predict_rows
from ml.preprocessing.data import ROOT, digest, entity_id, read_csv, write_csv, write_json
from ml.preprocessing.text import load_dictionary
from ml.training.config import default_params, estimator_factory, registries
from ml.training.data import index_unique, require
from ml.training.raw_v2_a import METRICS, MODELS, audit_partition, class_detail, same_as_baseline, task_items
from ml.training.raw_v2_data_a import LOCAL, REPORT, assert_no_crossing, fingerprint, read_json
from ml.training.runner import evaluate_prepared
from ml.training.tuning_a import POLICIES, audit_estimator, candidates, rank

SELECTION = "Highest mean 3-fold Macro F1; tie by lower SD, then no balancing, then no context, then candidate ID"


def snapshot_inputs(reference, source):
    paths = {
        source / relative: sha for relative, sha in reference["v2_file_sha256"].items()
        if relative in {"raw/posts.csv", "raw/comments.csv", "processed/posts.csv", "processed/comments.csv",
                        "split_manifest_train_validation.csv", "cv_manifest.csv"}
    }
    require(len(paths) == 6, "Incomplete V2 input fingerprint")
    paths.update({ROOT / relative: sha for relative, sha in reference["source_sha256"].items()})
    require(all(digest(path) == sha for path, sha in paths.items()), "V2 or locked source fingerprint changed")
    return paths


def read_partition(source, manifest, split):
    partition = {}
    for kind, stem in (("post", "posts"), ("comment", "comments")):
        with (source / "processed" / f"{stem}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["split"] == split]
        index = index_unique(rows, lambda row: entity_id(kind, row))
        expected = {eid: row for (entity, eid), row in manifest.items() if entity == kind and row["split"] == split}
        require(set(index) == set(expected), "Processed partition differs from manifest")
        require(all(all(row[field] == expected[eid][field] for field in ("post_id", "split_group_id", "split"))
                    for eid, row in index.items()), "Processed group or parent changed")
        partition[kind] = rows
    return partition


def with_parent(items, posts):
    parents = index_unique(posts, lambda row: row["post_id"])
    joined = []
    for item in items:
        parent = parents[item["post_id"]]
        require(item["split"] == parent["split"] and item["split_group_id"] == parent["split_group_id"],
                "Parent context crosses split or group")
        joined.append({**item, "post_text_basic": parent["text_basic"]})
    return joined


def prepare_cv(train, assignments, task, context, protocol, *, feature=None):
    require(set(assignments) == {row["entity_id"] for row in train}, "V2 CV IDs differ from Train")
    groups = defaultdict(set)
    for row in train:
        entry = assignments[row["entity_id"]]
        require(entry["entity_type"] == task["entity"] and entry["split_group_id"] == row["split_group_id"]
                and entry["cv_validation_fold"] in {"0", "1", "2"}, "Invalid V2 CV assignment")
        groups[row["split_group_id"]].add(entry["cv_validation_fold"])
    require(all(len(folds) == 1 for folds in groups.values()), "V2 CV group crosses folds")
    prepared, audits = [], []
    for fold in range(protocol["cv"]["folds"]):
        fit, held = [], []
        for row in train:
            if assignments[row["entity_id"]]["cv_validation_fold"] == str(fold):
                held.append({**row, "split": "cv_validation"})
            else:
                fit.append(row)
        feature = feature or protocol["baseline"]
        matrix, audit = audit_partition(fit, held, task, {**feature, "context": context})
        prepared.append(matrix)
        audits.append({"fold": fold, "context": context, **audit})
    return prepared, audits


def choice_key(trial):
    mean, sd, imbalance, candidate = rank(trial)
    return mean, sd, imbalance, trial["context"], candidate


def evaluate_trial(model_id, model, candidate, task, matrix, protocol):
    factory = estimator_factory(model_id, {model_id: model})
    seed = protocol["seed"]
    transformer, estimator, metrics, predictions = evaluate_prepared(
        factory, candidate["params"], seed, task, matrix, score_type=model["score_type"],
        imbalance=candidate["imbalance"],
    )
    audit_estimator(model_id, estimator, matrix, candidate["imbalance"], seed, metrics["imbalance_adjustment"])
    require([row["entity_id"] for row in predictions] == [row["entity_id"] for row in matrix["held"]],
            "Scoring IDs differ from held-out partition")
    return transformer, estimator, metrics, predictions


def fit_cv(tasks, models, protocol, train_data, cv_rows):
    results, trials, audit = {}, [], {}
    for task_id, task in tasks.items():
        train = task_items(train_data[task["entity"]], task)
        context_modes = [False, True] if task_id == "comment_role" else [False]
        matrices, audit[task_id] = {}, []
        assignments = index_unique((row for row in cv_rows if row["task_id"] == task_id),
                                   lambda row: row["entity_id"])
        for context in context_modes:
            items = with_parent(train, train_data["post"]) if context else train
            matrices[context], checks = prepare_cv(items, assignments, task, context, protocol)
            audit[task_id].extend(checks)
        selected = {}
        for model_id in MODELS:
            model_trials = []
            grid = list(candidates(model_id))
            require(len(grid) <= protocol["cv"]["max_trials_per_model_task"], "Per-context CV budget exceeded")
            for context, folds in matrices.items():
                for candidate in grid:
                    metrics = [evaluate_trial(model_id, models[model_id], candidate, task, matrix, protocol)[2]
                               for matrix in folds]
                    scores = [row["macro_f1"] for row in metrics]
                    model_trials.append({
                        **candidate, "context": context, "cv_macro_f1_mean": float(np.mean(scores)),
                        "cv_macro_f1_std": float(np.std(scores)), "fold_macro_f1": scores,
                        "fold_adjustment": [row["imbalance_adjustment"] for row in metrics],
                    })
            plain = [trial for trial in model_trials if not trial["context"]]
            default = default_params(ROOT, model_id)
            balanced = POLICIES[model_id][1]
            arms = {
                "baseline_v2": next(t for t in plain if t["params"] == default and t["imbalance"] == "none"),
                "balance_only": next(t for t in plain if t["params"] == default and t["imbalance"] == balanced),
                "tuned_unbalanced": min((t for t in plain if t["imbalance"] == "none"), key=choice_key),
                "tuned_balanced": min((t for t in plain if t["imbalance"] == balanced), key=choice_key),
                "cv_winner": min(model_trials, key=choice_key),
            }
            if task_id == "comment_role":
                arms["tuned_without_context"] = min(plain, key=choice_key)
                arms["tuned_with_context"] = min((t for t in model_trials if t["context"]), key=choice_key)
                winner = arms["cv_winner"]
                arms["context_toggle_same_config"] = next(
                    t for t in model_trials if t["candidate_id"] == winner["candidate_id"]
                    and t["context"] != winner["context"]
                )
            selected[model_id] = arms
            trials.extend({"task_id": task_id, "model_id": model_id, **trial} for trial in model_trials)
            winner = arms["cv_winner"]
            print(f"CV {task_id:18} {model_id:12} {len(model_trials):2} trials, "
                  f"F1={winner['cv_macro_f1_mean']:.4f}, {winner['imbalance']}, context={winner['context']}",
                  flush=True)
        results[task_id] = selected
    return results, trials, audit


def save_winner(output, task_id, model_id, model, task, dictionary, context, fitted, texts, post_texts):
    transformer, estimator, _, predictions = fitted
    bundle = {
        "features": transformer, "estimator": estimator, "dictionary": dictionary,
        "task_id": task_id, "model_id": model_id, "labels": task["labels"], "score_type": model["score_type"],
    }
    path = output / model_id / task_id / "pipeline.joblib"
    path.parent.mkdir(parents=True)
    joblib.dump(bundle, path, compress=3)
    reloaded = predict_rows(joblib.load(path), texts, post_texts if context else None)
    np.testing.assert_array_equal([row["label"] for row in reloaded], [row["predicted_label"] for row in predictions])
    np.testing.assert_allclose([row["score_value"] for row in reloaded], [row["score_value"] for row in predictions])
    write_csv(path.with_name("predictions.csv"), predictions)
    return {"sha256": digest(path), "path": path.relative_to(ROOT).as_posix(), "inference_replay_passed": True}


def evaluate_validation(tasks, models, protocol, reference, train, val, raw_texts, selected, output):
    comparison, classes, details = [], [], {}
    dictionary = load_dictionary(ROOT / "configs/teencode.json")
    for task_id, task in tasks.items():
        kind = task["entity"]
        fit, held = task_items(train[kind], task), task_items(val[kind], task)
        require(len(held) == (141 if kind == "post" else 475), "Unexpected Validation count")
        prior = reference["tasks"][task_id]
        require(fingerprint(val[kind]) == prior["validation_rows_sha256"], "Validation content or row order changed")
        text = [raw_texts[kind][row["entity_id"]] for row in held]
        post_text = [raw_texts["post"][row["post_id"]] for row in held]
        contexts = {arm["context"] for arms in selected[task_id].values() for arm in arms.values()}
        prepared, audits = {}, {}
        for context in sorted(contexts):
            ctx_fit = with_parent(fit, train["post"]) if context else fit
            ctx_held = with_parent(held, val["post"]) if context else held
            matrix, audit = audit_partition(ctx_fit, ctx_held, task, {**protocol["baseline"], "context": context})
            require(audit["fit_ids_sha256"] == prior["v2_final_fit_audit"]["fit_ids_sha256"]
                    and audit["held_ids_sha256"] == prior["v2_final_fit_audit"]["held_ids_sha256"],
                    "Training or Validation IDs differ from V2 baseline")
            prepared[context], audits[str(context)] = matrix, audit
        task_details = {}
        for model_id, arms in selected[task_id].items():
            cached = {}
            baseline = prior["v2_validation"][model_id]
            task_details[model_id] = {}
            for name, candidate in arms.items():
                context = candidate["context"]
                key = (candidate["candidate_id"], context)
                if key not in cached:
                    cached[key] = evaluate_trial(model_id, models[model_id], candidate, task, prepared[context], protocol)
                fitted = cached[key]
                metrics = fitted[2]
                if name == "baseline_v2":
                    same_as_baseline(metrics, baseline)
                    archived_cv = [fold["models"][model_id]["macro_f1"] for fold in prior["v2_cv"]]
                    np.testing.assert_array_equal(candidate["fold_macro_f1"], archived_cv)
                detail = {"configuration": candidate, "validation": metrics}
                if name == "cv_winner":
                    detail["artifact"] = save_winner(
                        output, task_id, model_id, models[model_id], task, dictionary, context, fitted, text, post_text,
                    )
                task_details[model_id][name] = detail
                entry = {
                    "task_id": task_id, "model_id": model_id, "arm": name,
                    "context": context, "imbalance": candidate["imbalance"],
                    "params": json.dumps(candidate["params"], sort_keys=True),
                    "cv_macro_f1": candidate["cv_macro_f1_mean"], "validation_count": len(held),
                }
                for metric in METRICS:
                    entry[metric] = metrics[metric]
                    entry[f"delta_{metric}_vs_baseline"] = metrics[metric] - baseline[metric]
                comparison.append(entry)
                for label in task["labels"]:
                    base_counts = class_detail(baseline, label)
                    classes.append({
                        "task_id": task_id, "model_id": model_id, "arm": name, "label": label,
                        "train_support": audits[str(context)]["fit_class_support"][label],
                        **class_detail(metrics, label),
                        **{f"baseline_{k}": v for k, v in base_counts.items() if k != "support"},
                    })
        details[task_id] = {"validation_audit": audits, "models": task_details}
        print(f"Validation {task_id}: reproduced both baselines and evaluated frozen arms", flush=True)
    return comparison, classes, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", type=Path, required=True, help="Raw V2 baseline experiment.json")
    args = parser.parse_args()
    baseline_path = args.baseline_report.resolve()
    baseline_digest = digest(baseline_path)
    reference = read_json(baseline_path)
    tasks, models, protocol = registries()
    require(not protocol["test"]["enabled"] and reference["test_evaluated"] is False
            and reference["baseline_protocol"] == protocol["baseline"] and protocol["cv"]["folds"] == 3,
            "Test lock or baseline protocol mismatch")
    require(all(default_params(ROOT, model) == reference["model_parameters"][model] for model in MODELS),
            "Model defaults differ from V2 baseline")
    source = (ROOT / reference["local_artifact_dir"]).resolve()
    require(source.is_relative_to(LOCAL.resolve()), "Expected local Raw V2 artifact directory")
    digests = snapshot_inputs(reference, source)
    config_paths = [ROOT / "configs" / name for name in ("experiments.yaml", "tasks.yaml", "models.yaml",
                                                        "models/knn.yaml", "models/naive_bayes.yaml")]
    digests.update({path: digest(path) for path in config_paths})
    manifest = index_unique(read_csv(source / "split_manifest_train_validation.csv"),
                            lambda row: (row["entity_type"], row["entity_id"]))
    locked = index_unique(read_csv(ROOT / "data/splits/split_manifest.csv"),
                          lambda row: (row["entity_type"], row["entity_id"]))
    require(all(row["split"] in {"train", "validation"} for row in manifest.values()), "Non-allowed split in V2")
    require({key: row for key, row in manifest.items() if key in locked}
            == {key: row for key, row in locked.items() if row["split"] != "test"}, "Locked V1 membership changed")
    require(all(row["split"] == "train" for key, row in manifest.items() if key not in locked),
            "New V2 row outside Train")
    assert_no_crossing(manifest.values())
    train = read_partition(source, manifest, "train")
    selected, trials, cv_audits = fit_cv(tasks, models, protocol, train, read_csv(source / "cv_manifest.csv"))
    require(len(selected) == 6 and len(trials) == 336 and sum(map(len, cv_audits.values())) == 21,
            "Incomplete tuning grid")
    batch = uuid4().hex
    output = LOCAL / "tuning" / batch
    plan = output / "cv_selection.json"
    write_json(plan, {"selection_rule": SELECTION, "arms": selected})
    plan_digest = digest(plan)

    val = read_partition(source, manifest, "validation")
    raw_texts = {
        kind: {entity_id(kind, row): row["text"] for row in read_csv(source / "raw" / f"{stem}.csv")
               if manifest.get((kind, entity_id(kind, row)), {}).get("split") == "validation"}
        for kind, stem in (("post", "posts"), ("comment", "comments"))
    }
    comparison, classes, validation = evaluate_validation(
        tasks, models, protocol, reference, train, val, raw_texts, selected, output,
    )
    require(sum(row["arm"] == "cv_winner" for row in comparison) == 12, "Incomplete winner evaluation")
    require(digest(plan) == plan_digest and digest(baseline_path) == baseline_digest
            and all(digest(path) == sha for path, sha in digests.items()), "Input or selection changed")
    report = REPORT / "tuning" / batch
    write_csv(report / "validation_comparison.csv", comparison)
    write_csv(report / "validation_per_class.csv", classes)
    write_csv(report / "cv_trials.csv", [
        {k: v for k, v in trial.items() if k not in {"fold_macro_f1", "fold_adjustment", "params"}}
        | {"params": json.dumps(trial["params"], sort_keys=True)}
        | {f"fold_{i}_macro_f1": score for i, score in enumerate(trial["fold_macro_f1"])}
        for trial in trials
    ])
    write_json(report / "experiment.json", {
        "dataset_version": reference["dataset_version"],
        "v2_baseline_report": baseline_path.relative_to(ROOT).as_posix(),
        "v2_baseline_report_sha256": baseline_digest,
        "source_sha256": {path.relative_to(ROOT).as_posix(): sha for path, sha in digests.items()},
        "seed": protocol["seed"], "selection_rule": SELECTION, "selection_sha256": plan_digest,
        "local_artifact_dir": output.relative_to(ROOT).as_posix(), "test_evaluated": False,
        "trial_count": len(trials), "audited_cv_estimator_fits": len(trials) * 3,
        "cv_feature_audits": cv_audits, "cv_trials": trials, "validation": validation,
    })
    print(f"Completed and verified: {report.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
