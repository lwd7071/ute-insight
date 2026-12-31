"""Refit fixed Member A configurations on V3 and isolate synthetic Comment Sentiment."""
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import numpy as np

from ml.preprocessing.data import ROOT, digest, entity_id, read_csv, write_csv, write_json
from ml.preprocessing.raw_v3_a import BASE, BASE_REPORT, LOCAL, RAW, REPORT
from ml.preprocessing.text import independent_seed, load_dictionary
from ml.training.config import registries
from ml.training.data import index_unique, require
from ml.training.raw_v2_a import METRICS, MODELS, audit_partition, class_detail
from ml.training.raw_v2_data_a import assert_no_crossing, fingerprint, read_json
from ml.training.raw_v2_features_a import items
from ml.training.raw_v2_tuning_a import evaluate_trial, read_partition, save_winner

APPEND = REPORT / "65e0dd3a17ea4d04840e19e65ee31b18/experiment.json"
V2_FEATURES = ROOT / "reports/models_a/raw_v2/features/e368c448d23a42d5b2f1d5a22e3fb18a/experiment.json"


def audit_inputs(*, include_validation=True):
    report = read_json(APPEND)
    require(report["raw_append_completed"] and not report["test_evaluated"], "Append must be committed with Test locked")
    synthetic = ROOT / report["local_artifacts"]
    real_path = ROOT / report["real_report"]
    real = read_json(real_path)
    source = ROOT / real["local_artifacts"]
    backup = ROOT / report["raw_append"]["backup_path"]
    raw = RAW["comment"]
    checks = {ROOT / path: sha for path, sha in real["input_sha256"].items()}
    checks[raw] = report["raw_append"]["sha256_after"]
    checks[backup] = report["raw_append"]["sha256_before"]
    for artifact, root in ((report, synthetic), (real, source)):
        checks.update({root / p: sha for p, sha in artifact["artifact_sha256"].items()})
    for path in APPEND, V2_FEATURES, real_path, BASE_REPORT, ROOT / "configs/models.yaml":
        checks[path] = digest(path)
    require(all(digest(p) == sha for p, sha in checks.items()), "Raw or artifact snapshot changed")
    original = backup.read_bytes()
    require(raw.read_bytes().startswith(original), "Raw prefix differs from backup bytes")
    synth_rows = read_csv(synthetic / "synthetic_raw.csv")
    raw_rows = read_csv(raw)
    all_ids = {row["comment_id"] for row in raw_rows}
    require(len(raw_rows) == len(all_ids) == 9734 and len(synth_rows) == 300
            and raw_rows[9434:] == synth_rows
            and sum(eid.startswith("SYN_") for eid in all_ids) == 300, "Raw append count or content mismatch")
    manifest_rows = read_csv(source / "manifest_train_validation.csv")
    manifest = index_unique(manifest_rows, lambda r: (r["entity_type"], r["entity_id"]))
    v2 = index_unique(read_csv(BASE / "split_manifest_train_validation.csv"),
                      lambda r: (r["entity_type"], r["entity_id"]))
    locked = index_unique(read_csv(ROOT / "data/splits/split_manifest.csv"),
                          lambda r: (r["entity_type"], r["entity_id"]))
    require(not {k for k, r in locked.items() if r["split"] == "test"} & manifest.keys()
            and all({k: manifest[key][k] for k in row} == row for key, row in v2.items()),
            "V2 or Test membership changed")
    assert_no_crossing([*manifest.values(), *(r for r in locked.values() if r["split"] == "test")])
    train = read_partition(source, manifest, "train")
    val = read_partition(source, manifest, "validation") if include_validation else None
    lineage = index_unique(read_csv(synthetic / "synthetic_lineage.csv"), lambda row: row["synthetic_id"])
    augmented_manifest = index_unique(read_csv(synthetic / "manifest_train_validation.csv"),
                                      lambda r: (r["entity_type"], r["entity_id"]))
    aug = read_csv(synthetic / "processed/comments.csv")
    added = [r for r in aug if r["is_synthetic"] == "1"]
    require([{k: v for k, v in r.items() if k != "is_synthetic"} for r in aug if r["is_synthetic"] == "0"]
            == read_csv(source / "processed/comments.csv"), "Augmented real rows changed")
    added_ids = {r["comment_id"] for r in added}
    require(set(lineage) == added_ids == {r["comment_id"] for r in synth_rows}, "Synthetic IDs differ")
    if val is not None:
        config = read_json(BASE_REPORT)
        for kind in ("post", "comment"):
            require(fingerprint(val[kind]) == config["tasks"][f"{kind}_sentiment"]["validation_rows_sha256"],
                    "Frozen Validation changed")
    for row, source_raw in zip(added, synth_rows):
        link = lineage[row["comment_id"]]
        origin = manifest["comment", link["source_entity_id"]]
        parent = manifest["post", row["post_id"]]
        processed = augmented_manifest["comment", row["comment_id"]]
        require(row["comment_id"] == source_raw["comment_id"] and row["created_at"] == source_raw["created_at"]
                and row["sentiment"] == source_raw["sentiment"] == "positive"
                and all(x["split"] == "train" and x["split_group_id"] == link["split_group_id"]
                        and x["post_id"] == link["post_id"] for x in (row, parent, origin, processed)),
                "Synthetic parent, source, text labels or split changed")
    return report, train, val, added, lineage, source, synthetic, checks


def cv_items(source, synthetic, lineage):
    result = defaultdict(dict)
    for row in read_csv(source / "cv_manifest.csv"):
        task, eid = row["task_id"], row["entity_id"]
        require(eid not in result[task], "Duplicate real CV ID")
        result[task][eid] = row
    for row in read_csv(BASE / "cv_manifest.csv"):
        require(row == result[row["task_id"]][row["entity_id"]], "A prior CV fold changed")
    extras = {}
    for row in read_csv(synthetic / "synthetic_cv_assignment.csv"):
        if row["task_id"] == "comment_sentiment":
            eid = row["entity_id"]
            origin = result["comment_sentiment"][lineage[eid]["source_entity_id"]]
            require(eid not in extras and row["eligible_for_cv_evaluation"] == "0"
                    and row["split_group_id"] == origin["split_group_id"]
                    and row["cv_validation_fold"] == origin["cv_validation_fold"], "Synthetic fold mismatch")
            extras[eid] = int(origin["cv_validation_fold"])
    require(set(extras) == set(lineage), "Incomplete synthetic CV assignment")
    return result, extras


def cv_run(task, model_id, spec, config, feature, fit, extra, assignments, extra_folds, protocol):
    result = []
    require(set(assignments) == {r["entity_id"] for r in fit}, "Incomplete real-fold coverage")
    for fold in range(protocol["cv"]["folds"]):
        train, held = [], []
        for row in fit:
            entry = assignments[row["entity_id"]]
            require(entry["split_group_id"] == row["split_group_id"], "Fold group mismatch")
            if int(entry["cv_validation_fold"]) == fold:
                held.append({**row, "split": "cv_validation"})
            else:
                train.append(row)
        chosen = [r for r in extra if extra_folds[r["entity_id"]] != fold]
        prepared, audit = audit_partition(train + chosen, held, task, feature)
        metrics = evaluate_trial(model_id, spec, config, task, prepared, protocol)[2]
        result.append({"fold": fold, "synthetic_fit": len(chosen), "synthetic_held": 0,
                       "audit": audit, "metrics": metrics})
    return result


def main():
    append, train, val, generated, lineage, real_source, synthetic_source, checks = audit_inputs()
    tasks, models, protocol = registries()
    require(not protocol["test"]["enabled"], "Test must remain locked")
    reference = read_json(V2_FEATURES)
    require(not reference["test_evaluated"], "Unexpected Test result in V2 comparator")
    v2_data = read_json(BASE_REPORT)
    selected = reference["selection"]
    assignments, synth_folds = cv_items(real_source, synthetic_source, lineage)
    dictionary = independent_seed(load_dictionary(ROOT / "configs/teencode.json"))
    raw_val = {
        kind: {entity_id(kind, r): r["text"] for r in read_csv(BASE / "raw" / f"{stem}.csv")
               if entity_id(kind, r) in {entity_id(kind, x) for x in val[kind]}}
        for kind, stem in (("post", "posts"), ("comment", "comments"))
    }
    batch = uuid4().hex
    local, report_dir = LOCAL / "training" / batch, REPORT / "training" / batch
    local.mkdir(parents=True)
    write_json(local / "frozen_v2_config.json", selected)
    frozen_sha = digest(local / "frozen_v2_config.json")
    results, summary, classes = {}, [], []
    for task_id, task in tasks.items():
        kind = task["entity"]
        results[task_id] = {}
        for model_id in MODELS:
            choice = selected[task_id][model_id]
            chosen = choice["selected"]
            config, feature = choice["model_config"], choice[chosen]["feature"]
            v2_result = reference["validation"][task_id][model_id][chosen]["validation"]
            raw_baseline_v2 = v2_data["tasks"][task_id]["v2_validation"][model_id]
            fit, held = [items(part, task, feature, dictionary) for part in (train, val)]
            from_text = [raw_val[kind][r["entity_id"]] for r in held]
            from_parent = [raw_val["post"][r["post_id"]] for r in held]
            arms = {"real_only": []}
            if task_id == "comment_sentiment":
                arms["real_plus_synthetic"] = items({"comment": generated, "post": train["post"]}, task, feature, dictionary)
            results[task_id][model_id] = {}
            for arm, extra in arms.items():
                cv = cv_run(task, model_id, models[model_id], config, feature, fit, extra,
                            assignments[task_id], synth_folds, protocol)
                prepared, audit = audit_partition(fit + extra, held, task, feature)
                require(audit["held_ids_sha256"] == v2_data["tasks"][task_id]["v2_final_fit_audit"]["held_ids_sha256"],
                        "Validation ID order changed")
                fitted = evaluate_trial(model_id, models[model_id], config, task, prepared, protocol)
                metrics = fitted[2]
                artifact = save_winner(local / arm, task_id, model_id, models[model_id], task, dictionary,
                                       feature["context"], fitted, from_text, from_parent)
                ref = v2_result if not extra else results[task_id][model_id]["real_only"]["validation"]
                result = {"task_id": task_id, "model_id": model_id, "arm": arm,
                          "feature_id": feature["feature_id"], "variant": feature["variant"], "context": feature["context"],
                          "imbalance": config["imbalance"], "real_train": len(fit), "synthetic_train": len(extra),
                          "validation_count": len(held),
                          "v2_same_config_cv_macro_f1": choice[chosen]["mean_macro_f1"],
                          "v3_cv_macro_f1": float(np.mean([x["metrics"]["macro_f1"] for x in cv])),
                          "comparison": "V2_same_config" if not extra else "V3_real_only"}
                for metric in METRICS:
                    result.update({metric: metrics[metric], f"reference_{metric}": ref[metric],
                                   f"delta_{metric}": metrics[metric] - ref[metric],
                                   f"v2_fixed_baseline_{metric}": raw_baseline_v2[metric]})
                summary.append(result)
                for label in task["labels"]:
                    classes.append({"task_id": task_id, "model_id": model_id, "arm": arm, "label": label,
                                    "fit_support": audit["fit_class_support"][label], **class_detail(metrics, label),
                                    **{f"reference_{key}": value for key, value in class_detail(ref, label).items()}})
                results[task_id][model_id][arm] = {"config": config, "feature": feature, "cv": cv, "validation": metrics,
                                                    "artifact": artifact, "validation_audit": audit}
            first, second = [results[task_id][model_id].get(arm) for arm in ("real_only", "real_plus_synthetic")]
            if second:
                require(all(x["audit"]["held_ids_sha256"] == y["audit"]["held_ids_sha256"]
                            for x, y in zip(first["cv"], second["cv"])), "Ablation CV holdout changed")
            print(f"{task_id}: {model_id} complete", flush=True)
    require(len(summary) == 14 and all(digest(p) == sha for p, sha in checks.items())
            and digest(local / "frozen_v2_config.json") == frozen_sha, "Run incomplete or snapshot changed")
    write_csv(report_dir / "validation_comparison.csv", summary)
    write_csv(report_dir / "validation_per_class.csv", classes)
    write_json(report_dir / "experiment.json", {
        "dataset_version": append["dataset_version"], "local_artifacts": local.relative_to(ROOT).as_posix(),
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha for p, sha in checks.items()},
        "v2_frozen_config_sha256": frozen_sha, "test_evaluated": False,
        "v2_feature_report": V2_FEATURES.relative_to(ROOT).as_posix(),
        "raw_append": append["raw_append"], "synthetic_source_groups": append["source_group_count"],
        "run_count": len(summary), "results": results,
    })
    print(report_dir.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
