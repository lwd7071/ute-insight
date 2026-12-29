"""Owner A controlled context experiment; also reusable for joint TCN checks."""
import json
from datetime import datetime, timezone
from uuid import uuid4

import joblib
import numpy as np

from ml.preprocessing.data import ROOT, digest, raw_hashes, read_csv, write_csv, write_json
from ml.preprocessing.feature_pipeline import META
from ml.preprocessing.text import normalize
from ml.preprocessing.verify import ORIGINAL_HASHES
from ml.evaluation.metrics import classification_metrics
from ml.training.baseline_a import audit_inputs
from ml.training.config import registries, estimator_factory
from ml.training.data import LockedDataset, require
from ml.training.feature_audit import audit_feature_bundle
from ml.training.feature_experiments_a import audit_metadata_sources
from ml.training.runner import prepare_partitions, evaluate_prepared, evaluate_scores, run
from ml.training.teencode_experiments_a import audit_seed_dictionary, audit_normalized_rows, transitions
from ml.training.tuning_a import audit_estimator

REPORTS = ROOT / "reports/models_a"
MODELS = ("naive_bayes", "knn")
COMMENT_TASKS = ("comment_role", "comment_sentiment", "comment_spam")
RULE = "highest mean Train CV Macro F1, then lower std, then context OFF"
PARENT_FIELDS = {"post_text_basic", "post_text_clean"}
SAFE_FIELDS = set(META) | {"entity_id", "post_id", "label", "split", "split_group_id", "text_basic", "text_clean"}


def load_report(name, dataset):
    path = REPORTS / name
    report = json.loads(path.read_text(encoding="utf-8"))
    require(all(report[k] == v for k, v in dataset.provenance.items()), f"Snapshot mismatch: {name}")
    require(all(digest(ROOT / p) == h for p, h in report.get("source_sha256", {}).items()), f"Source changed: {name}")
    return report, digest(path)


def audit_partition(dataset, task_id, task, fit, held, dictionary, *, fold, context):
    """Verify actual comment-task fold, parent provenance, field allowlist and text."""
    entity = task["entity"]
    expected = {eid for (kind, eid), r in dataset.manifest.items()
                if kind == entity and r["split"] in ({"train"} if fold is not None else {"train", "validation"})}
    ids = [r["entity_id"] for r in fit + held]
    require(len(ids) == len(set(ids)) and set(ids) == expected, "Partition ID coverage mismatch")
    require(not ({r["post_id"] for r in fit} & {r["post_id"] for r in held}), "Parent crosses heldout")
    require(not ({r["split_group_id"] for r in fit} & {r["split_group_id"] for r in held}), "Group crosses heldout")
    for rows, is_fit in ((fit, True), (held, False)):
        for r in rows:
            require(set(r) == SAFE_FIELDS | (PARENT_FIELDS if context else set()), "Unexpected feature source field")
            key = (entity, r["entity_id"])
            source = dataset.manifest[key]
            require(r["post_id"] == source["post_id"] and r["split_group_id"] == source["split_group_id"], "Row linkage mismatch")
            if fold is not None:
                entry = dataset.cv[task_id, r["entity_id"]]
                require(source["split"] == "train" and (int(entry["cv_validation_fold"]) != fold) == is_fit, "Wrong task CV fold")
                require(r["split"] == ("train" if is_fit else "cv_validation"), "Wrong fold role")
            else:
                require(r["split"] == source["split"] == ("train" if is_fit else "validation"), "Wrong outer partition")
            if context:
                key = ("post", r["post_id"])
                parent_manifest = dataset.manifest[key]
                parent = dataset.rows[key]
                require(parent_manifest["split"] == source["split"] and parent_manifest["split_group_id"] == source["split_group_id"], "Parent split/group mismatch")
                require(r["post_text_basic"] == parent["text_basic"], "Parent basic text mismatch")
                clean = normalize(parent["text_basic"], dictionary)[0]
                require(r["post_text_clean"] == clean, "Parent normalization mismatch")
        audit_normalized_rows(dataset, task, rows, dictionary, cv=fold is not None)
    return {"task_id": task_id, "fold": fold, "context": context, "row_count": len(ids),
            "parent_text_rows_verified": len(ids) if context else 0, "parent_group_overlap": 0,
            "gold_post_label_fields": 0, "test_ids": 0, "task_specific_fold_verified": fold is not None}


def audit_pair(basic, contextual):
    for a, b in zip(basic[:2], contextual[:2]):
        require(a == [{k: v for k, v in row.items() if k not in PARENT_FIELDS} for row in b], "Context changes comment rows or ordering")
    require(basic[2] == contextual[2], "Context changes dictionary")


def rank(trial):
    return (-trial["cv_macro_f1_mean"], trial["cv_macro_f1_std"], trial["context"])


def candidate(winner, variant, context):
    return {k: winner[k] for k in ("model_id", "task_id", "feature_id", "params", "imbalance")} | {"variant": variant, "context": context}


def audit_artifact(path, meta, dataset, task, spec):
    fit, held, dictionary = dataset.partitions(spec["task_id"], task, context=spec["context"])
    audit_partition(dataset, spec["task_id"], task, fit, held, dictionary, fold=None, context=spec["context"])
    require(all(meta[k] == v for k, v in dataset.provenance.items()) and meta["metrics"]["test"] is None, "Artifact provenance mismatch")
    require(meta["mode"] == "validation" and meta["feature_id"] == spec["feature_id"] and meta["hyperparameters"] == spec["params"] and meta["imbalance_policy"] == spec["imbalance"] and meta["context_required"] == spec["context"] and meta["teencode_enabled"] == (spec["variant"] == "teencode"), "Artifact config mismatch")
    require(digest(path / "pipeline.joblib") == meta["artifact_sha256"], "Artifact hash mismatch")
    bundle = joblib.load(path / "pipeline.joblib")
    require(bundle["dictionary"] == dictionary and bundle["model_id"] == spec["model_id"] and bundle["task_id"] == spec["task_id"] and bundle["labels"] == task["labels"], "Artifact identity/dictionary mismatch")
    tr, estimator = bundle["features"], bundle["estimator"]
    prepared = {"transformer": tr, "X_train": tr.transform(fit), "X_held": tr.transform(held), "y_train": np.asarray([r["label"] for r in fit])}
    audit = audit_feature_bundle(prepared, fit, held, feature_id=spec["feature_id"], variant=spec["variant"], context=spec["context"])
    audit_estimator(spec["model_id"], estimator, prepared, spec["imbalance"], meta["seed"], meta["metrics"]["validation"]["imbalance_adjustment"])
    pred = estimator.predict(prepared["X_held"])
    scores, spam = evaluate_scores(estimator, prepared["X_held"], pred, meta["score_type"])
    saved = read_csv(path / "predictions.csv")
    require([r["entity_id"] for r in saved] == [r["entity_id"] for r in held] and all(r["split"] == "validation" and r["true_label"] == h["label"] for r, h in zip(saved, held)), "Prediction split/labels mismatch")
    np.testing.assert_array_equal([r["predicted_label"] for r in saved], pred)
    np.testing.assert_allclose([float(r["score_value"]) for r in saved], scores)
    metrics = classification_metrics([r["label"] for r in held], pred, task["labels"], spam_scores=spam)
    require(all(meta["metrics"]["validation"][k] == v for k, v in metrics.items()), "Reload metrics mismatch")
    return {**audit, "run_id": meta["run_id"], "model_id": spec["model_id"], "task_id": spec["task_id"], "variant": spec["variant"], "context": spec["context"], "reload_metrics_match": True, "estimator_state_match": True, "test_ids": 0}, held, saved


def evaluate_cv(dataset, tasks, models, protocol, specs):
    trials, audits, oof = [], [], {}
    for spec in specs:
        model_id, task_id = spec["model_id"], spec["task_id"]
        task = tasks[task_id]
        metrics, held_rows, predictions = [], [], []
        for fold in range(3):
            fit, held, dictionary = dataset.partitions(task_id, task, fold=fold, context=spec["context"])
            if spec["context"]:
                audit_pair(dataset.partitions(task_id, task, fold=fold), (fit, held, dictionary))
            partition = audit_partition(dataset, task_id, task, fit, held, dictionary, fold=fold, context=spec["context"])
            seed_audit = audit_seed_dictionary(dataset.dictionary, dictionary)
            prepared = prepare_partitions(fit, held, feature_id=spec["feature_id"], variant=spec["variant"], context=spec["context"])
            feature = audit_feature_bundle(prepared, fit, held, feature_id=spec["feature_id"], variant=spec["variant"], context=spec["context"])
            _, estimator, m, pred = evaluate_prepared(estimator_factory(model_id, models), spec["params"], protocol["seed"], task, prepared, score_type=models[model_id]["score_type"], imbalance=spec["imbalance"])
            audit_estimator(model_id, estimator, prepared, spec["imbalance"], protocol["seed"], m["imbalance_adjustment"])
            require([x["entity_id"] for x in pred] == [x["entity_id"] for x in held] and all(x["split"] == "cv_validation" for x in pred), "CV predictions outside fold")
            metrics.append(m); held_rows.extend(held); predictions.extend(pred)
            audits.append({**spec, **partition, "feature": feature, "dictionary": seed_audit, "estimator_state_match": True})
        expected = {eid for (kind, eid), r in dataset.manifest.items() if kind == task["entity"] and r["split"] == "train"}
        ids = [r["entity_id"] for r in held_rows]
        require(len(ids) == len(expected) and set(ids) == expected, "OOF coverage mismatch")
        scores = [m["macro_f1"] for m in metrics]
        trial = {**spec, "cv_macro_f1_mean": float(np.mean(scores)), "cv_macro_f1_std": float(np.std(scores)), "fold_metrics": metrics}
        trials.append(trial); oof[model_id, task_id, spec["variant"], spec["context"]] = (held_rows, predictions)
        print(f"CV {model_id:12} {task_id:20} {spec['variant']:8} context={spec['context']} F1={trial['cv_macro_f1_mean']:.4f} audit PASS", flush=True)
    return trials, audits, oof


def validation(dataset, tasks, spec):
    path, meta = run(spec["model_id"], spec["task_id"], params=spec["params"], imbalance=spec["imbalance"], feature_id=spec["feature_id"], variant=spec["variant"], context=spec["context"])
    audit, rows, pred = audit_artifact(path, meta, dataset, tasks[spec["task_id"]], spec)
    result = {"run_id": meta["run_id"], "artifact_sha256": meta["artifact_sha256"], "metrics": meta["metrics"]["validation"]}
    print(f"VAL {spec['model_id']:12} {spec['task_id']:20} {spec['variant']:8} context={spec['context']} F1={result['metrics']['macro_f1']:.4f} audit PASS", flush=True)
    return result, audit, rows, pred


def provenance_sources():
    paths = ["ml/training/context_experiments_a.py", "ml/training/features.py", "ml/training/data.py", "ml/training/runner.py", "ml/training/feature_audit.py", "ml/training/imbalance.py", "ml/training/tuning_a.py", "ml/training/teencode_experiments_a.py", "ml/preprocessing/text.py", "ml/preprocessing/feature_pipeline.py", "configs/features.yaml", "configs/experiments.yaml", "configs/teencode.json"]
    return {p: digest(ROOT / p) for p in paths}


def main():
    tasks, models, protocol = registries(); dataset = LockedDataset(dataset_version=protocol["dataset_version"])
    require(protocol["cv"]["folds"] == 3 and protocol["test"]["enabled"] is False, "Unexpected CV/Test protocol")
    inputs = audit_inputs(dataset); metadata = audit_metadata_sources(dataset)
    feature, feature_hash = load_report("feature_experiment_report.json", dataset)
    tuning, tuning_hash = load_report("tuning_report.json", dataset)
    require(feature["tuning_report_sha256"] == tuning_hash, "Feature/tuning provenance mismatch")
    previous = {(r["model_id"], r["task_id"]): r for r in feature["results"]}
    require(len(previous) == 12, "Incomplete feature winners")
    specs = [candidate(previous[model_id, task_id]["winner"], "basic", context) for task_id in COMMENT_TASKS for model_id in MODELS for context in (False, True)]
    sources = provenance_sources()
    trials, audits, oof = evaluate_cv(dataset, tasks, models, protocol, specs)
    require(len(trials) == 12 and len(audits) == 36, "Incomplete context CV")
    batch_id = uuid4().hex
    pairs = [(trials[i], trials[i+1]) for i in range(0, len(trials), 2)]
    for off, on in pairs:
        old = previous[off["model_id"], off["task_id"]]["winner"]
        np.testing.assert_allclose([m["macro_f1"] for m in off["fold_metrics"]], [m["macro_f1"] for m in old["fold_metrics"]], atol=1e-12)
    selections = [{**{k: w[k] for k in ("model_id", "task_id", "context", "feature_id", "variant", "params", "imbalance")}} for w in (min(pair, key=rank) for pair in pairs)]
    snapshot = {"batch_id": batch_id, "created_at": datetime.now(timezone.utc).isoformat(), "selection_rule": RULE, "winners": selections}
    selection_path = ROOT / "artifacts/context_a" / batch_id / "cv_selection.json"
    write_json(selection_path, snapshot); selection_hash = digest(selection_path)
    results, summaries, val_audits = [], [], []
    for off, on in pairs:
        model_id, task_id = off["model_id"], off["task_id"]
        key = (model_id, task_id, "basic")
        rows, pred = oof[key + (False,)]; _, pred_on = oof[key + (True,)]
        off_val, off_audit, val_rows, off_pred = validation(dataset, tasks, off)
        on_val, on_audit, _, on_pred = validation(dataset, tasks, on)
        np.testing.assert_allclose(off_val["metrics"]["macro_f1"], previous[model_id, task_id]["validation"]["macro_f1"], atol=1e-12)
        val_audits.extend([off_audit, on_audit]); winner = min((off, on), key=rank)
        results.append({"model_id": model_id, "task_id": task_id, "off_cv": off, "on_cv": on, "selected_context": winner["context"], "validation": {"off": off_val, "on": on_val}, "cv_paired_transitions": transitions(rows, pred, pred_on), "validation_paired_transitions": transitions(val_rows, off_pred, on_pred), "test": None})
        a, b = off["cv_macro_f1_mean"], on["cv_macro_f1_mean"]
        c, d = off_val["metrics"]["macro_f1"], on_val["metrics"]["macro_f1"]
        summaries.append({"model_id": model_id, "task_id": task_id, "feature_id": off["feature_id"], "cv_off_macro_f1": a, "cv_on_macro_f1": b, "cv_delta": b-a, "selected_context": winner["context"], "validation_off_macro_f1": c, "validation_on_macro_f1": d, "validation_delta": d-c, "validation_off_run_id": off_val["run_id"], "validation_on_run_id": on_val["run_id"]})
    require(raw_hashes() == ORIGINAL_HASHES and LockedDataset(dataset_version=dataset.version).provenance == dataset.provenance and sources == provenance_sources() and digest(selection_path) == selection_hash and digest(REPORTS / "feature_experiment_report.json") == feature_hash and digest(REPORTS / "tuning_report.json") == tuning_hash, "Inputs changed during experiment")
    selected = {(s["model_id"], s["task_id"], s["context"]) for s in selections}
    write_csv(REPORTS / "context_trials.csv", [{**{k: v for k, v in t.items() if k not in {"fold_metrics", "params"}}, "params": json.dumps(t["params"], sort_keys=True), **{f"fold_{i}_macro_f1": m["macro_f1"] for i, m in enumerate(t["fold_metrics"])}, "selected": (t["model_id"], t["task_id"], t["context"]) in selected} for t in trials])
    write_csv(REPORTS / "context_summary.csv", summaries)
    write_json(REPORTS / "context_report.json", {**dataset.provenance, "batch_id": batch_id, "source_sha256": sources, "tuning_report_sha256": tuning_hash, "feature_report_sha256": feature_hash, "selection": snapshot, "selection_sha256": selection_hash, "trial_count": 12, "cv_fit_count": 36, "validation_fit_count": 12, "results": results, "limitations": ["Fixed feature winners, hyperparameters, balancing and teencode OFF", "Separate post text blocks, no parent metadata or labels; post blocks may dominate short comments", "CV selection is exploratory and conditional on previous tuning/feature selection; not independent Test evidence", "Test locked"]})
    write_json(REPORTS / "context_leakage.json", {"status": "pass", "batch_id": batch_id, **inputs, **metadata, **dataset.provenance, "raw_unchanged": True, "test_evaluated": False, "selection_frozen_before_validation": True, "comment_only_control_matches_feature": True, "cv_audits": audits, "cv_estimator_state_audits_passed": len(audits), "validation_artifact_audits": val_audits})
    print("12 context candidates, 36 CV fits, 12 Validation runs; PASS", flush=True)


if __name__ == "__main__":
    main()
