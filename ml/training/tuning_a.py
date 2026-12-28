"""Owner A tuning: 3-fold locked grouped CV, then one Validation run per winner."""
from collections import Counter
from datetime import datetime, timezone
from itertools import product
from uuid import uuid4
import json
import joblib
import numpy as np
from scipy import sparse
from sklearn.base import clone
from ml.preprocessing.data import ROOT, digest, raw_hashes, read_csv, write_csv, write_json
from ml.preprocessing.verify import ORIGINAL_HASHES
from ml.training.config import registries, default_params, read_yaml, estimator_factory
from ml.training.data import LockedDataset, require
from ml.training.runner import prepare_partitions, evaluate_prepared, run, evaluate_scores
from ml.training.imbalance import training_adjustment
from ml.training.baseline_a import audit_inputs, sha_ids
from ml.evaluation.metrics import classification_metrics

POLICIES = {"naive_bayes": ("none", "balanced_sample_weight"), "knn": ("none", "capped_random_oversample")}
SELECTION_RULE = "maximum mean fold Macro F1; ties by lower std, then no imbalance, then candidate ID"


def candidates(model_id):
    cfg = read_yaml(ROOT / "configs/models" / f"{model_id}.yaml")
    keys = list(cfg["search_space"])
    for i, values in enumerate(product(*(cfg["search_space"][k] for k in keys))):
        params = cfg["baseline_params"] | dict(zip(keys, values))
        for policy_index, policy in enumerate(POLICIES[model_id]):
            yield {"candidate_id": f"{model_id}-{i:02d}-{policy_index}", "params": params, "imbalance": policy}


def rank(trial):
    return (-trial["cv_macro_f1_mean"], trial["cv_macro_f1_std"], trial["imbalance"] != "none", trial["candidate_id"])


def audit_features(prepared, fit, held):
    tr = prepared["transformer"]
    require(tr.field == "text_basic" and len(tr.blocks) == 1 and tr.scaler is None, "Unexpected feature configuration")
    field, vec = tr.blocks[0]
    require(field == "text_basic" and vec.analyzer == "word", "Unexpected vocabulary source")
    ref = clone(vec).fit([r[field] for r in fit])
    require(vec.vocabulary_ == ref.vocabulary_, "Vocabulary differs from fold Train-only refit")
    np.testing.assert_allclose(vec.idf_, ref.idf_)
    X = prepared["X_train"]
    np.testing.assert_allclose(vec.idf_, np.log((1 + len(fit)) / (1 + np.asarray(X.getnnz(axis=0)))) + 1)
    require(sparse.isspmatrix_csr(X) and (X.data >= 0).all(), "Bad sparse training data")
    require(not ({r["post_id"] for r in fit} & {r["post_id"] for r in held}), "Post overlap")
    require(not ({r["split_group_id"] for r in fit} & {r["split_group_id"] for r in held}), "Group overlap")
    return {"train_count": len(fit), "held_count": len(held), "train_ids_sha256": sha_ids(fit), "held_ids_sha256": sha_ids(held), "vocab_and_idf_train_only": True, "post_and_group_overlap": 0}


def audit_estimator(model_id, model, prepared, policy, seed, metric_adjustment):
    X, y, kwargs, indices, details = training_adjustment(prepared["X_train"], prepared["y_train"], policy, seed)
    require(metric_adjustment == details and np.all((indices >= 0) & (indices < len(prepared["y_train"]))), "Invalid adjustment provenance")
    if policy == "balanced_sample_weight":
        weights = kwargs["sample_weight"]
        counts = Counter(prepared["y_train"].tolist())
        np.testing.assert_allclose(weights, [len(y) / (len(counts) * counts[label]) for label in y])
    elif policy == "capped_random_oversample":
        counts = Counter(prepared["y_train"].tolist())
        require(np.array_equal(indices[:len(prepared["y_train"])], np.arange(len(prepared["y_train"]))), "Original Train samples not retained")
        require(dict(Counter(y.tolist())) == {c: min(max(counts.values()), 3*n) for c,n in counts.items()}, "Oversampling cap violated")
    if model_id == "naive_bayes":
        weights = kwargs.get("sample_weight", np.ones(len(y)))
        np.testing.assert_allclose(model.class_count_, [weights[y == c].sum() for c in model.classes_])
        expected = np.stack([np.asarray(X[y == c].multiply(weights[y == c, None]).sum(axis=0)).ravel() for c in model.classes_])
        np.testing.assert_allclose(model.feature_count_, expected, atol=1e-12)
    else:
        require(model.n_samples_fit_ == len(y) and sparse.issparse(model._fit_X) and model._fit_X.shape == X.shape, "KNN stored rows differ")
        np.testing.assert_allclose((model._fit_X-X).data, 0, atol=1e-12)
        np.testing.assert_array_equal(model.classes_[model._y], y)
    return True


def fit_trials(dataset, tasks, models, protocol):
    all_trials, selected, fold_audits = [], [], []
    seed = protocol["seed"]
    for task_id, task in tasks.items():
        folds = []
        outer_train = {eid for (kind,eid), row in dataset.manifest.items() if kind == task["entity"] and row["split"] == "train"}
        held_ids = []
        for fold in range(3):
            fit, held, dictionary = dataset.partitions(task_id, task, fold=fold)
            fit_ids, cv_ids = {r["entity_id"] for r in fit}, {r["entity_id"] for r in held}
            require(fit_ids | cv_ids == outer_train and not fit_ids & cv_ids and all(r["split"] == "cv_validation" for r in held), "CV outside locked Train")
            held_ids.extend(cv_ids)
            prepared = prepare_partitions(fit, held, feature_id="tfidf_word", variant="basic", context=False)
            audit = audit_features(prepared, fit, held)
            folds.append(prepared)
            fold_audits.append({"task_id": task_id, "fold": fold, **audit, "outer_validation_or_test_ids": 0})
        require(len(held_ids) == len(outer_train) and set(held_ids) == outer_train, "CV held rows are not exactly once")
        for model_id in POLICIES:
            factory = estimator_factory(model_id, models)
            trial_rows = []
            grid = list(candidates(model_id))
            require(len(grid) <= protocol["cv"]["max_trials_per_model_task"], "CV budget exceeded")
            for candidate in grid:
                metrics = []
                for fold, prepared in enumerate(folds):
                    _, estimator, m, pred = evaluate_prepared(factory, candidate["params"], seed, task, prepared, score_type=models[model_id]["score_type"], imbalance=candidate["imbalance"])
                    audit_estimator(model_id, estimator, prepared, candidate["imbalance"], seed, m["imbalance_adjustment"])
                    require([r["entity_id"] for r in pred] == [r["entity_id"] for r in prepared["held"]] and all(r["split"] == "cv_validation" for r in pred), "CV prediction outside fold")
                    metrics.append(m)
                scores = [m["macro_f1"] for m in metrics]
                trial = {"model_id": model_id, "task_id": task_id, **candidate, "cv_macro_f1_mean": float(np.mean(scores)), "cv_macro_f1_std": float(np.std(scores)), "fold_metrics": metrics, "fold_state_audits_passed": 3}
                trial_rows.append(trial)
            baseline = next(t for t in trial_rows if t["params"] == default_params(ROOT, model_id) and t["imbalance"] == "none")
            winner = min(trial_rows, key=rank)
            best_by_policy = {p: min((t for t in trial_rows if t["imbalance"] == p), key=rank) for p in POLICIES[model_id]}
            selected.append({"model_id": model_id, "task_id": task_id, "winner": winner, "baseline_cv": baseline, "best_by_policy": best_by_policy, "trial_count": len(trial_rows)})
            all_trials.extend(trial_rows)
            print(f"CV {task_id:20} {model_id:12}: {len(trial_rows):2} candidates, best F1={winner['cv_macro_f1_mean']:.4f} ({winner['imbalance']})", flush=True)
    return all_trials, selected, fold_audits


def audit_validation(path, meta, dataset, task, winner):
    fit, held, _ = dataset.partitions(meta["task_id"], task)
    require(meta["metrics"]["test"] is None and meta["mode"] == "validation" and meta["hyperparameters"] == winner["params"] and meta["imbalance_policy"] == winner["imbalance"], "Winner configuration mismatch")
    require(all(meta[k] == v for k,v in dataset.provenance.items()), "Dataset provenance mismatch")
    require(digest(path / "pipeline.joblib") == meta["artifact_sha256"], "Pipeline hash mismatch")
    saved = joblib.load(path / "pipeline.joblib")
    tr, clf = saved["features"], saved["estimator"]
    prepared = {"transformer": tr, "X_train": tr.transform(fit), "y_train": np.asarray([r["label"] for r in fit])}
    audit = audit_features(prepared, fit, held)
    audit_estimator(meta["model_id"], clf, prepared, meta["imbalance_policy"], meta["seed"], meta["metrics"]["validation"]["imbalance_adjustment"])
    X_held = tr.transform(held)
    pred = clf.predict(X_held)
    scores, spam_scores = evaluate_scores(clf, X_held, pred, meta["score_type"])
    rows = read_csv(path / "predictions.csv")
    require([r["entity_id"] for r in rows] == [r["entity_id"] for r in held] and all(r["split"] == "validation" for r in rows), "Invalid prediction IDs/split")
    np.testing.assert_array_equal([r["predicted_label"] for r in rows], pred)
    np.testing.assert_allclose([float(r["score_value"]) for r in rows], scores)
    metrics = classification_metrics([r["label"] for r in held], pred, task["labels"], spam_scores=spam_scores)
    require(all(meta["metrics"]["validation"][k] == v for k,v in metrics.items()), "Reload metrics mismatch")
    require(all(dataset.manifest[(task["entity"], r["entity_id"])]["split"] == "train" for r in fit) and all(dataset.manifest[(task["entity"], r["entity_id"])]["split"] == "validation" for r in held), "Invalid outer split")
    return {"run_id": meta["run_id"], "model_id": meta["model_id"], "task_id": meta["task_id"], **audit, "estimator_state_match": True, "reload_metrics_match": True, "test_ids": 0}


def main():
    tasks, models, protocol = registries()
    require(protocol["cv"]["folds"] == 3 and protocol["baseline"] == {"variant": "basic", "feature_id": "tfidf_word", "context": False, "low_signal": "LS01"}, "Protocol changed")
    dataset = LockedDataset(dataset_version=protocol["dataset_version"])
    inputs = audit_inputs(dataset)
    provenance = dataset.provenance.copy()
    baseline_report = json.loads((ROOT / "reports/models_a/baseline_report.json").read_text(encoding="utf-8"))
    require(all(baseline_report[k] == v for k,v in provenance.items()), "Baseline snapshot differs")
    baseline = {(r["model_id"], r["task_id"]): r for r in baseline_report["runs"]}
    all_trials, selections, fold_audits = fit_trials(dataset, tasks, models, protocol)
    require(len(selections) == 12 and len(all_trials) == 288 and len(fold_audits) == 18, "Incomplete tuning matrix")
    # Freeze the CV-selected candidates BEFORE accessing outer Validation for scoring.
    batch_id = uuid4().hex
    snapshot = {"batch_id": batch_id, "created_at": datetime.now(timezone.utc).isoformat(), "selection_rule": SELECTION_RULE, "dataset_version": dataset.version, "winners": [{k: s['winner'][k] for k in ('model_id','task_id','candidate_id','params','imbalance','cv_macro_f1_mean','cv_macro_f1_std')} for s in selections]}
    snapshot_path = ROOT / "artifacts/tuning_a" / batch_id / "cv_selection.json"
    write_json(snapshot_path, snapshot)
    snapshot_hash = digest(snapshot_path)
    results, audits, summaries = [], [], []
    for selection in selections:
        model_id, task_id = selection["model_id"], selection["task_id"]
        winner = selection["winner"]
        path, meta = run(model_id, task_id, params=winner["params"], imbalance=winner["imbalance"])
        audits.append(audit_validation(path, meta, dataset, tasks[task_id], winner))
        val = meta["metrics"]["validation"]
        old = baseline[model_id, task_id]
        result = {**selection, "run_id": meta["run_id"], "baseline_run_id": old["run_id"], "validation": val, "baseline_validation": old["validation"], "artifact_sha256": meta["artifact_sha256"], "test": None}
        results.append(result)
        summaries.append({"model_id": model_id, "task_id": task_id, "run_id": meta["run_id"], "dataset_version": dataset.version, "trial_count": selection["trial_count"], "params": json.dumps(winner["params"], sort_keys=True), "imbalance": winner["imbalance"], "baseline_cv_macro_f1": selection["baseline_cv"]["cv_macro_f1_mean"], "tuned_cv_macro_f1": winner["cv_macro_f1_mean"], "cv_std": winner["cv_macro_f1_std"], "baseline_validation_macro_f1": old["validation"]["macro_f1"], "tuned_validation_macro_f1": val["macro_f1"], "validation_delta": val["macro_f1"]-old["validation"]["macro_f1"], "validation_accuracy": val["accuracy"], "validation_spam_recall": val.get("spam_recall"), "validation_count": val["evaluation_count"]})
        print(f"VAL {task_id:20} {model_id:12}: {old['validation']['macro_f1']:.4f} -> {val['macro_f1']:.4f}, audit PASS", flush=True)
    require(raw_hashes() == ORIGINAL_HASHES and LockedDataset(dataset_version=dataset.version).provenance == provenance and digest(snapshot_path) == snapshot_hash, "Input or selection changed")
    report_dir = ROOT / "reports/models_a"
    trial_csv = []
    for t in all_trials:
        trial_csv.append({k:t[k] for k in ("model_id", "task_id", "candidate_id", "imbalance", "cv_macro_f1_mean", "cv_macro_f1_std", "fold_state_audits_passed")} | {"params":json.dumps(t["params"],sort_keys=True), **{f"fold_{i}_macro_f1":m["macro_f1"] for i,m in enumerate(t["fold_metrics"])}, **{f"fold_{i}_effective_count":m["imbalance_adjustment"]["effective_train_count"] for i,m in enumerate(t["fold_metrics"])}, "selected": any(t["candidate_id"]==s["winner"]["candidate_id"] and t["task_id"]==s["task_id"] for s in selections)})
    write_csv(report_dir / "tuning_trials.csv", trial_csv)
    write_csv(report_dir / "tuning_summary.csv", summaries)
    write_json(report_dir / "tuning_report.json", {"batch_id": batch_id, **provenance, "seed": protocol["seed"], "baseline_feature": protocol["baseline"], "trial_count":len(all_trials), "cv_fit_count":len(all_trials)*3, "selection":snapshot, "selection_sha256":snapshot_hash, "results":results, "limitations":["CV selection is not final Test freeze; feature, TCN and context experiments remain.","KNN capped oversampling repeats only Train examples, can amplify near-duplicates and is not a calibrated class weighting method.","Rare positive post sentiment has only one outer Validation sample; CV and Validation estimates are uncertain.","Validation decreases are retained, not retuned on Validation."]})
    write_json(report_dir / "tuning_leakage.json", {"status":"pass", "batch_id":batch_id, **inputs, **provenance, "raw_unchanged":True,"inputs_unchanged":True,"test_evaluated":False,"selection_frozen_before_validation":True,"cv_feature_audits":fold_audits,"cv_estimator_state_audits_passed":sum(t["fold_state_audits_passed"] for t in all_trials),"validation_artifact_audits":audits,"known_duplicate_limitation":"Reviewed duplicates stay grouped; semantic paraphrases cannot be ruled out."})
    print(f"Tuning complete: {len(all_trials)} trials, {len(all_trials)*3} CV fits, {len(results)} Validation runs; all audits passed.", flush=True)


if __name__ == "__main__":
    main()
