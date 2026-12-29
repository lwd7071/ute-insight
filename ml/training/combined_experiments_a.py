"""Bounded joint check: fixed feature winner, TCN x context; never accesses Test."""
import json
from datetime import datetime, timezone
from uuid import uuid4

from ml.preprocessing.data import ROOT, digest, raw_hashes, write_csv, write_json
from ml.preprocessing.verify import ORIGINAL_HASHES
from ml.training.baseline_a import audit_inputs
from ml.training.config import registries
from ml.training.context_experiments_a import (
    REPORTS, candidate, load_report, audit_artifact, evaluate_cv, validation, provenance_sources,
)
from ml.training.data import LockedDataset, require

FINAL_RULE = "predeclared candidates; highest outer Validation Macro F1, then higher mean CV Macro F1, lower CV std, context OFF, TCN OFF"


def rank_final(r):
    return (-r["validation"]["metrics"]["macro_f1"], -r["cv_macro_f1_mean"], r["cv_macro_f1_std"], r["context"], r["variant"] != "basic")


def reuse_validation(dataset, tasks, trial, result):
    path = ROOT / "artifacts/models" / trial["model_id"] / trial["task_id"] / result["run_id"]
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    require(meta["artifact_sha256"] == result["artifact_sha256"] and meta["metrics"]["validation"] == result["metrics"], "Prior artifact/report mismatch")
    audit, _, _ = audit_artifact(path, meta, dataset, tasks[trial["task_id"]], trial)
    return audit


def main():
    tasks, models, protocol = registries()
    dataset = LockedDataset(dataset_version=protocol["dataset_version"])
    require(protocol["test"]["enabled"] is False and protocol["cv"]["folds"] == 3, "Unexpected protocol")
    inputs = audit_inputs(dataset)
    feature, feature_hash = load_report("feature_experiment_report.json", dataset)
    context, context_hash = load_report("context_report.json", dataset)
    teencode, teencode_hash = load_report("teencode_report.json", dataset)
    require(context["feature_report_sha256"] == teencode["feature_report_sha256"] == feature_hash and context["tuning_report_sha256"] == teencode["tuning_report_sha256"] == feature["tuning_report_sha256"], "Prior experiments inconsistent")
    feature_leak, fl_hash = load_report("feature_experiment_leakage.json", dataset)
    context_leak, cl_hash = load_report("context_leakage.json", dataset)
    require(feature_leak["status"] == context_leak["status"] == "pass" and feature_leak["batch_id"] == feature["batch_id"] and context_leak["batch_id"] == context["batch_id"] and feature_leak["cv_estimator_state_audits_passed"] == 180 and context_leak["cv_estimator_state_audits_passed"] == 36, "Prior leakage audits missing")
    previous = {(r["model_id"], r["task_id"]): r for r in context["results"]}
    reuse, specs = [], []
    for r in feature["results"]:
        winner = r["winner"]; key = (r["model_id"], r["task_id"])
        if tasks[r["task_id"]]["entity"] == "post":
            reuse.append(({**winner, "variant": "basic", "context": False}, {"run_id": r["run_id"], "artifact_sha256": r["artifact_sha256"], "metrics": r["validation"]}, "feature"))
            specs.append(candidate(winner, "teencode", False))
        else:
            prior = previous[key]
            for enabled, suffix in ((False, "off"), (True, "on")):
                trial = prior[f"{suffix}_cv"]
                require(all(trial[k] == winner[k] for k in ("feature_id", "params", "imbalance")) and trial["variant"] == "basic" and trial["context"] == enabled, "Prior context control differs")
                reuse.append((trial, prior["validation"][suffix], "context"))
                specs.append(candidate(winner, "teencode", enabled))
    require(len(reuse) == len(specs) == 18, "Incomplete joint matrix")
    sources = {**provenance_sources(), "ml/training/combined_experiments_a.py": digest(ROOT / "ml/training/combined_experiments_a.py")}
    batch_id = uuid4().hex
    snapshot = {"batch_id": batch_id, "created_at": datetime.now(timezone.utc).isoformat(), "selection_rule": FINAL_RULE, "configurations": [candidate(t, t["variant"], t["context"]) for t, _, _ in reuse] + specs, "test_enabled": False}
    snapshot_path = ROOT / "artifacts/combined_a" / batch_id / "candidate_plan.json"
    write_json(snapshot_path, snapshot); snapshot_hash = digest(snapshot_path)
    trials, audits, _ = evaluate_cv(dataset, tasks, models, protocol, specs)
    require(len(trials) == 18 and len(audits) == 54, "Incomplete joint CV")
    rows, val_audits = [], []
    for trial, result, source in reuse:
        val_audits.append({**reuse_validation(dataset, tasks, trial, result), "reused_from": source})
        rows.append({**trial, "validation": result, "reused_from": source})
    for trial in trials:
        result, audit, _, _ = validation(dataset, tasks, trial)
        val_audits.append({**audit, "reused_from": None})
        rows.append({**trial, "validation": result, "reused_from": None})
    selected = []
    for r in feature["results"]:
        pair = [x for x in rows if (x["model_id"], x["task_id"]) == (r["model_id"], r["task_id"])]
        require(len(pair) == (2 if tasks[r["task_id"]]["entity"] == "post" else 4), "Incomplete final candidate group")
        winner = min(pair, key=rank_final)
        fallback = min([x for x in pair if not x["context"]], key=rank_final)
        selected.append({**candidate(winner, winner["variant"], winner["context"]), "run_id": winner["validation"]["run_id"], "artifact_sha256": winner["validation"]["artifact_sha256"], "validation_macro_f1": winner["validation"]["metrics"]["macro_f1"], "cv_macro_f1_mean": winner["cv_macro_f1_mean"], "cv_macro_f1_std": winner["cv_macro_f1_std"], "fallback_validation_run_id": fallback["validation"]["run_id"] if winner["context"] else None, "test": None})
    prior_hashes = {"feature_experiment_report.json": feature_hash, "context_report.json": context_hash, "teencode_report.json": teencode_hash, "feature_experiment_leakage.json": fl_hash, "context_leakage.json": cl_hash}
    require(raw_hashes() == ORIGINAL_HASHES and LockedDataset(dataset_version=dataset.version).provenance == dataset.provenance and all(digest(ROOT / p) == h for p, h in sources.items()) and all(digest(REPORTS / p) == h for p, h in prior_hashes.items()) and digest(snapshot_path) == snapshot_hash, "Inputs changed during combined run")
    write_json(REPORTS / "combined_report.json", {**dataset.provenance, "batch_id": batch_id, "source_sha256": sources, "prior_report_sha256": prior_hashes, "plan": snapshot, "plan_sha256": snapshot_hash, "trial_count": 36, "new_cv_fit_count": 54, "reused_cv_fit_count": 54, "new_validation_fit_count": 18, "reused_validation_fit_count": 18, "results": rows, "provisional_selection": selected, "limitations": ["Feature winners and tuned parameters held fixed; not exhaustive joint optimization", "CV seed-only TCN dictionary differs from full Train-reviewed outer Validation TCN", "Repeated Validation comparisons may yield optimistic estimates; Test remains locked", "Provisional owner-A selection only, not group freeze"]})
    write_json(REPORTS / "combined_leakage.json", {**dataset.provenance, "batch_id": batch_id, "status": "pass", **inputs, "test_evaluated": False, "raw_unchanged": True, "predeclared_matrix": True, "new_cv_audits": audits, "reused_cv_fit_count": 54, "reused_evidence_sha256": prior_hashes, "validation_artifact_audits": val_audits})
    write_csv(REPORTS / "combined_trials.csv", [{**{k: x[k] for k in ("model_id", "task_id", "feature_id", "variant", "context", "imbalance", "cv_macro_f1_mean", "cv_macro_f1_std", "reused_from")}, "params": json.dumps(x["params"], sort_keys=True), **{f"fold_{i}_macro_f1": m["macro_f1"] for i, m in enumerate(x["fold_metrics"])}, "validation_macro_f1": x["validation"]["metrics"]["macro_f1"], "run_id": x["validation"]["run_id"], "selected": any(s["run_id"] == x["validation"]["run_id"] for s in selected)} for x in rows])
    write_csv(REPORTS / "combined_summary.csv", [{**s, "params": json.dumps(s["params"], sort_keys=True)} for s in selected])
    write_json(REPORTS / "provisional_config_a.json", {**dataset.provenance, "status": "provisional_pending_team_freeze", "selection_rule": FINAL_RULE, "combined_report_sha256": digest(REPORTS / "combined_report.json"), "batch_id": batch_id, "test_enabled": False, "configurations": selected})
    print("36 combined candidates (54 new + 54 reused CV fits), 36 Validation artifacts audited; 12 provisional selections; PASS", flush=True)


if __name__ == "__main__":
    main()
