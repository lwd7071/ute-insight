"""Explicitly nominate audited Owner-B baselines for local Validation-only demo.

This is not tuned/frozen selection. Refuse to overwrite a selection document;
later tuning must create a reviewed replacement.
"""
import json
from ml.preprocessing.data import ROOT, write_json
from ml.registry import ModelRegistry


def main():
    reports = ROOT / "reports/models_b"
    path = reports / "provisional_config_b.json"
    if path.exists():
        raise FileExistsError("A provisional Owner-B selection already exists; review it before replacing.")
    baseline = json.loads((reports / "baseline_report.json").read_text(encoding="utf-8"))
    if baseline["test_evaluated"] or baseline["tuning_performed"] or baseline["completed_pairs"] != 12:
        raise ValueError("Expected complete baseline-only report")
    registry = ModelRegistry()
    provenance = ("dataset_version", "split_version", "cv_version", "dictionary_sha256",
                  "preprocess_version", "dictionary_version", "raw_sha256", "processed_sha256",
                  "preprocessing_config_sha256")
    configurations = []
    seen = set()
    for entry in baseline["runs"]:
        meta = registry.metadata(entry["run_id"])
        key = (meta["model_id"], meta["task_id"])
        if key in seen or meta["owner"] != "B" or meta["metrics"]["test"] is not None:
            raise ValueError("Invalid baseline run")
        if meta["artifact_sha256"] != entry["artifact_sha256"] or meta["metrics"]["validation"] != entry["metrics"]:
            raise ValueError("Report/artifact mismatch")
        seen.add(key)
        configurations.append({"model_id": key[0], "task_id": key[1], "run_id": meta["run_id"],
            "artifact_sha256": meta["artifact_sha256"], "feature_id": meta["feature_id"],
            "params": meta["hyperparameters"], "imbalance": meta["imbalance_policy"],
            "variant": "teencode" if meta["teencode_enabled"] else "basic",
            "context": meta["context_required"], "validation_macro_f1": meta["metrics"]["validation"]["macro_f1"],
            "fallback_validation_run_id": None, "test": None})
    write_json(path, {"schema_version": 1, "status": "provisional_pending_team_freeze",
        "selection_purpose": "baseline_demo_only_not_tuned", "test_enabled": False,
        **{k: baseline[k] for k in provenance}, "configurations": configurations})
    registry = ModelRegistry()
    for c in configurations:
        selected = registry.selected(c["model_id"], c["task_id"])
        if selected is None or selected["run_id"] != c["run_id"]:
            raise RuntimeError("Registry did not accept baseline selection")
    registry.publish()
    print("12 baseline-only provisional selections verified; Test remains locked.")


if __name__ == "__main__":
    main()
