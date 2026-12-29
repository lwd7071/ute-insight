"""Regression check of real local Validation artifacts against saved predictions.

No Test text/target is retained, transformed, predicted, or scored. No fit calls.
Reports contain only aggregates and checksums, never individual input or predictions.
"""
import csv
from pathlib import Path

import numpy as np

from ml.inference.core import InferenceCore, predict_rows
from ml.inference.explain import SUPPORTED
from ml.preprocessing.data import ROOT, digest, read_csv, write_json, raw_hashes
from ml.registry import ModelRegistry


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def validation_texts(root):
    manifest = read_csv(root / "data/splits/split_manifest.csv")
    expected = {kind: {r["entity_id"]: r["post_id"] for r in manifest if r["entity_type"] == kind and r["split"] == "validation"} for kind in ("post", "comment")}
    rows = {}
    for kind in ("post", "comment"):
        selected = {}
        with (root / "data/raw" / f"{kind} - Sheet1.csv").open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                eid = row[f"{kind}_id"]
                # Do not access other records' text or targets.
                if eid not in expected[kind]:
                    continue
                require(eid not in selected and row["post_id"] == expected[kind][eid], "Validation source identity mismatch")
                selected[eid] = {"text": row["text"], "post_id": row["post_id"]}
        require(set(selected) == set(expected[kind]), "Validation source coverage mismatch")
        rows[kind] = selected
    require(all(r["post_id"] in rows["post"] for r in rows["comment"].values()), "Validation parent missing")
    return rows


def audit_registry(root=ROOT):
    root = Path(root)
    raw_before = raw_hashes() if root == ROOT else {f.name: digest(f) for f in (root / "data/raw").glob("*.csv")}
    locked = [root / "data/splits/split_manifest.csv", root / "data/splits/cv_manifest.csv"]
    before = {p: digest(p) for p in locked}
    registry = ModelRegistry(root)
    require(not registry.index()["issues"], "Registry contains invalid runs or selections")
    coverage = registry.coverage()
    ids = sorted({r[k] for r in coverage for k in ("selected_run_id", "fallback_run_id") if r[k]})
    require(ids, "No local Validation selections to audit")
    data = validation_texts(root)
    audits = []
    for run_id in ids:
        meta = registry.metadata(run_id)
        require(meta["metrics"]["test"] is None and meta["mode"] == "validation", "Non-Validation run encountered")
        entity = registry.tasks[meta["task_id"]]["entity"]
        path = registry.model_root / meta["model_id"] / meta["task_id"] / run_id / "predictions.csv"
        saved = read_csv(path)
        require(len(saved) == len(data[entity]) and {r["entity_id"] for r in saved} == set(data[entity]) and all(r["split"] == "validation" and r["post_id"] == data[entity][r["entity_id"]]["post_id"] for r in saved), "Prediction IDs are not exactly locked Validation")
        texts = [data[entity][r["entity_id"]]["text"] for r in saved]
        posts = [data["post"][r["post_id"]]["text"] for r in saved] if meta["context_required"] else None
        # Repeat after independent load and compare scores, not just predicted labels.
        got = predict_rows(registry.load_pipeline(run_id), texts, posts)
        reloaded = predict_rows(registry.load_pipeline(run_id), texts, posts)
        require([x["label"] for x in got] == [r["predicted_label"] for r in saved] == [x["label"] for x in reloaded], "Raw-text/Validation labels differ")
        expected_scores = [float(x["score_value"]) if x["score_value"] else None for x in saved]
        if meta["score_type"] == "not_available":
            require(all(x is None for x in expected_scores) and all(x["score_value"] is None for x in got + reloaded), "Missing score mismatch")
            delta = None
        else:
            np.testing.assert_allclose([x["score_value"] for x in got], expected_scores, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose([x["score_value"] for x in reloaded], expected_scores, rtol=1e-10, atol=1e-12)
            delta = float(np.max(np.abs(np.asarray([x["score_value"] for x in got]) - expected_scores)))
        audits.append({"run_id": run_id, "model_id": meta["model_id"], "task_id": meta["task_id"], "artifact_sha256": meta["artifact_sha256"], "validation_rows": len(saved), "labels_match": True, "score_match": True, "reload_match": True, "max_score_absolute_delta": delta, "context_required": meta["context_required"]})
        print(f"PASS {meta['model_id']:12} {meta['task_id']:20} {len(saved)} Validation rows", flush=True)
    core = InferenceCore(registry)
    text = "Cho minh hoi lich dang ky hoc ky he?"
    comment = "Cam on ban nha!"
    models = [m for m in registry.models if sum(r["model_id"] == m and r["selected_run_id"] is not None for r in coverage) == len(registry.tasks)]
    require(models, "No complete provisional family for end-to-end smoke")
    post = core.predict_post(text, model_ids=models, include_explanation=True)
    thread = core.predict_thread(text, [comment, "Minh cung muon hoi"], model_ids=models, include_explanation=True)
    missing_context = core.predict_comment(comment, model_ids=models, include_explanation=True)
    best = core.predict_post(text, model_ids=models, selection="best_per_task")
    require(not post["errors"] and not thread["errors"] and all(e["code"] == "context_required" for e in missing_context["errors"]) and not best["errors"], "Real-artifact smoke failed")
    all_models = core.predict_post(text)
    expected_missing = sum(r["selected_run_id"] is None and registry.tasks[r["task_id"]]["entity"] == "post" for r in coverage)
    require(len(all_models["predictions"]) == 18 and len(all_models["errors"]) == expected_missing and all(e["code"] == "model_unavailable" for e in all_models["errors"]), "Missing-family behavior mismatch")
    fallback_predictions = [r for r in missing_context["predictions"] if r["fallback_used"]]
    require(all(not r["context_used"] and r["run_id"] != r["selected_run_id"] for r in fallback_predictions), "Fallback not disclosed")
    explained = [p for output in (post, thread["post"], *thread["comments"], missing_context) for p in output["predictions"] if p["status"] == "ok" and p["model_id"] in SUPPORTED]
    require(all(p["explanation_status"] == "ok" and p["explanation"]["predicted_label"] == p["label"] for p in explained), "Real-artifact explanation failed")
    require(raw_before == (raw_hashes() if root == ROOT else {f.name: digest(f) for f in (root / "data/raw").glob("*.csv")}) and before == {p: digest(p) for p in locked}, "Locked data changed")
    index_path = registry.publish()
    result = {"status": "pass", "stage": "validation_only", "test_evaluated": False, "training_performed": False, "raw_unchanged": True, "split_manifests_unchanged": True, "registry_index_sha256": digest(index_path), "registry_runs": registry.index()["run_count"], "selected_pairs": registry.index()["selected_count"], "coverage_pairs": len(coverage), "registry_issues": len(registry.index()["issues"]), "validation_artifacts_audited": len(audits), "validation_predictions_verified": sum(r["validation_rows"] for r in audits), "reload_verified": True, "audits": audits, "smoke": {"post_predictions": len(post["predictions"]), "thread_post_predictions": len(thread["post"]["predictions"]), "thread_comment_predictions": sum(len(c["predictions"]) for c in thread["comments"]), "fallback_predictions": len(fallback_predictions), "best_per_task_predictions": len(best["predictions"]), "all_model_post_rows": len(all_models["predictions"]), "missing_model_errors": expected_missing}, "source_sha256": {name: digest(root / name) for name in ("ml/registry/registry.py", "ml/inference/core.py", "ml/inference/audit.py")}}
    result["smoke"]["explanations_verified"] = len(explained)
    result["source_sha256"]["ml/inference/explain.py"] = digest(root / "ml/inference/explain.py")
    write_json(root / "reports/models_a/inference_integration_audit.json", result)
    print(f"PASS: {len(audits)} Validation artifacts, {result['validation_predictions_verified']} predictions; Test locked", flush=True)
    return result


if __name__ == "__main__":
    audit_registry()
