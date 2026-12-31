"""Exercise the V5 model API without the legacy corpus or any held-out data."""
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.routes_v5 import create_router
from ml.preprocessing.data import ROOT
from ml.registry import ModelRegistry


def client(bundle_dir):
    app = FastAPI()
    app.include_router(create_router(ROOT, bundle_dir))
    return TestClient(app)


def payload(**overrides):
    return {"text": "cho em hỏi đăng ký học phần", "entity_type": "post",
            "model_ids": ["decision_tree", "random_forest"], "task_ids": ["post_spam"],
            "selection": "compare", **overrides}


def test_empty_v5_registry_never_falls_back_to_legacy():
    # A missing local directory is a valid empty registry, even when legacy artifacts exist.
    c = client(ROOT / "artifacts" / "test-empty-v5-api-never-created")
    roster = c.get("/api/v1/v5/models").json()
    assert roster["test_locked"] and roster["selected_count"] == 0
    assert len(roster["items"]) == 36
    assert all(x["selected"] is None for x in roster["items"])
    result = c.post("/api/v1/v5/predict", json=payload()).json()
    assert result["dataset_version"] == roster["dataset_version"]
    assert result["split_version"] == roster["split_version"]
    assert result["cv_version"] == roster["cv_version"]
    assert result["release_sha256"] == roster["release_sha256"]
    assert all(x["status"] == "unavailable" and x["label"] is None and
               x["validation"] is None for x in result["predictions"])
    assert result["agreement_by_task"]["post_spam"]["successful_models"] == 0
    assert c.post("/api/v1/v5/predict", json=payload(task_ids=["comment_spam"])).json()["predictions"][0]["status"] == "error"
    assert c.post("/api/v1/v5/predict", json=payload(task_ids=["test"])).status_code == 422


def test_effective_fallback_validation_is_not_primary_metric():
    # HTTP mapping test: a comment-only fallback must carry its own metrics, not the selected context run's.
    r = ModelRegistry(ROOT, dataset="public-v5",
                      bundle_dir=ROOT / "artifacts" / "test-empty-v5-api-never-created")
    effective = {"run_id": "fallback", "feature_id": "tfidf_word", "context_required": False,
                 "metrics": {"validation": {"macro_f1": .55, "accuracy": .7, "evaluation_count": 1205}},
                 "selection_cv": {"cv_macro_f1": .52}, "synthetic_percent": 0}
    prediction = {"model_id": "decision_tree", "task_id": "comment_role", "status": "ok",
                  "run_id": "fallback", "selected_run_id": "primary", "label": "answer",
                  "score_type": "probability_uncalibrated", "score_value": .8,
                  "fallback_used": True}
    args = payload(entity_type="comment", task_ids=["comment_role"], model_ids=["decision_tree"])
    with patch("backend.app.routes_v5.ModelRegistry", return_value=r), \
         patch("backend.app.prediction.PredictionService.predict_payload", return_value={
             "request_id": "fixture", "entity_type": "comment", "predictions": [prediction], "errors": []}), \
         patch.object(r, "metadata", return_value=effective) as metadata:
        got = client(r.bundle_dir).post("/api/v1/v5/predict", json=args)
    assert got.status_code == 200
    metadata.assert_called_once_with("fallback")
    item = got.json()["predictions"][0]
    assert item["validation"]["run_id"] == item["run_id"] == "fallback"
    assert item["selected_run_id"] == "primary"
    assert item["validation"]["macro_f1"] == .55
    assert item["validation"]["evaluation_count"] == 1205


def test_public_release_failure_does_not_return_legacy_results():
    c = client(ROOT / "artifacts" / "test-empty-v5-api-never-created")
    with patch("backend.app.routes_v5.ModelRegistry", side_effect=ValueError("checksum mismatch")):
        assert c.get("/api/v1/v5/models").status_code == 503
        assert c.post("/api/v1/v5/predict", json=payload()).status_code == 503
