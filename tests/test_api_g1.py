"""Contract and privacy tests, including a locally generated synthetic artifact."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from backend.app.main import app, ROOT
from backend.app.corpus import safe_text
from backend.app.prediction import PredictionService
from backend.app.schemas import PredictRequest
from ml.preprocessing.text import load_dictionary
from ml.training.features import SparseFeatures


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_cors(client):
    assert client.get("/api/v1/health").json() == {
        "status": "ok", "dataset_version": "csv-77e7dc2e929b"
    }
    for origin in ("http://localhost:5173", "http://localhost:3000"):
        response = client.options("/api/v1/predict", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type"
        })
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
    response = client.options("/api/v1/predict", headers={
        "Origin": "https://untrusted.invalid", "Access-Control-Request-Method": "POST"
    })
    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize("entity", ["post", "comment"])
def test_posts_pagination_safe_allowlist(client, entity):
    first = client.get("/api/v1/posts", params={"entity": entity, "limit": 3}).json()
    next_page = client.get("/api/v1/posts", params={"entity": entity, "limit": 3, "offset": 3}).json()
    assert first["total"] == next_page["total"] > 6
    assert len(first["items"]) == 3
    assert not ({r["id"] for r in first["items"]} & {r["id"] for r in next_page["items"]})
    label_field = "topic" if entity == "post" else "comment_role"
    for row in first["items"] + next_page["items"]:
        assert set(row) == {"id", "entity", "post_id", "split", "text_basic", "text_clean",
                            label_field, "sentiment", "is_spam"}
        assert row["split"] in ("train", "validation")
        assert row["entity"] == entity
        assert safe_text(row["text_basic"]) == row["text_basic"]
        assert safe_text(row["text_clean"]) == row["text_clean"]
    assert client.get("/api/v1/posts", params={"split": "test"}).status_code == 422


def test_search_real_modes_filters_and_unique_threads(client):
    query = "đăng ký học phần"
    for mode in ("post_and_comment", "post_only", "comment_only"):
        response = client.post("/api/v1/search", json={
            "query": query, "top_k": 10, "mode": mode,
            "filters": {"hide_spam": True, "prefer_answers": True},
            "label_source": "gold"
        })
        assert response.status_code == 200
        results = response.json()["results"]
        assert 0 < len(results) <= 10
        assert len({r["post_id"] for r in results}) == len(results)
        scores = [r["relevance_score"] for r in results]
        assert all(0 <= s <= 1 for s in scores) and scores == sorted(scores, reverse=True)
        for r in results:
            assert r["label_source"] == "gold"
            assert safe_text(r["text"]) == r["text"]
            if mode == "post_only":
                assert r["doc_type"] == "post"
            if mode == "comment_only":
                assert r["doc_type"] == "comment"
                assert r["parent_text"]
            corpus = client.app.state.corpus
            rec = next(x for x in corpus.records if x.id == r["doc_id"] and x.entity == r["doc_type"])
            assert rec.is_spam == corpus.posts[r["post_id"]].is_spam == "0"
    response = client.post("/api/v1/search", json={
        "query": query, "top_k": 10, "filters": {"topic": "academic_affairs"}
    }).json()
    for r in response["results"]:
        assert client.app.state.corpus.posts[r["post_id"]].topic == "academic_affairs"


def test_search_no_fake_predictions_and_empty(client):
    for payload in ({"query": "zzzxqzvjjqqq"}, {"query": "   "}):
        assert client.post("/api/v1/search", json=payload).json()["results"] == []
    predicted = client.post("/api/v1/search", json={"query": "học", "label_source": "predicted"}).json()
    assert predicted["results"] == []
    assert predicted["errors"][0]["code"] == "predicted_labels_unavailable"


def test_privacy_and_safe_validation(client):
    example = "email user@example.com phone 0912345678 mssv 24123456 https://example.com @example"
    sanitized = safe_text(example)
    assert all(item not in sanitized for item in ("user@example.com", "0912345678", "24123456",
                                                    "https://example.com", "@example"))
    response = client.post("/api/v1/search", json={"query": example, "top_k": 0})
    assert response.status_code == 422
    assert "user@example.com" not in response.text
    assert response.json()["code"] == "invalid_request"
    response = client.post("/api/v1/search", json={"query": example})
    assert response.status_code == 200
    assert "user@example.com" not in response.json()["query"]


def test_prediction_entity_mismatch(client):
    response = client.post("/api/v1/predict", json={
        "text": "demo", "entity_type": "post", "model_ids": ["svm"], "task_ids": ["comment_role"]
    })
    assert response.status_code == 200
    assert response.json()["predictions"][0]["status"] == "error"
    assert response.json()["errors"][0]["code"] == "entity_task_mismatch"


@pytest.fixture()
def local_artifacts(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    dictionary = load_dictionary(ROOT / "configs/teencode.json")
    X = ["buy cheap", "sale discount", "academic exam", "study lecture"]
    y = ["1", "1", "0", "0"]
    rows = [{"split": "train", "text_basic": t, "text_clean": t} for t in X]
    f = SparseFeatures().fit(rows)
    for mid, model, st, val in (
        ("logistic_regression", LogisticRegression(), "probability_uncalibrated", .7),
        ("svm", LinearSVC(), "decision_score", .8),
    ):
        model.fit(f.transform(rows), y)
        folder = tmp_path / "artifacts/models" / mid / "post_spam" / "run1"
        folder.mkdir(parents=True)
        artifact = folder / "pipeline.joblib"
        joblib.dump({"features": f, "estimator": model, "dictionary": dictionary,
                     "model_id": mid, "task_id": "post_spam", "score_type": st}, artifact)
        (folder / "metadata.json").write_text(json.dumps({
            "run_id": "run1", "model_id": mid, "task_id": "post_spam", "mode": "validation",
            "status": "completed", "dataset_version": "csv-77e7dc2e929b",
            "artifact_path": "pipeline.joblib", "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "metrics": {"validation": {"macro_f1": val}}, "teencode_enabled": False,
            "context_required": False, "model_version": "0.1.0"
        }), encoding="utf-8")
    return tmp_path


def test_predict_compare_best_and_missing(local_artifacts):
    service = PredictionService(local_artifacts, "csv-77e7dc2e929b")
    req = PredictRequest(text="academic exam", model_ids=["logistic_regression", "svm", "random_forest"],
                         task_ids=["post_spam"])
    response = service.predict(req)
    lr, svm, unavailable = response.predictions
    assert lr.status == svm.status == "ok"
    assert lr.label == svm.label == "0"
    assert 0 <= lr.score_value <= 1 and lr.score_type == "probability_uncalibrated"
    assert svm.score_value >= 0 and svm.score_type == "decision_score"
    assert unavailable.status == "unavailable" and unavailable.label is None
    assert response.errors[0].code == "artifact_unavailable"
    best = service.predict(req.model_copy(update={"selection": "best"})).predictions
    assert len(best) == 1 and best[0].model_id == "svm"


def test_corrupt_artifact_never_loads(local_artifacts):
    path = local_artifacts / "artifacts/models/svm/post_spam/run1/pipeline.joblib"
    path.write_bytes(b"not a valid pickle")
    service = PredictionService(local_artifacts, "csv-77e7dc2e929b")
    result = service.predict(PredictRequest(text="test", model_ids=["svm"], task_ids=["post_spam"]))
    assert result.predictions[0].status == "error"
    assert result.errors[0].code == "inference_failed"


def test_openapi_contains_exact_routes(client):
    assert set(client.get("/openapi.json").json()["paths"]) == {
        "/api/v1/health", "/api/v1/search", "/api/v1/posts", "/api/v1/predict"
    }
