"""Contract and privacy tests, including a locally generated synthetic artifact."""
import csv
import hashlib
import json
import shutil
from pathlib import Path

import joblib
import pytest
import sklearn
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from backend.app.main import app, ROOT
from backend.app.corpus import safe_text
from backend.app.prediction import PredictionService
from backend.app.schemas import PredictRequest
from ml.preprocessing.text import load_dictionary
from ml.training.features import SparseFeatures
from ml.training.config import registries
from ml.preprocessing.data import digest, write_json


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_cors(client):
    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok" and health["dataset_version"] == "csv-77e7dc2e929b"
    assert health["test_locked"] and health["search_ready"]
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
    if predicted["errors"]:
        assert predicted["results"] == []
        assert predicted["errors"][0]["code"] == "predicted_labels_unavailable"
    else:
        assert len(predicted["label_runs"]) == 6
        assert all(r["label_source"] == "predicted" for r in predicted["results"])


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
    tasks, models, protocol = registries(tmp_path)
    split = tmp_path / "data/splits/split_manifest.csv"
    split.parent.mkdir(parents=True)
    split.write_text("synthetic fixture only\n", encoding="utf-8")
    cv = split.with_name("cv_manifest.csv")
    cv.write_text("synthetic CV fixture only\n", encoding="utf-8")
    provenance = {"dataset_version": protocol["dataset_version"], "split_version": digest(split),
                  "cv_version": digest(cv), "dictionary_sha256": digest(tmp_path / "configs/teencode.json"),
                  "preprocessing_config_sha256": digest(tmp_path / "configs/preprocessing.yaml"),
                  "preprocess_version": "1.0.0", "dictionary_version": dictionary["dictionary_version"],
                  "raw_sha256": {"synthetic": "b" * 64}, "processed_sha256": {"synthetic": "c" * 64}}
    selected = []
    X = ["buy cheap", "sale discount", "academic exam", "study lecture"]
    y = ["1", "1", "0", "0"]
    rows = [{"split": "train", "text_basic": t, "text_clean": t} for t in X]
    f = SparseFeatures().fit(rows)
    for mid, model, st, val in (
        ("logistic_regression", LogisticRegression(), "probability_uncalibrated", .7),
        ("svm", LinearSVC(), "decision_score", .8),
        ("naive_bayes", MultinomialNB(), "probability_uncalibrated", .6),
        ("knn", KNeighborsClassifier(n_neighbors=1, algorithm="brute"), "probability_uncalibrated", .5),
    ):
        model.fit(f.transform(rows), y)
        run_id = mid + "-run1"
        labels = tasks["post_spam"]["labels"]
        folder = tmp_path / "artifacts/models" / mid / "post_spam" / run_id
        folder.mkdir(parents=True)
        artifact = folder / "pipeline.joblib"
        joblib.dump({"features": f, "estimator": model, "dictionary": dictionary,
                     "model_id": mid, "task_id": "post_spam", "score_type": st, "labels": labels}, artifact)
        metrics = {"validation": {"macro_f1": val, "feature_dimension": f.transform(rows).shape[1]}, "cv": None, "test": None}
        meta = {**provenance, "run_id": run_id, "model_id": mid, "task_id": "post_spam", "mode": "validation",
                "status": "completed", "schema_version": 1, "owner": models[mid]["owner"], "labels": labels, "score_type": st,
                "artifact_path": "pipeline.joblib", "artifact_sha256": digest(artifact), "metrics": metrics,
                "feature_id": "tfidf_word", "feature_version": digest(tmp_path / "configs/features.yaml"), "teencode_enabled": False,
                "context_required": False, "model_version": "0.1.0", "hyperparameters": {}, "imbalance_policy": "none",
                "environment": {"sklearn": sklearn.__version__}}
        write_json(folder / "metadata.json", meta)
        write_json(folder / "metrics.json", metrics)
        selected.append({"run_id": run_id, "model_id": mid, "task_id": "post_spam", "test": None,
                         "variant": "basic", "context": False, "artifact_sha256": meta["artifact_sha256"], "feature_id": "tfidf_word",
                         "params": {}, "imbalance": "none", "validation_macro_f1": val, "fallback_validation_run_id": None})
    write_json(tmp_path / "reports/models_fixture/provisional_config_fixture.json", {**provenance,
               "status": "provisional_pending_team_freeze", "test_enabled": False, "configurations": selected})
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
    service = PredictionService(local_artifacts, "csv-77e7dc2e929b")
    path = local_artifacts / "artifacts/models/svm/post_spam/svm-run1/pipeline.joblib"
    path.write_bytes(b"not a valid pickle")
    result = service.predict(PredictRequest(text="test", model_ids=["svm"], task_ids=["post_spam"]))
    assert result.predictions[0].status == "error"
    assert result.errors[0].code == "inference_failed"


def test_openapi_contains_exact_routes(client):
    assert set(client.get("/openapi.json").json()["paths"]) >= {
        "/api/v1/health", "/api/v1/search", "/api/v1/posts", "/api/v1/predict"
    }


def test_http_explanation_contract(client, local_artifacts, monkeypatch):
    monkeypatch.setattr(client.app.state, "prediction", PredictionService(local_artifacts, "csv-77e7dc2e929b"))
    response = client.post("/api/v1/predict", json={
        "text": "academic exam", "model_ids": ["naive_bayes", "knn", "svm"],
        "task_ids": ["post_spam"], "include_explanation": True,
    })
    assert response.status_code == 200
    preds = response.json()["predictions"]
    assert all(p["status"] == "ok" for p in preds)
    assert [p["explanation_status"] for p in preds] == ["ok", "ok", "not_available"]
    assert preds[0]["explanation"]["method"] == "nb_log_odds"
    assert preds[1]["explanation"]["method"] == "knn_neighbor_vote"
    assert preds[2]["explanation"] is None
    assert all(p["selected_run_id"] == p["run_id"] and p["selection_status"] == "provisional" for p in preds)
