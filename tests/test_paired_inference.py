"""Paired inference route, integrity and optional real-artifact integration."""
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from scipy.sparse import csr_matrix

from backend.app.model_search import create_router as search_router
from backend.app.paired_inference import PairedInference, ArtifactUnavailable, MODELS, artifact_key
from backend.app.routes_v5 import create_router
from ml.training.manual_classifiers import ManualBernoulliNB, ManualKNN, ManualLogisticRegression, ManualLinearSVM

ROOT = Path(__file__).resolve().parents[1]


def test_paired_catalog_missing_and_explicit_no_fallback(tmp_path):
    service = PairedInference(ROOT, tmp_path)
    app = FastAPI()
    app.include_router(create_router(ROOT, paired=service))
    client = TestClient(app)
    for impl in ("manual", "library"):
        result = client.get("/api/v1/v5/models", params={"implementation": impl}).json()
        assert result["implementation"] == impl and result["registry_profile"] == "v6_paired"
        assert result["selected_count"] == 0 and len(result["items"]) == 36
        assert all(r["status"] == "missing" and r["selected"] is None for r in result["items"])
        payload = dict(text="demo", model_ids=["naive_bayes"], task_ids=["post_topic"], implementation=impl)
        data = client.post("/api/v1/v5/predict", json=payload).json()
        assert data["implementation"] == impl and data["predictions"][0]["status"] == "unavailable"
        assert data["predictions"][0]["label"] is None and not data["predictions"][0]["fallback_used"]
        assert data["errors"][0]["code"] == "artifact_unavailable"
        assert client.post("/api/v1/v5/predict", json={**payload, "selection": "best"}).status_code == 422
    assert client.get("/api/v1/v5/models?implementation=invalid").status_code == 422


def test_bad_artifact_checksum_never_unpickled(tmp_path):
    service = PairedInference(ROOT, tmp_path)
    key = artifact_key("post_topic", "naive_bayes", "manual")
    tampered = tmp_path / key / "pipeline.joblib"
    tampered.parent.mkdir(parents=True)
    tampered.write_bytes(b"not a trusted model")
    with patch("backend.app.paired_inference.joblib.load") as load:
        assert not service.ready("post_topic", "naive_bayes", "manual")
        with pytest.raises(ArtifactUnavailable):
            service.predict_rows("post_topic", "naive_bayes", "manual", ["demo"])
        load.assert_not_called()
    with pytest.raises(ArtifactUnavailable):
        artifact_key("post_topic", "../escape", "manual")


def test_manual_score_functions_consistent_with_prediction():
    rng = np.random.default_rng(42)
    y = np.repeat(np.arange(3), 12)
    X = .03 * rng.random((len(y), 4))
    X[np.arange(len(y)), y] += 1
    X = csr_matrix(X)
    for m in (ManualBernoulliNB(), ManualKNN(7), ManualLogisticRegression(), ManualLinearSVM()):
        m.fit(X, y)
        if hasattr(m, "predict_proba"):
            scores = m.predict_proba(X)
            np.testing.assert_allclose(scores.sum(axis=1), 1.)
        else:
            scores = m.decision_function(X)
        assert scores.shape == (len(y), 3)
        np.testing.assert_array_equal(m.classes_[scores.argmax(axis=1)], m.predict(X))


def test_paired_search_cannot_silently_use_v5_corpus():
    service = PairedInference(ROOT, None)
    app = FastAPI()
    app.include_router(search_router(ROOT, paired=service))
    client = TestClient(app)
    with patch.object(service, "topic_affinity") as called:
        payload = dict(query="hoc mon", implementation="manual", model_ids=["naive_bayes"], top_k=3)
        response = client.post("/api/v1/v5/model-search", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["implementation"] == "manual"
        assert data["models"][0]["status"] == "unavailable"
        assert data["models"][0]["implementation"] == "manual"
        assert data["models"][0]["results"] == {"post": [], "comment": []}
        called.assert_not_called()


@pytest.mark.skipif(not os.environ.get("UTE_V6_MANUAL_TEST_ROOT"), reason="Private paired artifacts not supplied")
def test_real_72_pipelines_and_v6_search_routes():
    service = PairedInference(ROOT, Path(os.environ["UTE_V6_MANUAL_TEST_ROOT"]))
    app = FastAPI()
    app.include_router(create_router(ROOT, paired=service))
    app.include_router(search_router(ROOT, public_v6=True, private_topic_url="http://127.0.0.1:65535/topic-affinity", paired=service))
    client = TestClient(app)
    baselines = []
    for implementation in ("manual", "library"):
        catalog = client.get("/api/v1/v5/models", params={"implementation": implementation}).json()
        assert catalog["selected_count"] == 36
        metrics = {(r["model_id"], r["task_id"]): r["selected"] for r in catalog["items"]}
        for entity, tasks in (("post", ["post_topic", "post_sentiment", "post_spam"]),
                              ("comment", ["comment_role", "comment_sentiment", "comment_spam"])):
            body = dict(text="Cho minh hoi ve lich hoc ky toi", entity_type=entity, model_ids=list(MODELS),
                        task_ids=tasks, implementation=implementation)
            payload = client.post("/api/v1/v5/predict", json=body).json()
            assert payload["implementation"] == implementation and len(payload["predictions"]) == 18
            for row in payload["predictions"]:
                assert row["status"] == "ok" and row["implementation"] == implementation
                assert row["label"] in row["validation"]["labels"] and not row["context_used"]
                assert row["validation"] == metrics[row["model_id"], row["task_id"]]
                assert row["run_id"].startswith("v6-paired-" + implementation)
                assert np.isfinite(row["score_value"])
        data = client.post("/api/v1/v5/model-search", json=dict(
            query="đăng ký môn học", implementation=implementation, top_k=3)).json()
        assert data["implementation"] == implementation and data["test_locked"]
        assert data["corpus_counts"] == {"post": 1507, "comment": 6829}
        assert len(data["models"]) == 6
        assert all(r["status"] == "ok" and r["implementation"] == implementation
                   and r["run_id"].startswith("v6-paired-" + implementation)
                   and len(r["results"]["post"]) == len(r["results"]["comment"]) == 3 for r in data["models"])
        baselines.append(data["baseline"])
    assert baselines[0] == baselines[1]
