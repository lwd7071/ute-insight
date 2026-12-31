"""B10/B11 HTTP contracts; real optional local artifacts and no Test."""
import csv
import io
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

def test_registry_evaluation_and_exports(client):
    get=lambda path: client.get("/api/v1"+path)
    info=get("/models").json()
    assert info["total"]==36 and info["test_locked"]
    assert len(get("/models?model_id=svm").json()["items"])==6
    assert get("/models/user@example.com").status_code==404
    assert get("/evaluation?split=test").status_code==422
    page=get("/evaluation?selected_only=true").json()
    assert all(x["split"]=="validation" and x["selection_status"]=="provisional" for x in page["items"])
    export=get("/exports/evaluation?format=csv&selected_only=true")
    rows=list(csv.DictReader(io.StringIO(export.text)))
    assert len(rows)==page["total"] and all(r["run_id"] and r["split"]=="validation" for r in rows)
    assert get("/exports/evaluation?split=test").status_code==422
    for r in page["items"][:2]:
        detail=get("/models/"+r["run_id"]).json()
        assert detail["run"]["run_id"]==r["run_id"]
        errors=get("/evaluation/"+r["run_id"]+"/errors")
        assert errors.status_code in (200,404)
        if errors.status_code==200:
            assert all(x["split"]=="validation" and x["true_label"]!=x["predicted_label"] for x in errors.json()["items"])

def test_analytics_sources(client):
    gold=client.get("/api/v1/analytics").json()
    assert sum(gold["visible_counts"].values())==3583 and not gold["errors"]
    assert sum(gold["labels"]["post_topic"].values())==gold["visible_counts"]["post"]
    result=client.get("/api/v1/analytics?label_source=predicted&prediction_model_id=svm").json()
    assert result["label_source"]=="predicted"
    if result["errors"]:
        assert not result["labels"] and result["errors"][0]["code"]=="predicted_labels_unavailable"
    else:
        assert len(result["label_runs"])==6 and all(x["model_id"]=="svm" for x in result["label_runs"].values())
        assert result["visible_counts"]==gold["visible_counts"]

def test_prediction_expanded_routes(client):
    body={"text":"dang ky hoc phan","model_ids":["logistic_regression","svm","random_forest"],"task_ids":["post_topic"]}
    post=client.post("/api/v1/predict/post",json=body).json()
    assert len(post["predictions"])==3 and "post_topic" in post["agreement_by_task"]
    assert all(p["run_id"] if p["status"]=="ok" else p["label"] is None for p in post["predictions"])
    assert client.post("/api/v1/predict/post",json={**body,"parent_text":"context"}).status_code==422
    comment=client.post("/api/v1/predict/comment",json={**body,"task_ids":["comment_role"],"parent_text":"academic schedule"}).json()
    assert comment["entity_type"]=="comment" and len(comment["predictions"])==3
    thread=client.post("/api/v1/predict/thread",json={"post_text":"academic schedule","comments":["hello"],"model_ids":["svm"]}).json()
    assert len(thread["post"]["predictions"])==3 and len(thread["comments"][0]["predictions"])==3
    batch=client.post("/api/v1/predict/batch",json={"entity_type":"post","items":[{"text":"study"},{"text":"exam"}],"model_ids":["svm"],"task_ids":["post_topic"]}).json()
    assert len(batch["items"])==2 and batch["dataset_version"]=="csv-77e7dc2e929b"
    assert client.post("/api/v1/predict/batch",json={"entity_type":"post","items":[],"model_ids":["svm"],"task_ids":["post_topic"]}).status_code==422

def test_openapi_extended(client):
    paths=client.get("/openapi.json").json()["paths"]
    for path in ("/models","/models/{run_id}","/experiments","/evaluation","/evaluation/{run_id}/errors","/analytics",
                 "/predict/post","/predict/comment","/predict/thread","/predict/batch","/exports/evaluation"):
        assert "/api/v1"+path in paths
