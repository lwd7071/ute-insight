from pathlib import Path
import json
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.manual_comparison import create_router

MODELS = ["naive_bayes", "knn", "logistic_regression", "svm", "decision_tree", "random_forest"]
TASKS = ["post_topic", "post_sentiment", "post_spam", "comment_role", "comment_sentiment", "comment_spam"]


def comparison_client(root: Path):
    app = FastAPI()
    app.include_router(create_router(root))
    return TestClient(app)


def create_rows():
    return [dict(task=t, model=m, implementation=i, macro_f1=.6, accuracy=.7,
                 precision_macro=.65, recall_macro=.64, fit_seconds=.02,
                 predict_seconds=.01, train_count=20, validation_count=10,
                 labels=["0", "1"], confusion_matrix=[[4, 1], [2, 3]],
                 per_class=[], config={"seed": 42}, raw_text="DO NOT EXPORT")
            for m in MODELS for t in TASKS for i in ("manual", "library")]


def write_results(root, rows):
    path = root / "reports/team_v6_manual/results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": "fixture", "protocol": {"summary": "Fixture"},
                                "rows": rows, "raw_records": ["DO NOT EXPORT"]}), encoding="utf-8")


def test_unavailable_until_complete(tmp_path):
    c = comparison_client(tmp_path)
    url = "/api/v1/evaluation/manual-comparison"
    assert c.get(url).json()["status"] == "unavailable"
    write_results(tmp_path, create_rows()[:-1])
    assert c.get(url).json()["status"] == "unavailable"


def test_paired_aggregate_only(tmp_path):
    rows = create_rows()
    write_results(tmp_path, rows)
    c = comparison_client(tmp_path)
    url = "/api/v1/evaluation/manual-comparison"
    response = c.get(url)
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["test_locked"] and payload["split"] == "validation"
    assert len(payload["rows"]) == 72
    assert "DO NOT EXPORT" not in response.text
    rows[0]["train_count"] = 21
    write_results(tmp_path, rows)
    assert c.get(url).json()["status"] == "unavailable"
    rows[0]["train_count"] = 20
    rows[0]["confusion_matrix"][0][0] = 9
    write_results(tmp_path, rows)
    assert c.get(url).json()["status"] == "unavailable"
