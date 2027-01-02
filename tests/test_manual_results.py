import json
from pathlib import Path

import numpy as np


def test_actual_report_contains_all_72_pairs_and_consistent_metrics():
    path = Path(__file__).resolve().parents[1] / "reports/team_v6_manual/results.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = report["rows"]
    assert report["version"] == "v6-bc07ac9143f6"
    assert report["protocol"]["test_scored"] is False
    assert report["protocol"]["synthetic_count"] == 0
    tasks = {"post_topic", "post_sentiment", "post_spam", "comment_role", "comment_sentiment", "comment_spam"}
    models = {"naive_bayes", "knn", "logistic_regression", "svm", "decision_tree", "random_forest"}
    arms = {"manual", "library"}
    assert len(rows) == 72
    assert {(r["task"], r["model"], r["implementation"]) for r in rows} == {
        (task, model, arm) for task in tasks for model in models for arm in arms
    }
    for r in rows:
        m = np.array(r["confusion_matrix"])
        n = 266 if r["task"].startswith("post") else 1205
        train = (1021 if r["task"] == "post_sentiment" else 4316 if r["task"] == "comment_sentiment"
                 else 1241 if r["task"].startswith("post") else 5624)
        assert m.sum() == r["validation_count"] == n
        assert r["train_count"] == train
        assert m.shape == (len(r["labels"]), len(r["labels"]))
        diag = m.diagonal()
        p = np.divide(diag, m.sum(0), out=np.zeros(len(diag)), where=m.sum(0) != 0)
        rec = np.divide(diag, m.sum(1), out=np.zeros(len(diag)), where=m.sum(1) != 0)
        f = np.divide(2 * p * rec, p + rec, out=np.zeros(len(diag)), where=p + rec != 0)
        np.testing.assert_allclose([r["accuracy"], r["precision_macro"], r["recall_macro"], r["macro_f1"]],
                                   [diag.sum()/n, p.mean(), rec.mean(), f.mean()])
        assert [c["support"] for c in r["per_class"]] == m.sum(1).tolist()
        assert r["fit_seconds"] >= 0 and r["predict_seconds"] >= 0
