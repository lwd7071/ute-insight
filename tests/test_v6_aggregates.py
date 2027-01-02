"""Verify the public summaries without reading a single observation."""

from pathlib import Path
from itertools import product

import numpy as np

from ml.preprocessing.data import read_csv
from ml.training.v6os36_roster import TASKS, MODELS, SPECS

ROOT = Path(__file__).resolve().parents[1] / "reports/team_v6_retained"


def table(name):
    return read_csv(ROOT / (name + ".csv"))


def test_complete_retained_validation():
    metrics = table("retained")
    cls = table("retained_classes")
    cells = table("retained_confusion")
    live = {r["pair"]: r for r in table("live")}
    assert len(metrics) == len(live) == 36
    assert {(r["task"], r["model"]) for r in metrics} == set(product(TASKS, MODELS))
    assert sum(float(r["lo95"]) > 0.6 for r in metrics) == 21
    assert (
        sum(float(r["min_after_deletion"]) > 0.6 for r in table("leave_one_group_out"))
        == 31
    )
    for r in metrics:
        t, m = r["task"], r["model"]

        def subset(rows):
            return [s for s in rows if (s["task"], s["model"]) == (t, m)]

        labels = SPECS[t]["labels"]
        grid = subset(cells)
        assert len(grid) == len(labels) ** 2
        counts = {(s["actual"], s["predicted"]): int(s["n"]) for s in grid}
        cm = np.array([[counts[a, b] for b in labels] for a in labels])
        assert cm.min() >= 0 and cm.sum() == int(r["n"]) == (
            266 if t.startswith("post_") else 1205
        )
        rows = subset(cls)
        assert len(rows) == len(labels)
        per = {s["label"]: s for s in rows}
        tp = cm.diagonal()
        support = cm.sum(axis=1)
        pred = cm.sum(axis=0)
        p = tp / pred.clip(1)
        recall = tp / support.clip(1)
        f1 = 2 * tp / (support + pred).clip(1)
        for i, k in enumerate(labels):
            item = per[k]
            assert [int(item[a]) for a in ("support", "tp", "fp", "fn")] == [
                support[i],
                tp[i],
                pred[i] - tp[i],
                support[i] - tp[i],
            ]
            np.testing.assert_allclose(
                [float(item[a]) for a in ("precision", "recall", "f1")],
                [p[i], recall[i], f1[i]],
                rtol=0,
                atol=1e-10,
            )
        if t == "post_sentiment":
            assert int(per["positive"]["support"]) == 7
        fit = live[t + "/" + m]
        assert int(fit["train_count"]) == sum(
            int(fit[k]) for k in ("real_fit", "synthetic_fit", "oversample_extra")
        )
        assert fit["source"] == r["source"] and fit["branch"] == r["branch"]
        assert f1.mean() > 0.60
        for s in (r, fit):
            np.testing.assert_allclose(
                [
                    float(s[k])
                    for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
                ],
                [tp.sum() / cm.sum(), p.mean(), recall.mean(), f1.mean()],
                rtol=0,
                atol=1e-10,
            )


def test_repeat_candidates_are_distinct_from_retained():
    for model, arm in (("logistic_regression", "control"), ("svm", "oversampled")):
        (retained,) = [
            r
            for r in table("retained")
            if r["task"] == "comment_sentiment" and r["model"] == model
        ]
        (score,) = [
            r
            for r in table("repeat_validation")
            if (r["model"], r["arm"]) == (model, arm)
        ]
        (contrast,) = [
            r
            for r in table("repeat_contrasts")
            if (r["model"], r["old"], r["new"]) == (model, "prior", arm)
        ]
        assert int(contrast["folds_won"]) == 12
        assert (
            score["retained"] == retained["macro_f1"]
            and score["candidate"] != score["retained"]
        )
