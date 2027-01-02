"""Dependencies of the retained V6 classifiers and paired experiments."""

from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from ml.preprocessing.data import digest
from ml.preprocessing.data import read_csv as read_csv
from ml.preprocessing.data import write_csv as write_csv
from ml.training.config import registries
from ml.training.v6regroup_split import freeze, sha_ids
from ml.training.v6sem_encode import rows
from ml.training.v6x_report import group_ci as group_ci
from ml.training.v6x_report import read as read
from ml.training.v6x_report import verify as verify

A = Path("artifacts")

R = Path("reports/models_a")

RETAINED = A / "v6os36" / "retained.json"
# Keep a fresh experiment separate from both the retained slate and published metrics.
D = A / "v6_paired_refit"

P = D / "reports"

POST = "post_sentiment"

MODELS = (
    "naive_bayes",
    "knn",
    "logistic_regression",
    "svm",
    "decision_tree",
    "random_forest",
)

TASKS = (
    POST,
    "comment_sentiment",
    "post_topic",
    "comment_role",
    "post_spam",
    "comment_spam",
)

SPECS, _, PROTOCOL = registries()
if not __debug__ or PROTOCOL["test"]["enabled"] or set(SPECS) != set(TASKS):
    raise RuntimeError("V6 requires normal assertions and Test disabled")

SPLIT = "3661971b2e5cd02a28681f39598d8715d64b8dba0e8b40871ab240526449b3c4"

SEAL = "778d483dc8ee19db5ed2ccf32bc3a6303760561aa76c992061c3febcf4d24e22"


def checked(path, sha):
    assert path.is_file() and digest(path) == sha, path
    return path


def verify_split():
    checked(A / "v6regroup/split.json", SPLIT)
    checked(A / "v6regroup/selection.json", SEAL)
    return freeze()


def aligned(records, ids, y, ls, field, pred):
    bank = {r[field]: r for r in records}
    assert len(records) == len(bank) == len(ids) == len(set(ids)) and set(bank) == set(
        ids
    )
    assert all(bank[i].get("true_label", v) == v for i, v in zip(ids, y, strict=True))
    p = [bank[i][pred] for i in ids]
    assert set(p) <= set(ls) and set(y) == set(ls)
    return np.array(p)


def stats(y, p, ls, common, classes, cells):
    cm = confusion_matrix(y, p, labels=ls)
    assert cm.sum() == len(y) == len(p)
    tp = cm.diagonal()
    n = cm.sum(1)
    k = cm.sum(0)
    prec = tp / k.clip(1)
    rec = tp / n.clip(1)
    f = 2 * tp / (n + k).clip(1)
    for i, label in enumerate(ls):
        classes.append(
            dict(
                **common,
                label=label,
                support=n[i],
                tp=tp[i],
                fp=k[i] - tp[i],
                fn=n[i] - tp[i],
                precision=prec[i],
                recall=rec[i],
                f1=f[i],
            )
        )
        for j, b in enumerate(ls):
            cells.append(dict(**common, actual=label, predicted=b, n=cm[i, j]))
    return dict(
        **common,
        n=len(y),
        macro_f1=float(f.mean()),
        accuracy=float(tp.sum() / len(y)),
        macro_precision=float(prec.mean()),
        macro_recall=float(rec.mean()),
        above60=int(f.mean() > 0.60),
    )


def original():
    man = verify_split()
    val = {k: rows("validation", k) for k in ("post", "comment")}
    ids = {k: [r[k + "_id"] for r in v] for k, v in val.items()}
    assert len(ids["post"]) == 266 and len(ids["comment"]) == 1205
    assert (
        sha_ids(ids["post"])
        == "bdc2ff21345a6cf90933578e7fbbf741c3f64dd4dbc0d16aea5f561ace8b40da"
    )
    byid = {r["post_id"]: r for r in man}
    assert all(
        byid[r["post_id"]]["role"] == "original_validation"
        and r["split_group_id"] == byid[r["post_id"]]["original_group"]
        for v in val.values()
        for r in v
    )
    assert Counter(r["sentiment"] for r in val["post"]) == dict(
        negative=32, neutral=227, positive=7
    )
    return val, ids
