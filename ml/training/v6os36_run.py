"""CV, sealed fit, original Validation and replay. Invoke as a module."""

import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from ml.preprocessing.data import digest, read_csv, write_csv, write_json
from ml.training.v6os36_models import (
    TextFeatures,
    configs,
    duplicate_indices,
    eligible,
    infer,
    inputs,
    post_view,
    similarity,
    train,
)
from ml.training.v6os36_roster import (
    MODELS,
    POST,
    RETAINED,
    SPECS,
    TASKS,
    A,
    D,
    P,
    checked,
    read,
    sha_ids,
    verify_split,
)
from ml.training.v6regroup_models import dataset
from ml.training.v6regroup_run import selected
from ml.training.v6sem_encode import rows
from ml.training.v6tri_core import source
from ml.training.v6tri_robust import enrich

ARMS = ("control", "oversampled")
PIN = "94e63928687d39f0bf1286f1eb3075ee60f69a3ec37d343c5913f5d779624f37"
POLICY = "Fixed prior KNN/SVM Post. Other models maximize mean of both arms across 3 development group folds. Tie lower SD then grid order. No arm choice. Full original Validation."


def code():
    return {f.name: digest(f) for f in sorted(Path(__file__).parent.glob("v6*.py"))}


def cohort(part):
    if part not in ("train", "validation"):
        raise ValueError("Unauthorized split")
    man = verify_split()
    bypost = {r["post_id"]: r for r in man}
    bycomment = {
        r["comment_id"]: r for r in read_csv(A / "v6regroup/comment_inheritance.csv")
    }
    role = "development" if part == "train" else "original_validation"
    if part == "train":
        bank, _ = dataset()
        bank["post"] = [r for r in bank["post"] if r["role"] == role]
    else:
        bank = source(part)
        enrich(bank["post"])
    parents = {r["post"]: r["text"] for r in bank["post"]}
    forbidden = (
        {s["component"] for s in man if s["role"] == "development"}
        if part == "validation"
        else {s["component"] for s in man if s["role"] != "development"}
    )
    for k, rs in bank.items():
        raw = {
            r[k + "_id"]: r
            for r in rows(part, k)
            if bypost[r["post_id"]]["role"] == role
        }
        assert len(raw) == len(rs) and set(raw) == {r["id"] for r in rs}
        for r in rs:
            ref = raw[r["id"]]
            s = bypost[r["post"]]
            assert s["role"] == role and s["component"] not in forbidden
            assert (
                ref["post_id"] == r["post"]
                and ref["split_group_id"] == s["original_group"]
            )
            if k == "comment":
                q = bycomment[r["id"]]
                assert (
                    q["role"] == role
                    and q["post_id"] == r["post"]
                    and q["component"] == s["component"]
                )
            assert ref["text_basic"] == r["text"] and ref["sentiment"] == r["sentiment"]
            assert (ref["sentiment_eligible"] == "1") == r["eligible"]
            r.update(
                parent_text=parents[r["post"]],
                component=s["component"],
                group=s["original_group"],
                fold=int(s["inner_-1"]),
                role=role,
                is_spam=ref["is_spam"],
                comment_role=ref.get("comment_role"),
            )
    assert [len(bank[k]) for k in ("post", "comment")] == (
        [920, 4259] if part == "train" else [266, 1205]
    )
    return bank


def target(t, a):
    task = SPECS[t]
    return np.array([task["labels"].index(r[task["target"]]) for r in a], int)


def divide(t, rs, f):
    assert f in (-1, 0, 1, 2) and all(
        r["role"] == "development" and r["fold"] in (0, 1, 2) for r in rs
    )
    a = [r for r in rs if r["fold"] != f and eligible(t, r)]
    b = [r for r in rs if r["fold"] == f]
    for key in ("id", "post", "group", "component"):
        assert not {r[key] for r in a}.intersection(r[key] for r in b)
    y = target(t, a)
    ix = duplicate_indices(t, y)
    labels = SPECS[t]["labels"]
    count = lambda v: json.dumps(dict(Counter(labels[i] for i in v)), sort_keys=True)
    audit = dict(
        task=t,
        fold=f,
        unique=len(a),
        extra=len(ix) - len(a),
        held=len(b),
        group_overlap=0,
        parent_overlap=0,
        fit_counts=count(y),
        oversampled_counts=count(y[ix]),
        held_counts=count(target(t, b)),
        fit_ids=sha_ids(r["id"] for r in a),
        extra_ids=sha_ids(a[i]["id"] for i in ix[len(a) :]),
        held_ids=sha_ids(r["id"] for r in b),
    )
    if f == -1:
        assert len(a) == {POST: 759, "comment_sentiment": 3320}.get(t, len(rs))
        if t == POST:
            assert len(ix) == 777 and list(np.bincount(y)) == [113, 628, 18]
    return a, b, y, (np.arange(len(y)), ix), audit


def blocks(t, a, y, b=None):
    if t == POST:
        return None, post_view(a), post_view(b) if b else None
    x = inputs(a)
    pre = TextFeatures(t).fit(x, y)
    return pre, pre.transform(x), pre.transform(inputs(b)) if b else None


def macro(y, p, k):
    cm = np.bincount(k * y + p, minlength=k * k).reshape(k, k)
    return float(np.mean(2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)).clip(1)))


def search(t, rs):
    scores = {m: np.zeros((len(configs(t, m)), 2, 3)) for m in MODELS}
    audits = []
    for f in range(3):
        a, b, y, indices, audit = divide(t, rs, f)
        audits.append(audit)
        _, x, z = blocks(t, a, y, b)
        sim = similarity(z["knn"], x["knn"]) if t != POST else None
        truth = target(t, b)
        for m in MODELS:
            for i, c in enumerate(configs(t, m)):
                for j, ix in enumerate(indices):
                    model = train(t, m, c, x, ix, y)
                    p = infer(t, m, model, z, sim)
                    scores[m][i, j, f] = macro(truth, p, len(SPECS[t]["labels"]))
        print(
            t,
            "fold",
            f,
            "real",
            len(a),
            "extra",
            audit["extra"],
            "held",
            len(b),
            flush=True,
        )
    assert sum(d["held"] for d in audits) == len(rs)
    trials = []
    best = {}
    for m, v in scores.items():
        winner = max(range(len(v)), key=lambda i: (v[i].mean(), -v[i].std()))
        best[m] = dict(cfg=configs(t, m)[winner], cv=v[winner].mean(1).tolist())
        for i, c in enumerate(configs(t, m)):
            for j, arm in enumerate(ARMS):
                trials.append(
                    dict(
                        task=t,
                        model=m,
                        arm=arm,
                        cfg=json.dumps(c),
                        chosen=int(i == winner),
                        mean=v[i, j].mean(),
                        sd=v[i, j].std(),
                        fold0=v[i, j, 0],
                        fold1=v[i, j, 1],
                        fold2=v[i, j, 2],
                    )
                )
    if t == POST:
        for m in ("knn", "svm"):
            prev = selected()[m]["oversampled"]
            assert best[m]["cfg"] == {k: prev["cfg"][k] for k in ("view", "size")}
            assert abs(best[m]["cv"][1] - prev["cv"]) < 1e-12
    return best, trials, audits


def select():
    if D.exists():
        raise FileExistsError("Use a clean experiment workspace")
    checked(RETAINED, PIN)
    D.mkdir(parents=True, exist_ok=False)
    start = code()
    bank = cohort("train")
    selected_cfg = {}
    trials = []
    audits = []
    for t in TASKS:
        rs = bank[SPECS[t]["entity"]]
        best, report, logs = search(t, rs)
        selected_cfg[t] = best
        trials.extend(report)
        audits.extend(logs + [divide(t, rs, -1)[-1]])
    assert code() == start
    write_csv(P / "trials.csv", trials)
    write_csv(P / "folds.csv", audits)
    write_json(
        D / "selection.json",
        dict(
            policy=POLICY,
            code=start,
            roster=PIN,
            selected=selected_cfg,
            files={k: digest(P / k) for k in ("trials.csv", "folds.csv")},
        ),
    )
    (D / "selection.sha256").write_text(digest(D / "selection.json") + "\n")
    print("sealed", digest(D / "selection.json"), flush=True)
    fit(bank)


def seal():
    selected()
    checked(RETAINED, PIN)
    s = read(
        checked(D / "selection.json", (D / "selection.sha256").read_text().strip())
    )
    assert s["policy"] == POLICY and s["code"] == code() and s["roster"] == PIN
    for k, v in s["files"].items():
        checked(P / k, v)
    return s["selected"]


def fit(bank=None):
    assert not (D / "fitted.json").exists()
    s = seal()
    if bank is None:
        bank = cohort("train")
    hashes = {}
    for t in TASKS:
        a, _, y, indices, audit = divide(t, bank[SPECS[t]["entity"]], -1)
        (frozen,) = [
            r for r in read_csv(P / "folds.csv") if r["task"] == t and r["fold"] == "-1"
        ]
        assert frozen == {k: str(v) for k, v in audit.items()}
        pre, x, _ = blocks(t, a, y)
        obj = {}
        for m in MODELS:
            c = s[t][m]["cfg"]
            obj[m] = {
                arm: train(t, m, c, x, ix, y)
                for arm, ix in zip(ARMS, indices, strict=True)
            }
        folder = D / "models"
        folder.mkdir(exist_ok=True)
        p = folder / (t + ".joblib")
        assert not p.exists()
        joblib.dump((pre, obj), p, compress=3)
        hashes[t] = digest(p)
        print("fit", t, len(a), len(indices[1]), flush=True)
    write_json(
        D / "fitted.json", dict(selection=digest(D / "selection.json"), models=hashes)
    )


def predict(replay=False):
    seal()
    h = read(D / "fitted.json")
    assert h["selection"] == digest(D / "selection.json")
    bank = cohort("validation")
    path = D / "predictions.csv"
    assert path.exists() == replay
    predictions = []
    pinned = {
        (r["model"], r["post_id"]): r["pred"]
        for r in read_csv(A / "v6regroup/predictions.csv")
        if r["role"] == "original_validation" and r["arm"] == "oversampled"
    }
    for t in TASKS:
        pre, obj = joblib.load(checked(D / "models" / (t + ".joblib"), h["models"][t]))
        b = bank[SPECS[t]["entity"]]
        z = post_view(b) if t == POST else pre.transform(inputs(b))
        for m in MODELS:
            for arm in ARMS:
                est = obj[m][arm]
                p = infer(t, m, est, z)
                for r, j in zip(b, p, strict=True):
                    label = SPECS[t]["labels"][j]
                    if t == POST and m in ("knn", "svm") and arm == "oversampled":
                        assert label == pinned[m, r["id"]]
                    predictions.append(
                        dict(task=t, model=m, arm=arm, id=r["id"], pred=label)
                    )
    assert len(predictions) == 52956
    if replay:
        assert read_csv(path) == predictions
    else:
        write_csv(path, predictions)
    result = dict(
        n=len(predictions),
        identical_pinned=532,
        sha=digest(path),
        fitted=digest(D / "fitted.json"),
    )
    if replay:
        assert read(D / "evaluated.json") == result
    output = D / ("replayed.json" if replay else "evaluated.json")
    assert not output.exists() or read(output) == result
    if not output.exists():
        write_json(output, result)
    print(result, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        {
            "select": select,
            "fit": fit,
            "predict": predict,
            "replay": lambda: predict(True),
        }[sys.argv[1]]()
