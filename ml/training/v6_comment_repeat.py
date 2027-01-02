"""Paired fixed-recipe grouped re-fits for V6 Comment Sentiment. Train only."""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from ml.preprocessing.data import ROOT, digest, read_csv, write_json
from ml.preprocessing.text import independent_seed, load_dictionary
from ml.training.v6os36_roster import (
    PROTOCOL,
    RETAINED,
    SPECS,
    A,
    D,
    P,
    checked,
    read,
    sha_ids,
)
from ml.training.v6os36_run import (
    PIN,
    blocks,
    cohort,
    divide,
    infer,
    seal,
    target,
    train,
)
from ml.training.v6x_b import (
    PREVIOUS,
    Search,
    as_matrix,
    build_anchor,
    fit_and_predict,
    guard_fit,
    load_train,
)

T = "comment_sentiment"
TASK = SPECS[T]
LS = TASK["labels"]
LR = "logistic_regression"
MS = (LR, "svm")
# Preserve both arms even when a candidate did worse on prior Validation.
PRIMARY = {LR: "control", "svm": "oversampled"}
ARMS = ("prior", "prior_real", "control", "oversampled")
SEEDS = (20270121, 20270122, 20270123, 20270124)
OUT = D / "v6_comment_repeat"
REP = OUT / "reports"


def plans(rs):
    labels = target(T, rs)
    groups = np.asarray([r["component"] for r in rs])
    ref = np.array([r["fold"] for r in rs])
    yield "reference", ref
    for seed in SEEDS:
        folds = np.full(len(rs), -1)
        for f, (_, ix) in enumerate(
            StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(
                np.zeros(len(rs)), labels, groups
            )
        ):
            folds[ix] = f
        assert set(folds) == {0, 1, 2} and not np.array_equal(ref, folds)
        yield str(seed), folds


def old_parts(rs):
    real, entries, syn, _ = load_train()
    dictionary = independent_seed(load_dictionary(ROOT / "configs/teencode.json"))
    base = build_anchor(
        read(PREVIOUS / "experiment.json")["results"][T + "/" + LR]["primary"][
            "selection"
        ]
    )
    svm = read(A / "v6x/b/selection.json")[T + "/svm"]["selected"]
    configs = {LR: base, "svm": {k: v for k, v in svm.items() if k != "score"}}
    out = {}
    for m, conf in configs.items():
        score = "decision_score" if m == "svm" else "probability_uncalibrated"
        session = Search(
            m, T, TASK, score, PROTOCOL["seed"], real, syn, entries[T], dictionary
        )
        records, extra = session.parts(conf)
        byid = {r["entity_id"]: r for r in records}
        for r in rs:
            item = byid[r["id"]]
            assert (
                r["group"],
                r["post"],
                r["sentiment"],
                r["eligible"],
                r["text"],
            ) == (
                item["split_group_id"],
                item["post_id"],
                item["label"],
                item["eligible"],
                item["text_basic"],
            )
        assert len(extra) == (1087 if m == LR else 544)
        for key in ("entity_id", "post_id", "split_group_id", "text_basic"):
            assert not {r[key] for r in extra}.intersection(r[key] for r in records)
        out[m] = (conf, score, byid, extra)
    return out


def old_predict(m, parts, a, b, extra_on):
    conf, score, byid, extra = parts
    fit = [byid[r["id"]] for r in a]
    held = [dict(byid[r["id"]], split="cv_validation") for r in b]
    ext = extra if extra_on else []
    guard_fit(TASK, fit, ext, held)
    mat = as_matrix(conf, fit + ext, held)
    _, _, _, pred = fit_and_predict(
        m, score, TASK, PROTOCOL["seed"], conf, mat, len(ext)
    )
    assert [x["entity_id"] for x in pred] == [r["id"] for r in b]
    return np.array([LS.index(z["predicted_label"]) for z in pred])


def save_once(path, data):
    if path.exists():
        assert read(path) == data, path
    else:
        write_json(path, data)


def run():
    cfg = seal()[T]
    keep = read(checked(RETAINED, PIN))
    for m in MS:
        for k, v in keep["pairs"][T + "/" + m]["models"].items():
            checked(Path(k), v)
    rs = cohort("train")["comment"]
    old = old_parts(rs)
    pt = list(plans(rs))
    files = [
        Path(__file__),
        D / "selection.json",
        A / "v6x/b/selection.json",
        PREVIOUS / "experiment.json",
        ROOT / "configs/teencode.json",
    ]
    files.extend(
        Path(__file__).with_name(n + ".py")
        for n in (
            "v6x_b",
            "v6x_b_features",
            "raw_v6_bc",
            "v6sem_core",
            "v6os36_models",
            "v6os36_run",
            "features",
        )
    )
    manifest = dict(
        roster=PIN,
        primary=PRIMARY,
        arms=list(ARMS),
        seeds=list(SEEDS),
        data="regroup development only",
        n=len(rs),
        fit=sum(r["eligible"] for r in rs),
        old={m: old[m][0] for m in MS},
        new={m: cfg[m]["cfg"] for m in MS},
        plan={
            s: [
                sha_ids(r["id"] for r, f in zip(rs, idx, strict=True) if f == i)
                for i in range(3)
            ]
            for s, idx in pt
        },
        inputs={str(p): digest(p) for p in files},
        test_opened=False,
    )
    save_once(OUT / "plan.json", manifest)
    version = digest(OUT / "plan.json")
    for scheme, idx in pt:
        subset = [dict(r, fold=int(f)) for r, f in zip(rs, idx, strict=True)]
        for f in range(3):
            path = OUT / (scheme + "_" + str(f) + ".json")
            if path.exists():
                assert read(path)["plan"] == version
                continue
            a, b, y, ix, audit = divide(T, subset, f)
            truth = target(T, b)
            assert (
                audit["held_ids"] == manifest["plan"][scheme][f]
                and len(set(truth)) == 3
            )
            if scheme == "reference":
                (orig,) = [
                    r
                    for r in read_csv(P / "folds.csv")
                    if r["task"] == T and r["fold"] == str(f)
                ]
                assert orig == {k: str(v) for k, v in audit.items()}
            _, x, z = blocks(T, a, y, b)
            scores = {}
            predictions = {}
            for m in MS:
                scores[m] = {}
                predictions[m] = {}
                for j, arm in enumerate(ARMS):
                    if j < 2:
                        p = old_predict(m, old[m], a, b, j == 0)
                    else:
                        est = train(T, m, cfg[m]["cfg"], x, ix[j - 2], y)
                        p = infer(T, m, est, z)
                    value = float(
                        f1_score(
                            truth, p, average="macro", labels=[0, 1, 2], zero_division=0
                        )
                    )
                    if scheme == "reference" and j >= 2:
                        (exp,) = [
                            r
                            for r in read_csv(P / "trials.csv")
                            if r["task"] == T
                            and r["model"] == m
                            and r["arm"] == arm
                            and r["chosen"] == "1"
                        ]
                        assert abs(float(exp["fold" + str(f)]) - value) < 1e-10
                    scores[m][arm] = value
                    predictions[m][arm] = p.tolist()
            audit["synthetic_prior_lr"] = len(old[LR][3])
            audit["synthetic_prior_svm"] = len(old["svm"][3])
            audit["components"] = len(set(r["component"] for r in b))
            audit["overlap_exact_comment_texts"] = len(
                {r["text"] for r in a} & {r["text"] for r in b}
            )
            save_once(
                path,
                dict(
                    plan=version,
                    audit=audit,
                    scores=scores,
                    predictions=predictions,
                    ids=[r["id"] for r in b],
                    groups=[r["component"] for r in b],
                    truth=truth.tolist(),
                ),
            )
            print(
                scheme,
                f,
                len(a),
                len(b),
                [
                    (m, round(scores[m]["prior"], 4), round(scores[m][PRIMARY[m]], 4))
                    for m in MS
                ],
                flush=True,
            )
    assert digest(OUT / "plan.json") == version
    print("completed", version, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        if sys.argv[1:] == ["fit"]:
            run()
        else:
            raise ValueError("Use fit")
