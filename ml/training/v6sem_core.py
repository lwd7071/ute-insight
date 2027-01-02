"""Frozen E5, fold-local projection and two-level classification for V6."""

import hashlib
import json

import numpy as np
from scipy import sparse as sp
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from ml.preprocessing.data import read_csv
from ml.training.config import registries
from ml.training.raw_v6_a import V5
from ml.training.v6sem_encode import D, digest, rows
from ml.training.v6x_ac import concepts
from ml.training.v6x_c_features import TOPIC_PATTERNS, concept_counts
from ml.training.v6x_post_features import signals

SEED = 20270102
TASKS = ("post_sentiment", "post_topic", "comment_sentiment")


def data(part):
    if (
        not __debug__
        or part not in ("train", "validation")
        or registries()[2]["test"]["enabled"]
    ):
        raise ValueError("Unauthorized split or runtime")
    vecpath = D / (part + ".npy")
    ref = json.loads((D / (part + ".json")).read_text())
    assert digest(vecpath) == ref["sha256"]
    x = np.load(vecpath)
    a, b = rows(part, "post"), rows(part, "comment")
    texts = [r["text_basic"] for r in a + b]
    assert ref["text_hash"] == hashlib.sha256(json.dumps(texts).encode()).hexdigest()
    parent = {r["post_id"]: i for i, r in enumerate(a)}
    anchors = np.load(D / "anchors.npy")
    dots = (x @ anchors.reshape(-1, x.shape[1]).T).reshape(len(x), -1, 4)
    match = dots.max(2)
    rel = match - match.mean(1, keepdims=True)
    scores = np.stack([rel[:, :5].max(1), rel[:, 5:9].max(1), rel[:, 9:13].max(1)], 1)
    sem = np.hstack([rel, scores, scores - scores[:, [1, 2, 0]]]).astype("f")
    cues = np.column_stack(
        [np.stack([signals(t) for t in texts]), concepts(a + b).toarray()]
    ).astype("f")
    top = concept_counts(a, "text_basic", TOPIC_PATTERNS)
    res = {"post": [], "comment": []}
    for i, r in enumerate(a + b):
        j = parent[r["post_id"]]
        assert a[j]["split_group_id"] == r["split_group_id"]
        kind = "post" if i < len(a) else "comment"
        res[kind].append(
            dict(
                id=r[kind + "_id"],
                g=r["split_group_id"],
                post=r["post_id"],
                text=r["text_basic"],
                eligible=r["sentiment_eligible"] == "1",
                sentiment=r["sentiment"],
                topic=r.get("topic"),
                e=x[i],
                par=x[j],
                sem=sem[i],
                cue=cues[i],
                top=top[i] if i < len(a) else None,
            )
        )
    return res


def getfolds(tr, tid):
    kind, target = tid.split("_")
    items = tr[kind]
    pin = V5 / "cv_manifest.csv"
    assert (
        digest(pin)
        == "ed52009b03dd4e6d4fac7fd11965424f105649281c20423fdaf6692d1f3268e0"
    )
    manifest = {r["entity_id"]: r for r in read_csv(pin) if r["task_id"] == tid}
    assert len(manifest) == len(items) and all(
        manifest[r["id"]]["split_group_id"] == r["g"] for r in items
    )
    fixed = np.array([int(manifest[r["id"]]["cv_validation_fold"]) for r in items])
    g = np.array([r["g"] for r in items])
    y = np.array(
        [
            r[target] if target == "topic" or r["eligible"] else "excluded_" + r[target]
            for r in items
        ]
    )
    # Stratify on the class, then use eligibility counts to break imbalances. No model outputs.
    labels = np.array([r[target] for r in items])
    best = None
    for seed in range(SEED, SEED + 24):
        out = np.full(len(y), -1)
        for f, (_, h) in enumerate(
            StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(
                np.zeros(len(y)), labels, g
            )
        ):
            out[h] = f
        cost = sum(
            np.var(np.bincount(out[y == c], minlength=3) / (y == c).sum())
            for c in np.unique(y)
            if (y == c).sum() >= 6
        )
        if best is None or cost < best[0]:
            best = (cost, seed, out)
    assert not np.array_equal(fixed, best[-1])
    return fixed, best[-1], best[1]


def split(tr, tid, fold=None, f=None, va=None):
    kind, target = tid.split("_")
    assert (va is None) == (fold is not None)
    testrows = (
        va[kind]
        if va is not None
        else [r for r, k in zip(tr[kind], fold, strict=True) if k == f]
    )
    groups = {r["g"] for r in testrows}
    fitrows = (
        tr[kind]
        if va is not None
        else [r for r, k in zip(tr[kind], fold, strict=True) if k != f]
    )
    assert not groups.intersection(r["g"] for r in fitrows)
    eligible = [r for r in fitrows if target != "sentiment" or r["eligible"]]
    good = {s["g"] for s in eligible}
    aux = (
        [r for r in tr["comment"] if r["g"] in good and r["eligible"]]
        if tid == "post_sentiment"
        else []
    )
    assert not groups.intersection(r["g"] for r in eligible + aux)
    assert not {r["post"] for r in testrows}.intersection(
        r["post"] for r in eligible + aux
    )
    return eligible, testrows, aux


def sparse(x):
    return sp.csr_matrix(x, dtype=np.float32)


def cat(*xs):
    return sp.hstack(xs, format="csr", dtype=np.float32)


def pair(x):
    return np.column_stack([np.maximum(x, 0), np.maximum(-x, 0)])


class Blocks:
    def __init__(self, tid):
        self.tid = tid
        self.target = tid.split("_")[1]

    def words(self, rs):
        return [r["text"] for r in rs]

    def fit(self, rs):
        assert all(r["eligible"] for r in rs) or self.target == "topic"
        self.vec = TfidfVectorizer(
            ngram_range=(1, 2),
            dtype=np.float32,
            sublinear_tf=True,
            max_features=22000,
            token_pattern=r"(?u)\b\w+\b",
        )
        w = self.vec.fit_transform(self.words(rs))
        y = [r[self.target] for r in rs]
        self.keep = np.argsort(np.nan_to_num(chi2(w, y)[0]))[-120:]
        self.mu = np.mean([r["e"] for r in rs], 0)
        self.pm = np.mean([r["par"] for r in rs], 0)
        raw = np.stack([r["sem"] for r in rs])
        self.avg = raw.mean(0)
        self.std = raw.std(0).clip(0.0001)
        return self

    def transform(self, rs):
        w = self.vec.transform(self.words(rs))
        e = normalize(np.stack([r["e"] for r in rs]) - self.mu)
        parent = normalize(np.stack([r["par"] for r in rs]) - self.pm)
        raw = np.stack([r["sem"] for r in rs])
        sem = ((raw - self.avg) / self.std).clip(-5, 5)
        learned = np.stack([r["top" if self.target == "topic" else "cue"] for r in rs])
        return w, e, parent, sem, learned, w[:, self.keep].toarray()


def design(blocks, m, mode):
    w, e, parent, sem, cue, small = blocks
    if m in ("random_forest", "decision_tree"):
        if mode == "lex":
            return np.column_stack([small, cue])
        if mode == "embed":
            return np.column_stack([sem, e[:, ::6]])
        if mode == "anchor":
            return np.column_stack([cue, sem])
        return np.column_stack([small, cue, sem])
    nb = m == "naive_bayes"
    emb = sparse(normalize(pair(e)) if nb else e)
    cue = normalize(sparse(cue))
    sem = normalize(sparse(pair(sem) if nb else sem))
    if mode == "lex":
        return cat(w, cue * 0.8)
    if mode == "embed":
        return emb
    if mode == "anchor":
        return cat(w, cue, sem * 0.65)
    if mode == "context":
        return cat(
            w,
            cue * 0.8,
            emb,
            sem * 0.35,
            sparse(normalize(pair(parent)) if nb else parent) * 0.27,
        )
    return cat(w, cue * 0.8, emb, sem * 0.35)


def estimator(model, param):
    if model == "naive_bayes":
        return MultinomialNB(alpha=0.12) if param == 0 else ComplementNB(alpha=0.35)
    if model == "logistic_regression":
        return LogisticRegression(
            C=3 if not param else 0.7, solver="lbfgs", max_iter=600
        )
    if model == "svm":
        return LinearSVC(
            C=0.25 if not param else 1.5, dual="auto", random_state=SEED, max_iter=5000
        )
    if model == "decision_tree":
        return DecisionTreeClassifier(
            min_samples_leaf=5 if not param else 12,
            max_depth=12 if not param else 7,
            random_state=SEED,
        )
    if model == "random_forest":
        return RandomForestClassifier(
            n_estimators=96,
            min_samples_leaf=2 if not param else 1,
            max_depth=18 if not param else None,
            n_jobs=1,
            random_state=SEED,
        )
    raise ValueError(model)


class Predictor:
    def __init__(self, model, config):
        self.model = model
        self.cfg = config

    def fit(self, x, y, source):
        self.classes = np.unique(y)
        self.models = []
        if self.cfg["two"]:
            assert "neutral" in self.classes
            group = np.where(y == "neutral", "neutral", "affect")
            masks = [(np.ones(len(y), bool), group), (y != "neutral", y)]
        else:
            masks = [(np.ones(len(y), bool), y)]
        for mask, target in masks:
            z = target[mask]
            weights = source[mask]
            labels, idx = np.unique(z, return_inverse=True)
            n = np.bincount(idx, weights=weights)
            cw = (n.sum() / len(n) / n) ** self.cfg["power"]
            if self.model == "knn":
                self.models.append((normalize(x[mask]), idx, labels, cw, weights))
            else:
                sw = weights * cw[idx]
                self.models.append(
                    estimator(self.model, self.cfg["param"]).fit(
                        x[mask], z, sample_weight=sw / sw.mean()
                    )
                )
        return self

    def predict(self, x):
        def predict_one(model, z):
            if self.model != "knn":
                return model.predict(z)
            train, idx, ls, cw, weights = model
            k = [11, 5, 23][self.cfg["param"]]
            pred = []
            for i in range(0, z.shape[0], 256):
                S = (normalize(z[i : i + 256]) @ train.T).toarray()
                # Stable ties, training order only. Distance votes plus fit-side class correction.
                top = np.argsort(-S, kind="stable", axis=1)[:, :k]
                votes = weights[top] / np.maximum(
                    1e-5, 1 - np.take_along_axis(S, top, 1)
                )
                counts = np.stack(
                    [(votes * (idx[top] == j)).sum(1) for j in range(len(ls))], 1
                )
                pred.extend(ls[(counts * cw).argmax(1)])
            return np.asarray(pred)

        p = predict_one(self.models[0], x)
        if len(self.models) == 1:
            return p
        p = p.astype(object)
        mask = p == "affect"
        if mask.any():
            p[mask] = predict_one(self.models[1], x[mask])
        return p.astype(str)
