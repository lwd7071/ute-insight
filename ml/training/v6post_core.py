"""Dependencies of the retained V6 classifiers and paired experiments."""

import numpy as np
from scipy import sparse as sp
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from ml.training.v6affect_core import (
    LABELS,
    POST,
    Features,
    MixedKNN,
    design,
    pair,
)
from ml.training.v6affect_refine import LocalTree

# Frozen post feature modes from the v6affect selection, also used at inference.
MODE = {
    "naive_bayes": "matched",
    "knn": "evidence",
    "logistic_regression": "evidence",
    "svm": "evidence",
    "decision_tree": "full",
    "random_forest": "matched",
}


class CommentBank:
    """Class conditional cosine statistics, at most one vote per parent group in the top neighbors."""

    def fit(self, comments):
        assert all(r["eligible"] for r in comments)
        self.refs = []
        for l in LABELS:
            rs = sorted(
                [r for r in comments if r["sentiment"] == l], key=lambda r: r["g"]
            )
            groups, idx = np.unique([r["g"] for r in rs], return_index=True)
            assert len(groups) >= 7
            self.refs.append(
                (
                    groups,
                    idx,
                    np.stack([r["e"] for r in rs]),
                    normalize(np.stack([r["vi"][1536:] for r in rs])),
                )
            )
        return self

    def project(self, rs):
        pieces = [np.vstack([r["e"], r["seg"]]) for r in rs]
        lens = [len(p) for p in pieces]
        start = np.cumsum([0] + lens[:-1])
        x = np.vstack(pieces)
        y = normalize(np.stack([r["vi"][1536:] for r in rs]))
        group = np.array([r["g"] for r in rs])
        g = np.repeat(group, lens)
        all_scores = []

        def summarize(sim, mask):
            sim[mask] = -np.inf
            top = np.partition(sim, -5, axis=1)[:, -5:]
            assert np.isfinite(top).all()
            return np.column_stack([top.max(1), top.mean(1)])

        for gs, idx, e, v in self.refs:
            raw = summarize(np.maximum.reduceat(x @ e.T, idx, axis=1), g[:, None] == gs)
            vs = summarize(
                np.maximum.reduceat(y @ v.T, idx, axis=1), group[:, None] == gs
            )
            all_scores.append(
                np.column_stack(
                    [raw[start], np.maximum.reduceat(raw, start, axis=0), vs]
                )
            )
        raw = np.stack(all_scores, 1)
        relative = raw - raw.mean(1, keepdims=True)
        return np.column_stack(
            [raw.reshape(len(rs), -1), relative.reshape(len(rs), -1)]
        )


class Reader:
    def fit(self, a, c):
        self.base = Features(POST).fit(a)
        self.bank = CommentBank().fit(c)
        raw = self.bank.project(a)
        self.mu = raw.mean(0)
        self.sd = raw.std(0).clip(0.001)
        self.local = LocalTree(POST, "full").reference(self.base.transform(a), a)
        return self

    def transform(self, rs):
        b = self.base.transform(rs)
        b["transfer"] = ((self.bank.project(rs) - self.mu) / self.sd).clip(-4, 4)
        b["tree"] = self.local.matrix(b, self.local.neighborhood(b, rs))
        return b


def matrix(b, m, transfer):
    x = b["tree"] if m == "decision_tree" else design(b, m, MODE[m])
    if not transfer:
        return x
    z = b["transfer"]
    if m in ("random_forest", "decision_tree"):
        return np.column_stack([x, z])
    if m == "knn":
        return (x[0], np.column_stack([x[1], normalize(z) * 0.78]))
    if m == "naive_bayes":
        z = pair(z)
    return sp.hstack([x, sp.csr_matrix(normalize(z) * 0.78)], format="csr")


def outputs(obj, x, m):
    if m == "knn":
        a, b = obj.x
        u, v = x
        s = v @ b.T
        if a is not None:
            s += (u @ a.T).toarray()
        s /= MixedKNN.norm(x)[:, None] * MixedKNN.norm(obj.x)[None, :]
        top = np.argsort(-s, axis=1, kind="stable")[:, : obj.cfg["param"]]
        w = (
            obj.source[top]
            / np.maximum(1e-5, 1 - np.take_along_axis(s, top, axis=1))
            ** obj.cfg["distance"]
        )
        freq = np.bincount(obj.y, weights=obj.source)
        counts = np.stack(
            [(w * (obj.y[top] == i)).sum(1) for i in range(3)], 1
        ) * freq ** (-obj.cfg["power"])
        p = counts / counts.sum(1, keepdims=True)
    elif m == "svm":
        assert list(obj.classes_) == LABELS
        p = softmax(obj.decision_function(x), axis=1)
    else:
        assert list(obj.classes_) == (
            list(range(3)) if m == "decision_tree" else LABELS
        )
        p = obj.predict_proba(x)
    assert np.isfinite(p).all()
    return p


class Scale:
    """Three one-vs-rest sigmoids fitted to inner group OOF predictions. Prior correction only at decision time."""

    def fit(self, p, y):
        self.classes = []
        scores = self.logit(p)
        self.f = np.bincount(y, minlength=3) / len(y)
        for j in range(3):
            model = LogisticRegression(C=0.8, max_iter=400).fit(scores[:, [j]], y == j)
            self.classes.append(model)
        return self

    @staticmethod
    def logit(p):
        p = np.clip(p, 0.002, 0.998)
        return np.log(p / (1 - p))

    def predict(self, p):
        z = self.logit(p)
        q = np.stack(
            [m.predict_proba(z[:, [j]])[:, 1] for j, m in enumerate(self.classes)], 1
        )
        return q / q.sum(axis=1, keepdims=True)

    def decide(self, p, rule):
        if rule == "raw":
            return p, p.argmax(1)
        q = self.predict(p)
        return q, (q * self.f ** (-float(rule))).argmax(1)
