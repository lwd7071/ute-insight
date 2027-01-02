"""Post-only inference: independent NB, KNN and SVM, with optional cross-fit comment contrasts."""

import hashlib

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import normalize
from sklearn.svm import SVC

from ml.training.v6affect_core import LABELS, dataset, read
from ml.training.v6tri_cues import cues
from ml.training.v6tri_windows import (
    CACHE_WRITER_SHA,
    HASHES,
    D,
    digest,
    guard,
    input_text,
    text_hash,
)

FAMILIES = ("naive_bayes", "knn", "svm")
VIEWS = ("classic", "scope", "local", "transfer", "detail")


def labels(rs):
    return np.array([LABELS.index(r["sentiment"]) for r in rs], dtype=int)


def bucket(group):
    return int.from_bytes(hashlib.sha256(group.encode()).digest()[:4], "big") % 4


def source(part):
    guard(part)
    texts, flat, lens = input_text(part)
    p = D / (part + "_windows.npz")
    meta = read(p.with_suffix(".json"))
    assert meta["code"] == CACHE_WRITER_SHA
    assert digest(p) == meta["sha"] and meta["input"] == text_hash(texts)
    assert meta["segments"] == text_hash(flat) and meta["files"] == HASHES
    with np.load(p, allow_pickle=False) as z:
        v = z["values"]
    assert v.shape == (len(flat), 771) and np.isfinite(v).all()
    bank = dataset(part)
    posts = bank["post"]
    assert len(posts) == {"train": 1241, "validation": 266}[part]
    for r, t, w in zip(posts, texts, np.split(v, np.cumsum(lens)[:-1]), strict=True):
        assert r["text"] == t
        r["span"] = w
        r["scope"] = cues(t)
    return bank


def partition(bank, fit, held):
    rs = [bank["post"][i] for i in fit]
    gs = {r["g"] for r in rs}
    a = [r for r in rs if r["eligible"]]
    c = [r for r in bank["comment"] if r["g"] in gs and r["eligible"]]
    assert not gs.intersection(r["g"] for r in held)
    assert {r["post"] for r in c} <= {r["post"] for r in rs}
    assert not {r["post"] for r in rs + c}.intersection(r["post"] for r in held)
    assert len(set(r["id"] for r in a + c)) == len(a) + len(c)
    return a, c


class Directions:
    """Whitened ViSoBERT layer-8 class centroids on comments. Never uses the post's group."""

    def fit(self, c):
        assert all(r["eligible"] for r in c)
        self.bank = {}
        self.audit = []
        for f in range(4):
            refs = [r for r in c if bucket(r["g"]) != f]
            y = labels(refs)
            groups, idx, cnt = np.unique(
                [r["g"] for r in refs], return_counts=True, return_inverse=True
            )
            assert (
                all(bucket(g) != f for g in groups)
                and min(np.bincount(y, minlength=3)) > 0
            )
            self.audit.append((f, len(refs), len(groups), int(sum(y == 2))))
            w = 1 / np.sqrt(cnt[idx])
            w = w / np.sqrt(np.bincount(y, weights=w)[y])
            w = w / w.sum()
            v = np.array([r["vi"][1536:] for r in refs], float)
            mu = w @ v
            z = normalize(v - mu)
            cls = np.eye(3)[y] * w[:, None]
            cent = z.T @ (cls / cls.sum(0))
            directions = cent - cent.mean(1, keepdims=True)
            cov = (z.T * w) @ z
            axes = normalize(
                solve(cov + 0.003 * np.eye(len(cov)), directions, assume_a="pos"),
                axis=0,
            )
            self.bank[f] = mu, axes
        return self

    def transform(self, rs):
        out = np.zeros((len(rs), 3, 3))
        for f, (mu, axes) in self.bank.items():
            ids = [i for i, r in enumerate(rs) if bucket(r["g"]) == f]
            if not ids:
                continue
            pieces = [
                np.vstack([rs[i]["vi"][1536:], rs[i]["span"][:, :768]]) for i in ids
            ]
            ix = np.cumsum([0] + [len(x) for x in pieces])
            z = normalize(np.vstack(pieces) - mu) @ axes
            margins = z - np.maximum(z[:, [1, 2, 0]], z[:, [2, 0, 1]])
            out[ids] = np.stack(
                [
                    margins[ix[:-1]],
                    np.maximum.reduceat(margins, ix[:-1], axis=0),
                    margins[ix[1:] - 1],
                ],
                axis=1,
            )
        return np.clip((out + 0.23) / 0.46, 0, 1)


def features(rs, axes=None):
    # Frozen neural representations only. No eligibility, post ID, topic or gold labels in the view.
    z = np.stack([r["scope"] for r in rs]).astype(float)
    z[:, :3] /= np.array([3, 3, 2])
    raw = np.stack([r["logit"] for r in rs])[:, [0, 2, 1]]
    full = softmax(raw / 2, axis=1)
    seg = [softmax(r["span"][:, [0, 2, 1]] / 2, axis=1) for r in rs]
    peak = np.stack([q.max(0) for q in seg])
    mass = np.stack([q.mean(0) for q in seg])
    final = np.stack([q[-1] for q in seg])
    res = {}
    comments = axes.transform(rs) if axes is not None else None
    for target in (0, 2):
        pos = target == 2
        i, j = (0, 1) if pos else (1, 0)
        primary = z[:, i]
        other = z[:, j]
        cue = z[:, 24 + i]
        q = full[:, target]
        old = np.column_stack([cue, z[:, 25 - i], q, z[:, 3], z[:, 2], z[:, 26 + i]])
        # Separate intensity, context, and domain-specific counterevidence.
        a = np.column_stack(
            [
                primary,
                other * 0.50,
                q * 0.67,
                z[:, 3] * 0.40,
                z[:, 2] * 0.65,
                cue * 0.48,
            ]
        )
        local = (
            np.column_stack(
                [
                    peak[:, target],
                    mass[:, target],
                    final[:, target],
                    full[:, 2 - target],
                ]
            )
            * 0.34
        )
        info = z[
            :,
            [6, 7, 8, 9, 10, 11, 12, 13, 14, 28, 4]
            if pos
            else [5, 15, 16, 17, 18, 27, 4, 29],
        ]
        typed = np.column_stack([a, info * 0.32])
        res[target] = {
            "classic": old,
            "scope": a,
            "local": np.column_stack([a, local]),
            "detail": np.column_stack([typed, local]),
        }
        if comments is not None:
            res[target]["transfer"] = np.column_stack(
                [a, local, comments[:, :, target] * 0.44]
            )
    return res


class Binary:
    """Uncalibrated binary estimator. No scores from any other family."""

    def __init__(self, model, cfg):
        if model not in FAMILIES:
            raise ValueError(model)
        self.model = model
        self.cfg = cfg

    def codes(self, x):
        # Quantization range from eligible fold fit rows only.
        return np.floor(np.clip(x / self.range, 0, 1) * self.cfg["param"]).astype(int)

    def fit(self, x, y):
        assert np.isfinite(x).all() and x.min() >= 0 and set(y) == {0, 1}
        c = self.cfg
        freq = np.bincount(y) / len(y)
        weights = freq ** (-c["power"])
        if self.model == "naive_bayes":
            self.range = x.max(axis=0).clip(0.005)
            prior = freq * weights
            self.clf = CategoricalNB(
                alpha=c["alpha"],
                class_prior=prior / prior.sum(),
                min_categories=c["param"] + 1,
            ).fit(self.codes(x), y)
        elif self.model == "svm":
            sw = weights[y]
            self.clf = SVC(
                C=c["param"], kernel=c["kernel"], gamma="scale", random_state=20270102
            ).fit(x, y, sample_weight=sw / sw.mean())
        else:
            self.x = x.copy()
            self.y = y.copy()
            self.weights = weights
        return self

    def predict(self, x):
        assert np.isfinite(x).all() and x.min() >= 0
        if self.model == "naive_bayes":
            return self.clf.predict(self.codes(x))
        if self.model == "svm":
            return self.clf.predict(x)
        from scipy.spatial.distance import cdist

        d = cdist(x, self.x, "euclidean")
        k = self.cfg["param"]
        radius = np.partition(d, k - 1, axis=1)[:, k - 1, None]
        # Include all boundary ties with equal votes. Clip floor avoids one near-zero dominating.
        w = (d <= radius + 1e-10) / (0.06 + d) ** self.cfg["distance"]
        scores = w @ np.eye(2)[self.y] * self.weights
        return scores.argmax(1)


def configs(model):
    if model not in FAMILIES:
        raise ValueError(model)
    for view in VIEWS:
        for power in (0.0, 0.35, 0.65, 0.9):
            for param in (
                [(2, 1.0), (4, 0.5), (7, 1.0)]
                if model == "naive_bayes"
                else [(5, 1), (13, 2), (27, 1), (45, 2)]
                if model == "knn"
                else [(0.8, "linear"), (4.0, "linear"), (1.5, "rbf"), (8.0, "rbf")]
            ):
                yield dict(
                    view=view,
                    param=param[0],
                    power=power,
                    **{
                        dict(naive_bayes="alpha", knn="distance", svm="kernel")[
                            model
                        ]: param[1]
                    },
                )


def combine(positive, negative):
    return np.where(positive, 2, np.where(negative, 0, 1))


class Family:
    def fit(self, model, chosen, rs, axes):
        assert all(r["eligible"] for r in rs)
        self.model = model
        self.axes = (
            axes
            if "transfer" in (chosen["positive"]["view"], chosen["negative"]["view"])
            else None
        )
        b = features(rs, self.axes)
        self.heads = {}
        for target in [2, 0]:
            cfg = chosen[LABELS[target]]
            self.heads[target] = Binary(model, cfg).fit(
                b[target][cfg["view"]], (labels(rs) == target).astype(int)
            )
        return self

    def predict(self, rs):
        assert self.model in FAMILIES and all(
            h.model == self.model for h in self.heads.values()
        )
        b = features(rs, self.axes)
        pred = {t: h.predict(b[t][h.cfg["view"]]) for t, h in self.heads.items()}
        return combine(pred[2], pred[0])
