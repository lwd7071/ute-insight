"""Fresh, family-isolated estimators for the regrouped split; no saved models as input."""

from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import SVC

from ml.training.v6regroup_split import BASE, D, digest, freeze, read_csv
from ml.training.v6tri_balance import Geometry, representations
from ml.training.v6tri_core import (
    Binary,
    Directions,
    combine,
    labels,
    partition,
    read,
    source,
)
from ml.training.v6tri_cues import cues
from ml.training.v6tri_robust import enrich, robust

MODELS = ("knn", "svm")
ARMS = (
    "selected",
    "fixed",
    "plain",
    "unweighted",
    "weighted",
    "oversampled",
    "augmentation",
)
CONTROL = "0ca2f90190b6fb31d16f13239a904346c30520f2d09b9301ed194a8fce60ae03"


def control():
    path = Path("artifacts/v6tri/geometry/selection.json")
    assert digest(path) == CONTROL
    return {m: read(path)["winners"][m]["balanced"] for m in MODELS}


def dataset(validation=False):
    man = freeze()
    if validation:
        assert (
            digest(D / "selection.json") == (D / "selection.sha256").read_text().strip()
        )
    bank = source("train")
    if validation:
        bank["post"].extend(source("validation")["post"])
    ix = {r["post_id"]: r for r in man}
    clean = {r["post_id"]: r["text_clean"] for r in read_csv(BASE / "train/posts.csv")}
    keep = set()
    for i, r in enumerate(bank["post"]):
        item = ix[r["post"]]
        assert item == man[i] and item["original_group"] == r["g"]
        r["role"] = item["role"]
        # Preserve original group in manifest, exclude the entire near-duplicate component in projections.
        r["g"] = item["component"]
        if r["role"] == "development":
            keep.add(r["post"])
            r["clean"] = clean[r["post"]]
    bank["comment"] = [
        dict(r, g=ix[r["post"]]["component"])
        for r in bank["comment"]
        if r["post"] in keep
    ]
    enrich([r for r in bank["post"] if validation or r["role"] == "development"])
    return bank, man


def get_train(bank, idx, held):
    assert all(bank["post"][i]["role"] == "development" for i in idx)
    a, c = partition(bank, idx, held)
    assert all(r["eligible"] for r in a + c)
    assert not {r["post"] for r in held}.intersection(r["post"] for r in a + c)
    return a, c


def grid(m):
    assert m in MODELS
    for v in ("pragmatic", "scope", "texture", "local"):
        for treatment in ("unweighted", "weighted", "oversampled", "augmentation"):
            for size in [11, 31] if m == "knn" else [0.12, 0.7]:
                yield dict(model=m, view=v, treatment=treatment, size=size)
    for power in (0.0, 0.5, 0.8):
        for size in [11, 31] if m == "knn" else [0.12, 0.7]:
            yield dict(model=m, view="plain", treatment="plain", power=power, size=size)


def binary_config(m, c):
    return dict(
        view=c["view"],
        param=c["size"],
        power={
            "unweighted": 0.0,
            "weighted": 0.5,
            "oversampled": 0.25,
            "augmentation": 0.25,
        }.get(c["treatment"], c.get("power", 0.0)),
        **({"distance": 1} if m == "knn" else {"kernel": "linear"}),
    )


def cache(a):
    # Only eligible fit-side positives may contribute an additional view.
    assert all(r["eligible"] and r["role"] == "development" for r in a)
    positive = [r for r in a if r["sentiment"] == "positive"]
    aug = []
    for r in positive:
        if r["clean"].strip() and r["text"] != r["clean"]:
            s = dict(r, text=r["clean"], scope=cues(r["clean"]))
            enrich([s])
            if not np.array_equal(s["scope"], r["scope"]) or not np.array_equal(
                s["pragmatics"], r["pragmatics"]
            ):
                aug.append(s)
    # No newly encoded texts. Only lexical/context features vary, frozen full-text logits stay paired.
    aa = a + positive + aug
    b = robust(aa, None)
    y = labels(aa)
    ans = {}
    for k in ("unweighted", "weighted", "oversampled", "augmentation"):
        idx = np.arange(len(a))
        if k == "oversampled":
            idx = np.arange(len(a) + len(positive))
        if k == "augmentation":
            idx = np.r_[idx, np.arange(len(a) + len(positive), len(aa))]
        ans[k] = (idx, y[idx])
    return b, ans


class Plain:
    """No custom lexical indicators, group metadata, labels or comment signals in features."""

    def fit(self, a):
        assert all(r["eligible"] for r in a)
        self.vec = [
            TfidfVectorizer(
                analyzer=analyzer,
                ngram_range=ngrams,
                sublinear_tf=True,
                min_df=2,
                max_features=14000,
                dtype=np.float64,
            ).fit([r["text"] for r in a])
            for analyzer, ngrams in [("word", (1, 2)), ("char_wb", (3, 5))]
        ]
        self.mu = [v.mean(0) for v in self.frozen(a)]
        return self

    def frozen(self, a):
        return [np.stack([r["e"] for r in a]), np.stack([r["vi"][1536:] for r in a])]

    def transform(self, a):
        from scipy.sparse import csr_matrix, hstack

        sparse = [v.transform([r["text"] for r in a]) for v in self.vec]
        dense = [normalize(z - mu) for z, mu in zip(self.frozen(a), self.mu)]
        logits = softmax(np.stack([r["logit"] for r in a])[:, [0, 2, 1]] / 2, axis=1)
        return normalize(
            hstack(
                sparse + [csr_matrix(np.column_stack([*dense, logits * 0.75]))],
                format="csr",
            )
        )


class RawEstimator:
    def fit(self, m, c, x, y):
        assert m in MODELS
        self.m = m
        self.c = c
        w = np.bincount(y).astype(float) ** (-c["power"])
        if m == "svm":
            self.svc = SVC(C=c["size"], kernel="linear", random_state=20270107).fit(
                x, y, sample_weight=w[y] / w[y].mean()
            )
        else:
            self.ref = x, y, w
        return self

    def predict(self, x):
        if self.m == "svm":
            return self.svc.predict(x)
        q, y, w = self.ref
        d = (1 - (x @ q.T).toarray()).clip(0)
        k = self.c["size"] - 1
        r = np.partition(d, k, axis=1)[:, [k]]
        return (((d <= r + 1e-10) / (0.06 + d)) @ np.eye(3)[y] * w).argmax(1)


class New:
    def fit(self, m, c, a, cache_x=None, plain=None):
        assert m in MODELS and m == c["model"]
        self.m = m
        self.c = c
        if c["view"] == "plain":
            if plain is None:
                self.pre = Plain().fit(a)
                plain = self.pre.transform(a)
            self.est = RawEstimator().fit(m, c, plain, labels(a))
        else:
            z, choices = cache(a) if cache_x is None else cache_x
            idx, y = choices[c["treatment"]]
            self.heads = {
                t: Binary(m, binary_config(m, c)).fit(
                    z[t][c["view"]][idx], (y == t).astype(int)
                )
                for t in (2, 0)
            }
        return self

    def predict(self, b, pre=None, plain=None):
        if self.c["view"] == "plain":
            return self.est.predict(self.pre.transform(b) if plain is None else plain)
        z = robust(b, None) if pre is None else pre
        return combine(*(self.heads[t].predict(z[t][self.c["view"]]) for t in (2, 0)))


def fit_frozen(m, arm, c, a, comments):
    if arm == "fixed":
        axes = Directions().fit(comments)
        return Geometry().fit(m, c, representations(a, axes), a, axes)
    return New().fit(m, c, a)


def inference_rows(rs):
    return [
        {
            k: r[k]
            for k in ("g", "text", "e", "vi", "span", "logit", "scope", "pragmatics")
        }
        for r in rs
    ]


def predict_one(m, model, b):
    assert m in MODELS and model.m == m
    if hasattr(model, "heads"):
        assert all(h.model == m and type(h) is Binary for h in model.heads.values())
    else:
        assert type(model.est) is RawEstimator and model.est.m == m
    return model.predict(inference_rows(b))
