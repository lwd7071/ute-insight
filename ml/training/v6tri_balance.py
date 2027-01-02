"""Dependencies of the retained V6 classifiers and paired experiments."""

import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import normalize
from sklearn.svm import SVC

from ml.training.v6tri_core import Binary, combine, labels
from ml.training.v6tri_robust import robust

PAIRS = ("knn", "svm")


def representations(rs, bank):
    base = robust(rs, bank)
    c = np.stack([r["scope"] for r in rs])
    d = np.stack([r["pragmatics"] for r in rs])
    logits = np.stack([r["logit"] for r in rs])[:, [0, 2, 1]]
    probs = softmax(logits / 2, axis=1)
    out = {}
    for target in [0, 2]:
        i = int(target == 0)
        b = base[target]
        # Smooth discrepancies between a broad cue, a contextualized cue and a lexical category.
        broad = c[:, 24 + i]
        scoped = c[:, i] / 3
        context = d[:, i]
        support = (broad + scoped + context) / 3
        maxcue = np.maximum(scoped, np.maximum(context, broad))
        opposite = (c[:, 1 - i] / 3 + d[:, 1 - i]) * 0.5
        confidence = probs[:, target]
        local = b["local"][:, 6:9] / 0.34
        axes = b["hybrid"][:, -3:] / 0.44
        strong_language = c[
            :, [9, 10, 11, 12, 13, 14] if target == 2 else [15, 16, 17, 18]
        ]
        extent = np.minimum(1.0, strong_language.sum(1) * 0.5)
        sentiment = np.column_stack([maxcue, support, confidence, extent])
        style = np.column_stack([opposite, c[:, 3], c[:, 2] / 2, d[:, 2]])
        core = np.column_stack([sentiment, style])
        evidence = np.column_stack([local, axes])
        together = np.column_stack(
            [scoped, context, broad, confidence, style, extent, local]
        )
        # Centered against competing polarities; ad hints are inputs and never eligibility gates.
        joint = 0.5 * confidence + 0.25 * local.mean(1) + 0.25 * axes.mean(1)
        polarity = probs[:, target] - probs[:, 2 - target]
        relative = np.column_stack(
            [
                maxcue,
                support,
                opposite,
                context,
                joint,
                (polarity + 1) * 0.5,
                extent,
                d[:, 2],
                c[:, 3],
            ]
        )
        mapped = np.column_stack(
            [sentiment, context, scoped, broad, d[:, 2], opposite, axes, local, probs]
        )
        out[target] = dict(
            compact=core,
            evidence=np.column_stack([core, evidence]),
            together=together,
            mapped=mapped,
            relative=relative,
        )
    return out


def transform(x, c):
    assert x.min() >= -1e-5 and x.max() <= 1.0001 and np.isfinite(x).all()
    # A smooth component resolves ties between nearby values within the same bin.
    if c["mode"] == "cosine":
        return normalize(x)
    if c["mode"] == "steps":
        return np.column_stack(
            [
                x,
                (x[:, :, None] >= np.array([0.28, 0.60, 0.88])).reshape(len(x), -1)
                * 0.52,
            ]
        )
    idx = np.minimum(4, np.floor(x.clip(0, 1) * 5).astype(int))
    return np.column_stack([x * 0.52, np.eye(5)[idx].reshape(len(x), -1) * 0.55])


class Geometry:
    def fit(self, m, chosen, b, a, axes):
        assert m in PAIRS and all(r["eligible"] for r in a)
        self.m = m
        self.axes = axes
        self.heads = {}
        for j, t in ((2, "positive"), (0, "negative")):
            c = chosen[t]
            self.heads[j] = Binary(m, c).fit(
                transform(b[j][c["view"]], c), (labels(a) == j).astype(int)
            )
        return self

    def predict(self, x):
        b = representations(x, self.axes)
        p = {}
        assert self.m in PAIRS and set(self.heads) == {0, 2}
        for t, h in self.heads.items():
            assert type(h) is Binary and h.model == self.m
            if self.m == "svm":
                assert type(h.clf) is SVC
            else:
                assert not hasattr(h, "clf")
            p[t] = h.predict(transform(b[t][h.cfg["view"]], h.cfg))
        return combine(p[2], p[0])
