"""Dependencies of the retained V6 classifiers and paired experiments."""

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from ml.training.v6affect_core import COMMENT, LABELS, MixedKNN, design
from ml.training.v6sem_core import SEED


class LocalTree:
    """Use only other fit groups for class-conditional features, including when projecting fit rows."""

    def __init__(self, t, mode):
        self.mode = mode
        self.repr = "context" if t == COMMENT else "matched"

    def reference(self, b, rs):
        self.x = design(b, "knn", self.repr)
        self.groups = np.array([r["g"] for r in rs])
        self.class_id = np.array([LABELS.index(r["sentiment"]) for r in rs])
        return self

    def neighborhood(self, b, rs):
        z = design(b, "knn", self.repr)
        u, v = z
        a, w = self.x
        sim = v @ w.T + (u @ a.T).toarray()
        sim /= MixedKNN.norm(z)[:, None] * MixedKNN.norm(self.x)[None, :]
        g = np.array([r["g"] for r in rs])
        sim[g[:, None] == self.groups[None, :]] = -np.inf
        out = []
        for j in range(3):
            mat = sim[:, self.class_id == j]
            top = np.partition(mat, -5, axis=1)[:, -5:]
            assert np.isfinite(top).all()
            out.extend([top.mean(1), top.max(1)])
        peak = np.stack(out, axis=1)
        order = np.argsort(-sim, kind="stable")[:, :63]
        d = np.take_along_axis(sim, order, axis=1)
        assert np.isfinite(d).all()
        weights = 1 / np.maximum(0.02, 1 - d)
        hist = np.eye(3, dtype="f")[self.class_id[order]] * weights[:, :, None]
        parts = [peak, peak - peak.mean(1, keepdims=True)]
        for k in (11, 31, 63):
            counts = hist[:, :k].sum(1)
            parts.append(counts / counts.sum(1, keepdims=True))
        return np.column_stack(parts)

    def matrix(self, b, local):
        feat = dict(
            local=[],
            hybrid=["dom", "hints"],
            full=["dom", "hints", "cue", "ev"],
            lexical=["cue", "dom"],
        )[self.mode]
        return np.column_stack([local] + [b[k] for k in feat])

    def train(self, x, c):
        self.tree = DecisionTreeClassifier(
            random_state=SEED, min_samples_leaf=c["leaf"], max_depth=c["depth"]
        )
        w = np.bincount(self.class_id).astype(float) ** (-c["power"])
        self.tree.fit(x, self.class_id, sample_weight=w[self.class_id])
        return self

    def classify(self, x):
        return np.array(LABELS)[self.tree.predict(x)]

    def predict_rows(self, b, rs):
        return self.classify(self.matrix(b, self.neighborhood(b, rs)))
