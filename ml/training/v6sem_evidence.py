"""Group-excluded class evidence computed in each fit partition only."""

import numpy as np
from sklearn.preprocessing import normalize

from ml.training.v6sem_core import Blocks, cat, design, pair, sparse


class GroupEvidence:
    def __init__(self, tid):
        self.base = Blocks(tid)

    def fit(self, rows):
        self.base.fit(rows)
        _, e, _, _, _, _ = self.base.transform(rows)
        labels = np.array([r[self.base.target] for r in rows])
        self.groups = np.array([r["g"] for r in rows])
        self.bank = []
        for label in np.unique(labels):
            mask = labels == label
            self.bank.append((self.groups[mask], e[mask]))
        return self

    def evidence(self, rows, e):
        groups = np.array([r["g"] for r in rows])
        values = []
        for ref, matrix in self.bank:
            stats = []
            for i in range(0, len(rows), 384):
                index = groups[i : i + 384]
                mask = index[:, None] == ref[None, :]
                sim = e[i : i + 384] @ matrix.T
                sim[mask] = -np.inf
                top = np.partition(sim, -5, axis=1)[:, -5:]
                assert np.isfinite(top).all()
                centroid = np.repeat(matrix.sum(0, keepdims=True), len(index), axis=0)
                for j in np.where(mask.any(1))[0]:
                    centroid[j] -= matrix[mask[j]].sum(0)
                mean = (normalize(centroid) * e[i : i + 384]).sum(1)
                stats.append(np.stack([top.max(1), top.mean(1), mean], 1))
            values.append(np.vstack(stats))
        raw = np.stack(values, axis=1)
        diff = raw - raw.mean(axis=1, keepdims=True)
        return np.hstack([raw.reshape(len(e), -1), diff.reshape(len(e), -1)])

    def transform(self, rows):
        b = self.base.transform(rows)
        return b, self.evidence(rows, b[1])


def make(z, model, mode):
    (words, e, parent, sem, cues, small), scores = z
    if model in ("random_forest", "decision_tree"):
        return np.column_stack(
            [scores, cues] if mode == "class" else [scores, cues, sem, small]
        )
    pos = sparse(normalize(pair(scores) if model == "naive_bayes" else scores))
    return cat(design(z[0], model, "blend"), pos * (0.5 if mode == "class" else 1.25))
