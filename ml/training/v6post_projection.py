"""Dependencies of the retained V6 classifiers and paired experiments."""

import hashlib

import numpy as np
from scipy import sparse as sp
from scipy.linalg import solve
from sklearn.preprocessing import normalize

from ml.training.v6post_core import matrix, pair
from ml.training.v6post_cv import labels


def bucket(g):
    return int(hashlib.sha256(g.encode()).hexdigest()[:8], 16) % 4


class Projection:
    """Whitened label contrasts. Remove query bucket before estimating the covariance and directions."""

    def fit(self, rs):
        assert all(r["eligible"] for r in rs)
        group = np.array([r["g"] for r in rs])
        idx = np.array([bucket(g) for g in group])
        x = np.stack([r["e"] for r in rs]).astype(float)
        y = labels(rs)
        self.bank = {}
        for f in range(4):
            keep = idx != f
            cnt = np.unique(group[keep], return_inverse=True, return_counts=True)
            w = 1 / np.sqrt(cnt[2][cnt[1]])
            h = y[keep]
            w /= np.sqrt(np.bincount(h, weights=w)[h])
            w /= w.sum()
            centre = w @ x[keep]
            z = normalize(x[keep] - centre)
            cov = (z.T * w) @ z
            cls = np.column_stack([w * (h == i) for i in range(3)])
            mu = z.T @ cls / cls.sum(0)
            delta = mu - mu.mean(1, keepdims=True)
            axes = solve(cov + 0.003 * np.eye(len(cov)), delta, assume_a="pos")
            self.bank[f] = (centre, normalize(axes, axis=0))
        return self

    def project(self, rs):
        ans = np.zeros((len(rs), 15))
        b = np.array([bucket(r["g"]) for r in rs])
        for f, (mu, axes) in self.bank.items():
            ids = np.flatnonzero(b == f)
            if not len(ids):
                continue
            segs = [np.vstack([rs[i]["e"], rs[i]["seg"]]) for i in ids]
            starts = np.r_[0, np.cumsum([len(a) for a in segs])]
            scores = normalize(np.vstack(segs) - mu) @ axes
            mx = np.maximum.reduceat(scores, starts[:-1], axis=0)
            avg = (
                np.add.reduceat(scores, starts[:-1], axis=0) / np.diff(starts)[:, None]
            )
            delta = scores - np.maximum(scores[:, [1, 2, 0]], scores[:, [2, 0, 1]])
            ans[ids] = np.hstack(
                [
                    scores[starts[:-1]],
                    mx,
                    avg,
                    scores[starts[1:] - 1],
                    np.maximum.reduceat(delta, starts[:-1], axis=0),
                ]
            )
        return ans.astype("f")


def contrast(b, m, score):
    x = matrix(b, m, False)
    if m in ("decision_tree", "random_forest"):
        return np.column_stack([x, score])
    # Absolute strength preserved rather than forcing weak projections to unit length.
    v = np.tanh(score * 6) * 0.34
    if m == "knn":
        return x[0], np.column_stack([x[1], v])
    return sp.hstack(
        [x, sp.csr_matrix(pair(v) if m == "naive_bayes" else v)], format="csr"
    )
