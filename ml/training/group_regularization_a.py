"""Dependencies of the retained V6 classifiers and paired experiments."""

import numpy as np

from ml.training.data import require


def distinct_probs(est, X, groups, labels, k):
    require(
        len(groups) == est.n_samples_fit_ and len(set(groups)) >= k,
        "Insufficient distinct fit groups",
    )
    search = min(est.n_samples_fit_, max(64, 4 * k))
    out = []
    d, ix = est.kneighbors(X, n_neighbors=search)
    for i, (dist, idx) in enumerate(zip(d, ix)):

        def pick(dist, idx):
            seen = set()
            chosen = []
            for j, neighbor in enumerate(idx):
                g = groups[neighbor]
                if g not in seen:
                    seen.add(g)
                    chosen.append(j)
                if len(chosen) == k:
                    break
            return chosen

        chosen = pick(dist, idx)
        if len(chosen) < k:
            dd, ii = est.kneighbors(X[i], n_neighbors=est.n_samples_fit_)
            dist, idx = dd[0], ii[0]
            chosen = pick(dist, idx)
        require(len(chosen) == k, "Distinct-group neighbors unavailable")
        dist = dist[chosen]
        idx = idx[chosen]
        labs = est.classes_[est._y[idx]]
        if est.weights == "distance":
            w = (dist == 0).astype(float) if np.any(dist == 0) else 1 / dist
        else:
            w = np.ones(k)
        out.append([float(w[labs == l].sum() / w.sum()) for l in labels])
    return np.asarray(out)
