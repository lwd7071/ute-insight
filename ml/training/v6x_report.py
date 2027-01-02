"""Dependencies of the retained V6 classifiers and paired experiments."""

import numpy as np
from sklearn.metrics import classification_report

from ml.training.v6x_replay import read as read

METRICS = ["macro_f1", "accuracy", "macro_precision", "macro_recall"]


def group_ci(y, p, q, groups, labels):
    # Same group multiplicities for both models, fixed label list even if a rare class is absent.
    gs, g = np.unique(groups, return_inverse=True)
    w = np.random.default_rng(1701).multinomial(
        len(gs), np.ones(len(gs)) / len(gs), size=2000
    )

    def score(pred):
        values = []
        for l in labels:
            tp = np.bincount(g, weights=((pred == l) & (y == l)), minlength=len(gs))
            den = np.bincount(
                g, weights=(pred == l).astype(int) + (y == l), minlength=len(gs)
            )
            values.append(2 * (w @ tp) / np.maximum(1, w @ den))
        return np.mean(values, axis=0)

    a, b = score(p), score(q)
    return (
        np.percentile(a, [2.5, 97.5]).tolist()
        + np.percentile(a - b, [2.5, 97.5]).tolist()
    )


def verify(r, y, p, ls):
    rep = classification_report(y, p, labels=ls, output_dict=True, zero_division=0)
    vals = [
        rep["macro avg"]["f1-score"],
        rep["accuracy"],
        rep["macro avg"]["precision"],
        rep["macro avg"]["recall"],
    ]
    np.testing.assert_allclose([float(r[k]) for k in METRICS], vals, atol=1e-10, rtol=0)
