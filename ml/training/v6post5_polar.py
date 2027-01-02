"""Dependencies of the retained V6 classifiers and paired experiments."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from ml.training.v6post5_cache import RF


class Polar:
    """Estimate separate log odds of negative vs neutral and positive vs neutral."""

    def __init__(self, m, c):
        self.m = m
        self.c = c

    def scores(self, p, j):
        cfg = self.c
        x = p[self.m]
        if cfg["stack"] and j == 2:
            a = cfg["mix"]
            x = (1 - a) * x + a * p[RF]
        if cfg["mode"] == "ratio":
            return np.log((x[:, j] + 0.01) / (x[:, 1] + 0.01))[:, None]
        if cfg["mode"] == "prob":
            return x[:, [j]]
        return np.log((x[:, j] + 0.002) / (1.002 - x[:, j]))[:, None]

    def fit(self, p, y):
        self.models = {}
        for j in [0, 2]:
            keep = (y == j) | (y == 1)
            z = self.scores(p, j)[keep]
            if self.c["mode"] == "prob":
                z = z * 8
            self.models[j] = LogisticRegression(C=1.0, max_iter=300).fit(
                z, y[keep] == j
            )
        return self

    def predict(self, p):
        result = np.zeros((len(p[self.m]), 3))
        for j in [0, 2]:
            z = self.scores(p, j)
            if self.c["mode"] == "prob":
                z = z * 8
            result[:, j] = self.models[j].decision_function(z) + np.log(
                self.c["cost"] if j == 2 else 1.0
            )
        return result.argmax(1)
