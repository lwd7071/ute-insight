"""Dependencies of the retained V6 classifiers and paired experiments."""

import numpy as np

from ml.training.v6affect_core import Features, design
from ml.training.v6post5_cache import POST
from ml.training.v6post_projection import Projection, contrast


def merge(pos, neg):
    assert len(pos) == len(neg)
    return np.where(pos, 2, np.where(neg, 0, 1))


class Blocks:
    def fit(self, rs, c):
        assert all(r["eligible"] for r in rs + c)
        self.feature = Features(POST).fit(rs)
        self.feature.ev.bank = [v for v in self.feature.ev.bank if len(v[0])]
        self.proj = Projection().fit(c)
        return self

    def transform(self, rs):
        b = self.feature.transform(rs)
        b["tree"] = design(b, "decision_tree", "matched")
        return b, self.proj.project(rs)


def inputs(pair, m, kind):
    b, z = pair
    if kind == "projection":
        return contrast(b, m, z)
    if kind == "signals":
        if m == "decision_tree":
            return np.column_stack([b["cue"], b["dom"], b["hints"], z])
        return design(b, m, "focus")
    if m == "decision_tree":
        return np.column_stack([b["cue"], b["dom"], b["small"], b["ev"]])
    return design(b, m, "matched")
