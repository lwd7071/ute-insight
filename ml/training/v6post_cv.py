"""Dependencies of the retained V6 classifiers and paired experiments."""

import numpy as np

from ml.training.v6post_core import LABELS


def labels(rs):
    return np.array([LABELS.index(r["sentiment"]) for r in rs])
