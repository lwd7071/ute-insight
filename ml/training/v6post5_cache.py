"""Dependencies of the retained V6 classifiers and paired experiments."""

from ml.training.v6post_core import POST as POST
from ml.training.v6post_cv import labels as labels

RF = "random_forest"


def features(reader, local, rs):
    b = reader.transform(rs)
    b["tree"] = local.matrix(b, local.neighborhood(b, rs))
    return b
