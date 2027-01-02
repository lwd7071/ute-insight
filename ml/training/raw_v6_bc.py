"""Dependencies of the retained V6 classifiers and paired experiments."""

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from ml.models.random_forest import StringSafeRandomForestClassifier
from ml.preprocessing.data import ROOT

RUN = "v6bc-20270101-2218"

BASE = ROOT / "artifacts/raw_v6/1a2a9b056bd74156b28c102bb922f09b"

BASE_REPORT = ROOT / "reports/models_a/raw_v6/1a2a9b056bd74156b28c102bb922f09b"

EST = {
    "logistic_regression": LogisticRegression,
    "svm": LinearSVC,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": StringSafeRandomForestClassifier,
}


def factory(model):
    return lambda params, seed: EST[model](random_state=seed, **params)
