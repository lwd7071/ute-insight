"""Dependencies of the retained V6 classifiers and paired experiments."""

from ml.preprocessing.data import ROOT, entity_id
from ml.training.raw_v2_features_a import items

V5_RUN = "be69d7d00a604229b0e507525578ee2e"

V5 = ROOT / "artifacts/raw_v5" / V5_RUN

V5_REPORT = ROOT / "reports/models_a/raw_v5" / V5_RUN / "experiment.json"


def prepared_items(data, task, recipe, dictionary):
    kind = task["entity"]
    eligibility = {
        entity_id(kind, row): row["sentiment_eligible"] == "1" for row in data[kind]
    }
    return [
        {**row, "eligible": eligibility[row["entity_id"]]}
        for row in items(data, task, recipe["feature"], dictionary)
    ]


def fit_gate(rows, task):
    return (
        [row for row in rows if row["eligible"]]
        if task["target"] == "sentiment"
        else rows
    )
