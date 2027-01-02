"""Dependencies of the retained V6 classifiers and paired experiments."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from ml.evaluation.metrics import classification_metrics
from ml.preprocessing.data import ROOT, digest, entity_id, read_csv
from ml.training.data import require
from ml.training.raw_v2_data_a import read_json
from ml.training.raw_v4_sentiment_features_a import SentimentFeatures
from ml.training.raw_v5_a import cap_pool
from ml.training.raw_v6_a import V5, V5_REPORT, fit_gate, prepared_items
from ml.training.raw_v6_bc import BASE, BASE_REPORT, RUN, factory
from ml.training.runner import evaluate_scores, prepare_partitions
from ml.training.v6x_b_features import LinearFeatures

PREVIOUS = ROOT / f"reports/models_bc/raw_v6/{RUN}/b"

STEMS = {"post": "posts", "comment": "comments"}

DEFAULT_FEATURES = {
    "lexical": "base",
    "select": 0,
    "concept": "",
    "cue_weight": 0.0,
    "parent_weight": 1.0,
}


def checked_csv(path, expected):
    require(
        all(
            part
            not in {
                "test",
                "test_locked",
                "sealed_manifests",
                "sealed_prior_train_test",
            }
            for part in path.parts
        ),
        "Test paths are unavailable to this entrypoint",
    )
    require(digest(path) == expected, f"Source changed: {path.name}")
    return read_csv(path)


def read_partition(split, verification):
    require(split in {"train", "validation"}, "Unauthorized split")
    partition = {
        kind: checked_csv(
            BASE / split / f"{stem}.csv", verification[f"{split}/{stem}.csv"]
        )
        for kind, stem in STEMS.items()
    }
    validate_groups(partition, split, "0")
    return partition


def validate_groups(partition, split, marker):
    parents = {r["post_id"]: r["split_group_id"] for r in partition["post"]}
    require(len(parents) == len(partition["post"]), "Duplicate post IDs")
    require(
        len({r["comment_id"] for r in partition["comment"]})
        == len(partition["comment"]),
        "Duplicate comment IDs",
    )
    for group in partition.values():
        require(
            all(
                r["split"] == split
                and r["is_synthetic"] == marker
                and parents[r["post_id"]] == r["split_group_id"]
                for r in group
            ),
            "Split or parent drift",
        )


def load_train():
    verification = read_json(BASE_REPORT / "verification.json")["artifacts"]
    v5_hash = read_json(V5_REPORT)["training_visible_artifact_sha256"]
    real = read_partition("train", verification)
    entries = defaultdict(dict)
    for row in checked_csv(V5 / "cv_manifest.csv", v5_hash["cv_manifest.csv"]):
        task_entries = entries[row["task_id"]]
        require(row["entity_id"] not in task_entries, "Duplicate CV ID")
        task_entries[row["entity_id"]] = row
    synthetic = {
        kind: checked_csv(
            V5 / f"synthetic_fit_pool/{stem}.csv",
            v5_hash[f"synthetic_fit_pool/{stem}.csv"],
        )
        for kind, stem in STEMS.items()
    }
    manifest = {
        (r["entity_type"], r["entity_id"]): r
        for r in checked_csv(
            V5 / "synthetic_fit_manifest.csv", v5_hash["synthetic_fit_manifest.csv"]
        )
    }
    for kind, rows in synthetic.items():
        require(
            {entity_id(kind, r) for r in rows}
            == {eid for key, eid in manifest if key == kind},
            "Synthetic manifest mismatch",
        )
        for row in rows:
            source = manifest[kind, entity_id(kind, row)]
            require(
                row["split_group_id"] == source["split_group_id"]
                and source["is_synthetic"] == "1"
                and source["real_group_link_v5"] == "0"
                and source["eligible_for_guarded_train_ablation"] == "1"
                and source["eligible_for_heldout_evaluation"] == "0",
                "Synthetic group cannot be used",
            )
    validate_groups(synthetic, "train_augmentation_only", "1")
    require(
        not (
            {r["split_group_id"] for r in synthetic["post"]}
            & {r["split_group_id"] for r in real["post"]}
        ),
        "Synthetic overlaps real Train",
    )
    return real, entries, synthetic, verification


def build_anchor(previous):
    return {
        **{
            name: previous[name]
            for name in ("params", "feature", "dose", "signal_weight")
        },
        "name": "incumbent",
        "transforms": DEFAULT_FEATURES.copy(),
        "synthetic_weight": 1.0,
        "balance": None,
    }


def as_matrix(conf, fit, held):
    if conf["transforms"] == DEFAULT_FEATURES:
        matrix = prepare_partitions(fit, held, **conf["feature"])
        if conf["signal_weight"]:
            transformer = SentimentFeatures(
                matrix["transformer"], False, 0, conf["signal_weight"]
            )
            matrix["X_train"] = transformer.fit_matrix(
                matrix["X_train"], fit, matrix["y_train"]
            )
            matrix["X_held"] = transformer.transform(held)
            matrix["transformer"] = transformer
        return matrix
    transformer = LinearFeatures(
        **conf["feature"],
        spec={**conf["transforms"], "signal_weight": conf["signal_weight"]},
    )
    transformer.fit(fit)
    return {
        "transformer": transformer,
        "X_train": transformer.transform(fit),
        "X_held": transformer.transform(held),
        "y_train": np.asarray([r["label"] for r in fit]),
        "held": held,
    }


def guard_fit(task, fit, extra, held):
    require(
        fit and held and all(r["split"] == "train" for r in fit + extra),
        "Invalid fit split",
    )
    require(
        all(r["split"] in {"cv_validation", "validation"} for r in held),
        "Invalid evaluation split",
    )
    require(
        not {r["split_group_id"] for r in fit + extra}
        & {r["split_group_id"] for r in held},
        "Group leakage",
    )
    require(
        not {r["post_id"] for r in fit + extra} & {r["post_id"] for r in held},
        "Parent leakage",
    )
    require(
        {r["label"] for r in fit} == set(task["labels"]),
        "Missing real class during fit",
    )
    if task["target"] == "sentiment":
        require(
            all(r["eligible"] for r in fit + extra), "Ineligible sentiment row in fit"
        )


def fit_and_predict(model, score_type, task, seed, conf, matrix, synthetic_fit):
    params = conf["params"].copy()
    labels = matrix["y_train"]
    weight = np.ones(len(labels), dtype=np.float64)
    real_count = len(labels) - synthetic_fit
    if synthetic_fit:
        weight[real_count:] = conf["synthetic_weight"]
    balance = conf["balance"]
    if params["class_weight"] == "sqrt_balance":
        balance = [0.5, 1.0, 1.0]
        params["class_weight"] = None
    if balance:
        power, pos, neg = balance
        counts = Counter(labels[:real_count])
        for label in task["labels"]:
            boost = {"positive": pos, "negative": neg}.get(label, 1.0)
            weight[labels == label] *= (
                real_count / (len(counts) * counts[label])
            ) ** power * boost
        weight /= np.mean(weight)
    estimator = factory(model)(params, seed)
    estimator.fit(
        matrix["X_train"],
        labels,
        sample_weight=None if np.all(weight == 1.0) else weight,
    )
    predicted = estimator.predict(matrix["X_held"])
    scores, _ = evaluate_scores(estimator, matrix["X_held"], predicted, score_type)
    held = matrix["held"]
    metrics = classification_metrics(
        [r["label"] for r in held], predicted, task["labels"]
    )
    predictions = [
        {
            "entity_id": row["entity_id"],
            "post_id": row["post_id"],
            "true_label": row["label"],
            "predicted_label": str(label),
            "score_type": score_type,
            "score_value": score,
            "split": row["split"],
        }
        for row, label, score in zip(held, predicted, scores)
    ]
    return matrix["transformer"], estimator, metrics, predictions


@dataclass
class Search:
    model: str
    task_id: str
    task: dict
    score_type: str
    seed: int
    train: dict
    synthetic: dict
    entries: dict
    dictionary: dict

    def parts(self, conf):
        kind = self.task["entity"]
        real = prepared_items(self.train, self.task, conf, self.dictionary)
        source = (
            r
            for r in self.synthetic[kind]
            if self.task["target"] != "sentiment" or r["sentiment_eligible"] == "1"
        )
        pool = cap_pool(source, 1 if kind == "post" else 4)
        subset = pool[: round(conf["dose"] * len(pool))]
        extra_part = {
            kind: subset,
            "post": self.synthetic["post"] if kind == "comment" else subset,
        }
        extra = prepared_items(extra_part, self.task, conf, self.dictionary)
        return real, [{**r, "split": "train"} for r in fit_gate(extra, self.task)]
