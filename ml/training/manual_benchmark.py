"""Paired V6 manual/sklearn benchmark with identical Train/Validation features.

Run from repository root: python -m ml.training.manual_benchmark --source-root PATH
Only the four named, hash-verified V6 Train/Validation CSVs are opened.
Public reports are aggregate only. Fitted artifacts are optional and local.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn import __version__ as sklearn_version
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from ml.training.manual_classifiers import (
    ManualBernoulliNB, ManualKNN, ManualLogisticRegression, ManualLinearSVM,
    ManualDecisionTree, ManualRandomForest,
)

RUN = "1a2a9b056bd74156b28c102bb922f09b"
VERSION = "v6-bc07ac9143f6"
SEED = 42
ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "post_topic": ("posts", "topic", ["academic_affairs", "buying_selling", "daily_life", "events", "other", "study"]),
    "post_sentiment": ("posts", "sentiment", ["negative", "neutral", "positive"]),
    "post_spam": ("posts", "is_spam", ["0", "1"]),
    "comment_role": ("comments", "comment_role", ["answer", "follow_up_question", "other_opinion", "thank_you"]),
    "comment_sentiment": ("comments", "sentiment", ["negative", "neutral", "positive"]),
    "comment_spam": ("comments", "is_spam", ["0", "1"]),
}
EXPECTED_COUNTS = {"posts": (1241, 266), "comments": (5624, 1205)}
EXPECTED_ELIGIBLE = {"posts": 1021, "comments": 4316}
WORD_CONFIG = dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=2500, sublinear_tf=True)
CHAR_CONFIG = dict(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=2500, sublinear_tf=True)
PROTOCOL = {
    "summary": "V6 real-only: same frozen Train and Validation for both implementations. Fixed matched features and hyperparameters. No synthetic augmentation, no tuning on Validation, Test locked. This is a controlled teaching benchmark, not the retained optimized roster.",
    "feature": "text_clean; comment-only (no gold or predicted parent labels); Train-fitted word + char TF-IDF, equal block weights and final L2 normalization; DT/RF use shared train-only chi-square top 256 features.",
    "word_tfidf": WORD_CONFIG,
    "char_tfidf": CHAR_CONFIG,
    "tree_feature_limit": 256,
    "random_seed": SEED,
    "sentiment_fit_gate": "sentiment_eligible=1 only for fit; all original real Validation rows scored",
    "metrics": "Accuracy, macro Precision/Recall/F1 using all configured labels and zero_division=0; confusion rows=true, columns=predicted.",
    "timing": "Fit and predict wall seconds for classifier only (shared feature transformation excluded); single process, library KNN/RF single job.",
    "test_scored": False,
    "synthetic_count": 0,
    "sklearn_version": sklearn_version,
}


def read_inputs(root):
    path = root / "artifacts/raw_v6" / RUN
    verify_path = root / "reports/models_a/raw_v6" / RUN / "verification.json"
    expected_hashes = json.loads(verify_path.read_text(encoding="utf-8"))["artifacts"]
    data = {}
    for split in ("train", "validation"):
        data[split] = {}
        for entity in ("posts", "comments"):
            relative = f"{split}/{entity}.csv"
            p = path / relative
            if hashlib.sha256(p.read_bytes()).hexdigest() != expected_hashes[relative]:
                raise ValueError(f"Frozen V6 source differs: {relative}")
            with p.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != EXPECTED_COUNTS[entity][split == "validation"]:
                raise ValueError(f"Unexpected cohort size: {relative}")
            if any(r["split"] != split or r["is_synthetic"] != "0" or r["dataset_version"] != VERSION
                   for r in rows):
                raise ValueError(f"Not frozen real V6: {relative}")
            id_key = "post_id" if entity == "posts" else "comment_id"
            if len({r[id_key] for r in rows}) != len(rows):
                raise ValueError("ID duplication")
            data[split][entity] = rows
        parents = {r["post_id"]: r["split_group_id"] for r in data[split]["posts"]}
        if any(parents[r["post_id"]] != r["split_group_id"] for r in data[split]["comments"]):
            raise ValueError("Parent group mismatch")
    groups = [{r["split_group_id"] for r in data[s]["posts"]} for s in ("train", "validation")]
    if groups[0] & groups[1]:
        raise ValueError("Cross-partition group overlap")
    return data


def feature_matrices(train, val, y):
    word = TfidfVectorizer(**WORD_CONFIG)
    char = TfidfVectorizer(**CHAR_CONFIG)
    X = normalize(hstack((word.fit_transform(train), char.fit_transform(train)), format="csr"))
    V = normalize(hstack((word.transform(val), char.transform(val)), format="csr"))
    selector = SelectKBest(chi2, k=min(256, X.shape[1])).fit(X, y)
    return X, V, selector.transform(X).toarray().astype(np.float32), selector.transform(V).toarray().astype(np.float32), word, char, selector


def pairs():
    yield "naive_bayes", {
        "variant": "Bernoulli", "alpha": 1.0, "fit_prior": False, "binarize": 0.0,
    }, ManualBernoulliNB(alpha=1., fit_prior=False), BernoulliNB(alpha=1., fit_prior=False, binarize=0.)
    yield "knn", {
        "n_neighbors": 7, "metric": "cosine", "weights": "distance",
    }, ManualKNN(7, "distance"), KNeighborsClassifier(n_neighbors=7, metric="cosine", weights="distance", n_jobs=1)
    yield "logistic_regression", {
        "C": 4.0, "class_weight": "balanced", "max_iter": 300, "tol": 1e-7,
        "penalty": "l2", "solver": "lbfgs", "multiclass": "softmax",
    }, ManualLogisticRegression(C=4.), LogisticRegression(C=4., class_weight="balanced", max_iter=300,
                                                            tol=1e-7, solver="lbfgs", random_state=SEED)
    yield "svm", {
        "C": 1.0, "class_weight": "balanced", "max_iter": 300, "tol": 1e-7,
        "loss": "squared_hinge", "penalty": "l2", "kernel": "linear", "multiclass": "ovr",
        "solver_manual": "L-BFGS", "solver_library": "liblinear (primal)", "sample_weight": "same global balanced weights per instance for all OvR tasks",
    }, ManualLinearSVM(C=1.), LinearSVC(C=1., class_weight=None, loss="squared_hinge", dual=False,
                                       max_iter=300, tol=1e-7, random_state=SEED)
    tree = dict(criterion="gini", max_depth=12, min_samples_leaf=3, class_weight="balanced", random_state=SEED)
    yield "decision_tree", tree, ManualDecisionTree(random_state=SEED), DecisionTreeClassifier(**tree)
    forest = {**tree, "n_estimators": 20, "max_features": "sqrt", "bootstrap": True,
              "aggregation": "mean leaf class probabilities"}
    yield "random_forest", forest, ManualRandomForest(random_state=SEED), RandomForestClassifier(
        **tree, n_estimators=20, max_features="sqrt", bootstrap=True, n_jobs=1)


def aggregate(task, model_id, implementation, model, config, target, yhat, labels, fit_time, predict_time,
              train_count, feature_count, feature_time):
    p, r, f, support = precision_recall_fscore_support(target, yhat, labels=labels, zero_division=0)
    row = {
        "task": task, "model": model_id, "implementation": implementation,
        "macro_f1": float(f.mean()), "accuracy": float(accuracy_score(target, yhat)),
        "precision_macro": float(p.mean()), "recall_macro": float(r.mean()),
        "fit_seconds": fit_time, "predict_seconds": predict_time, "feature_seconds": feature_time,
        "train_count": train_count, "validation_count": len(target), "feature_count": feature_count,
        "labels": labels, "confusion_matrix": confusion_matrix(target, yhat, labels=labels).tolist(),
        "per_class": [{"label": label, "precision": float(a), "recall": float(b), "f1": float(c), "support": int(d)}
                      for label, a, b, c, d in zip(labels, p, r, f, support)],
        "config": config,
    }
    if hasattr(model, "converged_"):
        row["optimizer_converged"] = model.converged_
        row["optimizer_iterations"] = model.n_iter_
    elif hasattr(model, "n_iter_"):
        row["optimizer_iterations"] = np.atleast_1d(model.n_iter_).tolist()
    return row


def benchmark(source_root, report, model_dir=None):
    data = read_inputs(source_root)
    rows = []
    report.mkdir(parents=True, exist_ok=True)
    for task, (entity, target, labels) in TASKS.items():
        train = data["train"][entity]
        if target == "sentiment":
            train = [r for r in train if r["sentiment_eligible"] == "1"]
            if len(train) != EXPECTED_ELIGIBLE[entity]:
                raise ValueError(f"Sentiment gate changed: {task}")
        val = data["validation"][entity]
        y = np.array([r[target] for r in train])
        yv = np.array([r[target] for r in val])
        if set(y) != set(labels) or set(yv) - set(labels):
            raise ValueError(f"Unexpected class: {task}")
        yi = np.searchsorted(labels, y)
        sample_weight = len(yi) / (len(labels) * np.bincount(yi)[yi])
        start = perf_counter()
        X, V, XT, VT, word, char, selector = feature_matrices(
            [r["text_clean"] for r in train], [r["text_clean"] for r in val], y)
        feature_time = perf_counter() - start
        for name, config, manual, library in pairs():
            a, b = (XT, VT) if name in {"decision_tree", "random_forest"} else (X, V)
            predictions = []
            pair_rows = []
            for arm, model in (("manual", manual), ("library", library)):
                t = perf_counter()
                if name == "svm" and arm == "library":
                    model.fit(a, yi, sample_weight=sample_weight)
                else:
                    model.fit(a, yi)
                fit_time = perf_counter() - t
                t = perf_counter()
                yhat = np.asarray(labels)[model.predict(b)]
                predict_time = perf_counter() - t
                if len(yhat) != len(yv) or set(yhat) - set(labels):
                    raise ValueError(f"Invalid predictions: {task}/{name}/{arm}")
                pair_rows.append(aggregate(task, name, arm, model, config, yv, yhat, labels,
                                           fit_time, predict_time, len(y), a.shape[1], feature_time))
                predictions.append(yhat)
                print(f"{task:18s} {name:20s} {arm:7s} "
                      f"F1={pair_rows[-1]['macro_f1']:.4f} accuracy={pair_rows[-1]['accuracy']:.4f} "
                      f"fit={fit_time:.2f}s predict={predict_time:.2f}s", flush=True)
                if model_dir is not None:
                    destination = model_dir / task / name / arm / "pipeline.joblib"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump({"model": model, "word": word, "char": char,
                                 "selector": selector if a is XT else None, "labels": labels},
                                destination, compress=3)
            agreement = float(np.mean(predictions[0] == predictions[1]))
            for row in pair_rows:
                row["pair_label_agreement"] = agreement
            rows.extend(pair_rows)
    if len(rows) != 72:
        raise RuntimeError("Incomplete experiment")
    doc = {"version": VERSION, "protocol": PROTOCOL, "rows": rows}
    output = report / "results.json"
    temp = report / "results.json.tmp"
    temp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)
    keys = ["task", "model", "implementation", "macro_f1", "accuracy", "precision_macro", "recall_macro",
            "fit_seconds", "predict_seconds", "train_count", "validation_count", "feature_count", "pair_label_agreement"]
    with (report / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True, help="Private V6 source repository")
    p.add_argument("--report", type=Path, default=ROOT / "reports/team_v6_manual")
    p.add_argument("--model-dir", type=Path, help="Optional PRIVATE local artifact folder")
    args = p.parse_args()
    benchmark(args.source_root.resolve(), args.report.resolve(), args.model_dir)
