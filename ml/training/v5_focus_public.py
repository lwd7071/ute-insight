"""Run reusable NB/KNN refinements on the redacted PublicV5 Train/CV partitions."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from ml.evaluation.metrics import classification_metrics
from ml.preprocessing.data import ROOT, digest, write_json
from ml.preprocessing.text import independent_seed, load_dictionary
from ml.training.config import registries
from ml.training.data import require
from ml.training.public_v5 import PUBLIC_V5, PublicV5
from ml.training.v5_focus_models import FocusModel, TextFeatures
from ml.training.v5_overnight_models import OvernightModel
from ml.training.v5_positive_pool import ordered_positive_pool, positive_dose

RECIPES = ROOT / "configs/v5_focus_recipes.json"


def documents(rows):
    return [(r["text_basic"], r.get("post_text_basic", "")) for r in rows]


def fit_candidate(profile, algorithm, task, rows, dictionary):
    texts = [r["text_basic"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["split_group_id"] for r in rows])
    synthetic = np.array([r["is_synthetic"] == "1" for r in rows])
    if profile["method"] == "overnight":
        model = OvernightModel(profile["feature"], algorithm, profile["config"], task["target"],
                               dictionary, task["labels"])
        return model.fit(documents(rows), labels, groups, synthetic)
    features = TextFeatures(profile["feature"], task["target"], dictionary)
    X = features.fit_transform(texts, labels)
    model = FocusModel(features, algorithm, profile["config"], task["labels"])
    model.fit_matrix(X, labels, groups, synthetic)
    return model


def learn_offsets(profile, algorithm, task, rows, dictionary):
    """Fit small class biases on predictions from real Train groups held inside each fit."""
    require(all(r["is_synthetic"] == "0" and r["split"] == "train" for r in rows),
            "Public calibration requires real Train")
    labels = np.array(sorted(task["labels"]))
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["split_group_id"] for r in rows])
    expected = set(labels)
    for seed in range(2007, 2057):
        cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        inner = list(cv.split(y, y, groups))
        if all(set(y[a]) == set(y[b]) == expected for a, b in inner):
            break
    else:
        raise ValueError("Inner grouped folds did not cover all classes")
    score = np.empty((len(rows), len(labels)))
    for fit, held in inner:
        require(not (set(groups[fit]) & set(groups[held])), "Inner groups overlap")
        model = fit_candidate(profile, algorithm, task, [rows[i] for i in fit], dictionary)
        score[held] = model.scores(documents([rows[i] for i in held]))
    ordered = np.sort(score, axis=1)
    step = float(np.clip(np.median(ordered[:, -1] - ordered[:, -2]), .25, 2.))
    offset = np.zeros(len(labels))

    def objective(values):
        predicted = labels[(score + values).argmax(axis=1)]
        f1 = classification_metrics(y, predicted, labels)["macro_f1"]
        return f1 - .003 * np.sum((values / step) ** 2), -np.linalg.norm(values)

    for _ in range(2):
        for col in range(len(labels)):
            candidates = [offset]
            for value in (-1., -.5, -.25, 0., .25, .5, 1.):
                proposal = offset.copy()
                proposal[col] = value * step
                candidates.append(proposal)
            offset = max(candidates, key=objective)
    return offset, {"inner_seed": seed, "inner_real_held": len(rows), "offset": offset.tolist()}


def evaluate(task_id, task, algorithm, profile, mode, dose, calibrated, positive_percent=None):
    snapshot = PublicV5()
    dictionary = independent_seed(load_dictionary(ROOT / "configs/teencode.json"))
    context = profile["method"] == "overnight" and profile["feature"]["context"] != "none"
    results = []
    for fold in range(3) if mode == "cv" else (None,):
        fit, held, counts = snapshot.partitions(task_id, task, context=context, dictionary=dictionary,
                                                fold=fold, synthetic_percent=dose)
        positive_audit = None
        if positive_percent is not None:
            pool, positive_audit = ordered_positive_pool(
                list(snapshot.synthetic["post"].values()), fit, {r["split_group_id"] for r in held}
            )
            selected = positive_dose(pool, positive_audit["input_positive"], positive_percent)
            fit += [{**r, "label": "positive", "split": "train"} for r in selected]
            counts["synthetic_fit"] = len(selected)
            require(not ({r["post_id"] for r in selected} & {r["post_id"] for r in held}),
                    "Positive augmentation crosses held posts")
        model = fit_candidate(profile, algorithm, task, fit, dictionary)
        calibration = None
        if calibrated:
            model.offset, calibration = learn_offsets(profile, algorithm, task, fit, dictionary)
        texts, parents = zip(*documents(held), strict=True)
        y = [r["label"] for r in held]
        prediction = model.predict(texts, parents) if profile["method"] == "overnight" else model.predict(texts)
        results.append({"fold": fold, "metrics": classification_metrics(y, prediction, task["labels"]),
                        **counts, "held_count": len(held), "calibration": calibration,
                        "positive_pool_audit": positive_audit})
    values = [r["metrics"]["macro_f1"] for r in results]
    return {
        "dataset_version": snapshot.manifest["dataset_version"], "public_redacted": True,
        "test_evaluated": False, "model": algorithm, "task": task_id, "mode": mode, "runs": results,
        "profile": profile, "recipe_sha256": digest(RECIPES), "release_sha256": digest(PUBLIC_V5 / "release.json"),
        "synthetic_percent": dose, "positive_percent": positive_percent,
        "macro_f1": float(np.mean(values)), "macro_f1_sd": float(np.std(values)),
    }


def main():
    recipes = json.loads(RECIPES.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=recipes)
    parser.add_argument("--model", required=True, choices=("naive_bayes", "knn"))
    parser.add_argument("--mode", choices=("cv", "validation"), default="cv")
    parser.add_argument("--calibrate", action="store_true", help="Use inner group OOF offsets for Comment Role NB")
    parser.add_argument("--synthetic-percent", type=int, choices=(0, 25, 50, 100), default=0)
    parser.add_argument("--positive-percent", type=int, choices=(0, 25, 50, 75, 100),
                        help="Use a group-capped Positive-only pool for Post Sentiment")
    parser.add_argument("--positive-weight", type=float, help="Synthetic sample weight for Positive-only fits")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tasks, _, protocol = registries()
    profile = recipes[args.task][args.model]
    require(not protocol["test"]["enabled"], "Test is disabled for PublicV5 refinement")
    require(not args.calibrate or (profile.get("optional_oof_calibration") and args.synthetic_percent == 0),
            "Only the real-only Comment Role NB recipe supports calibration")
    require(args.positive_percent is None or (args.task == "post_sentiment" and not args.synthetic_percent),
            "Positive-only augmentation is for Post Sentiment and replaces the general synthetic dose")
    if args.positive_weight is not None:
        require(args.positive_percent is not None and 0. < args.positive_weight <= 1.,
                "Set a weight in (0, 1] alongside a Positive-only dose")
        profile = {**profile, "config": {**profile["config"], "synthetic_weight": args.positive_weight}}
    output = args.output or ROOT / "artifacts" / "public_v5" / f"refinement-{uuid4().hex}"
    output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        result = evaluate(args.task, tasks[args.task], args.model, profile, args.mode,
                          args.synthetic_percent, args.calibrate, args.positive_percent)
    write_json(output / "metrics.json", result)
    print(f"Public V5 {args.mode} Macro F1 {result['macro_f1']:.4f} | {output}", flush=True)


if __name__ == "__main__":
    main()
