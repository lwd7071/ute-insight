"""Owner C: resumable, grouped-CV DT/RF tuning on the public V5 release (CPU only)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from ml.preprocessing.data import ROOT, digest, write_csv
from ml.preprocessing.text import features, independent_seed, load_dictionary, normalize
from ml.registry.v5 import BUNDLE, json_atomic, provenance, write_run, write_selection
from ml.training.config import default_params, estimator_factory, registries
from ml.training.data import require
from ml.training.public_v5 import PublicV5, PUBLIC_V5
from ml.training.runner import evaluate_prepared, prepare_partitions

MODELS = ("decision_tree", "random_forest")
FEATURES = ("bow", "tfidf_word", "tfidf_char", "tfidf_hybrid", "tfidf_meta")

# Coarse-to-fine choices for sparse text; all real held-out rows stay unmodified.
TREE_SPACE = {
    "criterion": ("gini", "entropy", "log_loss"),
    "max_depth": (10, 20, 40, 60, None),
    "min_samples_split": (2, 5, 10),
    "min_samples_leaf": (1, 2, 3, 5),
    "class_weight": (None, "balanced"),
    "max_features": (None, None, "sqrt", 0.3, 0.6),
    "ccp_alpha": (0.0, 0.0001, 0.0005, 0.002),
}
FOREST_SPACE = {
    "n_estimators": (100, 200, 300, 500),
    "criterion": ("gini", "entropy", "log_loss"),
    "max_depth": (15, 25, 40, 60, None),
    "min_samples_split": (2, 5, 10),
    "min_samples_leaf": (1, 2, 3, 5),
    "max_features": ("sqrt", "log2", 0.05, 0.15),
    "class_weight": (None, "balanced"),
    "ccp_alpha": (0.0, 0.0001, 0.0005),
    "max_samples": (None, 0.65, 0.85),
}


def stable_id(candidate):
    return hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()[:16]


def candidates(model_id, task, trials, seed):
    """Fixed, reproducible prefix; explicit same-parameter ablations precede random search."""
    require(trials >= 2, "At least two CV candidates")
    base = default_params(ROOT, model_id).copy()
    if model_id == "random_forest":
        base["n_jobs"] = 1  # Parallelize independent CV fits, never nest CPU pools.
    values = []
    seen = set()

    def add(feature, variant, context, dose, params):
        c = {"feature": feature, "variant": variant, "context": context,
             "synthetic_percent": dose, "params": params.copy()}
        if stable_id(c) not in seen:
            seen.add(stable_id(c)); values.append(c)

    add("tfidf_word", "basic", False, 0, base)
    add("tfidf_word", "teencode", False, 0, base)
    if task["entity"] == "comment":
        add("tfidf_word", "basic", True, 0, base)
        add("tfidf_word", "teencode", True, 0, base)
    for f in FEATURES:
        for variant in ("basic", "teencode"):
            add(f, variant, False, 0, base)
    for dose in (25, 50, 100):
        add("tfidf_hybrid", "basic", False, dose, base)
    balanced = {**base, "class_weight": "balanced"}
    for f in ("tfidf_word", "tfidf_hybrid", "tfidf_meta"):
        add(f, "basic", False, 0, balanced)
    rng = random.Random(seed)
    space = TREE_SPACE if model_id == "decision_tree" else FOREST_SPACE
    while len(values) < trials:
        params = {key: rng.choice(opts) for key, opts in space.items()}
        if model_id == "random_forest":
            params["n_jobs"] = 1
        add(rng.choice(FEATURES), rng.choice(("basic", "teencode")),
            task["entity"] == "comment" and rng.choice((False, True)),
            rng.choice((0, 0, 25, 50, 100)), params)
    return values[:trials]


def recipe(c):
    return c["feature"], c["variant"], c["context"], c["synthetic_percent"]


def prepare(data, dictionary, task_id, task, c, fold):
    fit, held, counts = data.partitions(task_id, task, context=c["context"], dictionary=dictionary,
                                       fold=fold, synthetic_percent=c["synthetic_percent"])
    # The public release deliberately does not contain old/private row metadata.
    # Derive it only from each released row, with identical inference preprocessing.
    if c["feature"] == "tfidf_meta":
        for row in fit + held:
            _, rules = normalize(row["text_basic"], dictionary, enabled=c["variant"] == "teencode")
            row.update(features(row["text_basic"], row["text_clean"], rules))
    return prepare_partitions(fit, held, feature_id=c["feature"], variant=c["variant"],
                              context=c["context"]), counts


def score_candidate(factory, task, model, candidate, seed, prepared, counts):
    _, _, metrics, _ = evaluate_prepared(factory, candidate["params"], seed, task, prepared,
                                          score_type=model["score_type"])
    return {"macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
            "weighted_f1": metrics["weighted_f1"], **counts}


def rank(trial):
    return (-trial["cv_macro_f1"], -trial["cv_accuracy"], trial["cv_std"],
            trial["candidate"]["synthetic_percent"], trial["candidate_id"])


def summarize_trials(configs, saved):
    result = []
    for candidate in configs:
        cid = stable_id(candidate)
        folds = saved.get(cid, {})
        require(set(folds) == {"0", "1", "2"}, "Incomplete grouped CV")
        rows = [folds[str(i)] for i in range(3)]
        result.append({"candidate_id": cid, "candidate": candidate,
                       "cv_macro_f1": float(np.mean([m["macro_f1"] for m in rows])),
                       "cv_accuracy": float(np.mean([m["accuracy"] for m in rows])),
                       "cv_std": float(np.std([m["macro_f1"] for m in rows])), "folds": rows})
    return sorted(result, key=rank)


def run_pair(output, data, pins, dictionary, model_id, task_id, trials, jobs, seed, resume,
             *, tasks, models):
    task, model = tasks[task_id], models[model_id]
    factory = estimator_factory(model_id, models)
    path = output / "cv" / model_id / task_id
    path.mkdir(parents=True, exist_ok=True)
    configs = candidates(model_id, task, trials, seed)
    manifest = {"dataset_release_sha256": pins["dataset_release_sha256"], "pins": pins,
                "runner_sha256": digest(Path(__file__)), "adapter_sha256": digest(ROOT / f"ml/models/{model_id}.py"),
                "protocol": {"selection": "macro_f1_then_accuracy", "folds": 3, "seed": seed, "test": False},
                "environment": {name: version(name) for name in ("scikit-learn","numpy","scipy","joblib")},
                "candidates": configs}
    plan = path / "plan.json"
    checkpoint = path / "checkpoint.json"
    if plan.exists():
        require(resume and json.loads(plan.read_text()) == manifest, "Plan differs; choose new output or exact --resume")
    else:
        require(not checkpoint.exists(), "Checkpoint without plan")
        json_atomic(plan, manifest)
    saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    done = path / "completed.json"
    if done.exists():
        require(resume, "Existing completed run; add --resume")
        result = json.loads(done.read_text())
        for selected in result["runs"]:
            p = output / "models" / model_id / task_id / selected["run_id"] / "pipeline.joblib"
            require(p.is_file() and digest(p) == selected["artifact_sha256"], "Completed artifact checksum mismatch")
        return result

    groups = defaultdict(list)
    for c in configs:
        groups[recipe(c)].append(c)
    total = trials * 3
    completed = sum(len(saved.get(stable_id(c), {})) for c in configs)
    print(f"[CV] {model_id}/{task_id}: {completed}/{total} fold fits", flush=True)
    with threadpool_limits(limits=1):
        for group in groups.values():
            batches = [(c, fold) for fold in range(3) for c in group
                       if str(fold) not in saved.get(stable_id(c), {})]
            if not batches:
                continue
            matrices = {fold: prepare(data, dictionary, task_id, task, group[0], fold)
                        for fold in {fold for _, fold in batches}}
            # Parallelize folds and trials, with a bounded number of workers.
            # A lone RF task can use remaining CPU cores internally.
            for offset in range(0, len(batches), jobs):
                batch = batches[offset:offset + jobs]
                parallel = len(batch)
                def evaluate(c, fold):
                    effective = {**c, "params": {**c["params"]}}
                    if model_id == "random_forest":
                        effective["params"]["n_jobs"] = max(1, jobs // parallel)
                    prepared, counts = matrices[fold]
                    return score_candidate(factory, task, model, effective, seed, prepared, counts)
                results = joblib.Parallel(n_jobs=parallel, prefer="threads")(
                    joblib.delayed(evaluate)(c, fold) for c, fold in batch)
                for (c, fold), result in zip(batch, results):
                    saved.setdefault(stable_id(c), {})[str(fold)] = result
                completed += len(batch)
                json_atomic(checkpoint, saved)
                print(f"[CV] {model_id}/{task_id}: {completed}/{total}", flush=True)
            del matrices
    ranked = summarize_trials(configs, saved)
    picked = ranked[0]
    fallback = next((r for r in ranked if not r["candidate"]["context"]), None) if picked["candidate"]["context"] else None
    # Freeze CV choices before any outer Validation fit or score.
    selection = {"dataset_release_sha256": pins["dataset_release_sha256"], "test_evaluated": False,
                 "primary": picked, "fallback": fallback,
                 "best_accuracy_cv": max(ranked, key=lambda r: r["cv_accuracy"]),
                 "ranked_trials": ranked}
    freeze = path / "cv_selection.json"
    if freeze.exists():
        require(json.loads(freeze.read_text()) == selection, "CV selection changed after freeze")
    else:
        json_atomic(freeze, selection)

    def fit_selected(trial, is_fallback):
        candidate = {**trial["candidate"], "params": trial["candidate"]["params"].copy()}
        if model_id == "random_forest":
            candidate["params"]["n_jobs"] = jobs
        prepared, counts = prepare(data, dictionary, task_id, task, candidate, None)
        with threadpool_limits(limits=1):
            transformer, estimator, metrics, predictions = evaluate_prepared(
                factory, candidate["params"], seed, task, prepared, score_type=model["score_type"])
        metrics.update(counts)
        from ml.models.decision_tree import summarize_tree
        from ml.models.random_forest import summarize_forest
        metrics["model_structure"] = (summarize_tree(estimator) if model_id == "decision_tree"
                                      else summarize_forest(estimator))
        # Avoid serializing any raw vocabulary as report-side feature names.
        selected, meta = write_run(output, model_id=model_id, task_id=task_id, candidate=candidate,
                                   transformer=transformer, estimator=estimator, metrics=metrics,
                                   predictions=predictions, dictionary=dictionary, pins=pins, seed=seed,
                                   cv={k: trial[k] for k in ("candidate_id", "cv_macro_f1", "cv_accuracy", "cv_std")},
                                   fallback=is_fallback)
        # Reload exact bytes and compare all predictions over the same prepared Validation rows.
        artifact = output / "models" / model_id / task_id / selected["run_id"] / "pipeline.joblib"
        loaded = joblib.load(artifact)
        require(np.array_equal(loaded["estimator"].predict(loaded["features"].transform(prepared["held"])),
                               np.asarray([r["predicted_label"] for r in predictions])),
                "Reloaded predictions mismatch")
        return selected, meta

    selected, primary = fit_selected(picked, False)
    run_list = [selected.copy()]
    if fallback is not None:
        fb, _ = fit_selected(fallback, True)
        selected["fallback_validation_run_id"] = fb["run_id"]
        run_list.append(fb)
    result = {"selection": selected, "runs": run_list, "summary": {
        "model_id": model_id, "task_id": task_id, "dataset_version": pins["dataset_version"],
        "run_id": selected["run_id"], "cv_macro_f1": picked["cv_macro_f1"], "cv_accuracy": picked["cv_accuracy"],
        "validation_macro_f1": primary["metrics"]["validation"]["macro_f1"],
        "validation_accuracy": primary["metrics"]["validation"]["accuracy"],
        "synthetic_percent": primary["synthetic_percent"], "context": selected["context"],
        "feature": selected["feature_id"], "teencode": selected["variant"] == "teencode"}}
    json_atomic(done, result)
    print(f"[VAL] {model_id}/{task_id} macro_f1={result['summary']['validation_macro_f1']:.4f} "
          f"accuracy={result['summary']['validation_accuracy']:.4f}", flush=True)
    return result


def main():
    tasks, models, protocol = registries()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / BUNDLE)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--tasks", nargs="+", choices=tasks, default=list(tasks))
    parser.add_argument("--trials", type=int, default=protocol["cv"]["max_trials_per_model_task"])
    parser.add_argument("--jobs", type=int, default=0, help="0 uses all available CPU workers; GPU not used")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require(not protocol["test"]["enabled"] and args.trials >= 2 and args.jobs >= 0, "Invalid training options")
    jobs = min(args.jobs or joblib.cpu_count(), joblib.cpu_count())
    pins = provenance()
    dataset = PublicV5(PUBLIC_V5)
    dictionary = independent_seed(load_dictionary(ROOT / "configs/teencode.json"))
    output = args.output.resolve()
    pairs = [(model, task) for model in dict.fromkeys(args.models) for task in dict.fromkeys(args.tasks)]
    print(f"[START] {len(pairs)} pairs x {args.trials} candidates x 3 folds; CPU jobs={jobs}; Test locked", flush=True)
    # Each pair publishes its selection immediately; restarting the command preserves completed pairs.
    selection_file = output / "provisional_config_c.json"
    existing = json.loads(selection_file.read_text()) if selection_file.exists() else None
    if existing:
        require(args.resume and all(existing.get(k) == v for k, v in pins.items()),
                "Existing owner config uses a different release or requires --resume")
    selections = {(r["model_id"], r["task_id"]): r for r in (existing or {}).get("configurations", [])}
    summaries = {}
    summary_file = output / "summary.json"
    if summary_file.exists():
        require(args.resume, "Existing summary requires --resume")
        summaries = {(r["model_id"], r["task_id"]): r for r in json.loads(summary_file.read_text())}
    for model_id, task_id in pairs:
        result = run_pair(output, dataset, pins, dictionary, model_id, task_id, args.trials,
                          jobs, protocol["seed"], args.resume, tasks=tasks, models=models)
        key = model_id, task_id
        selections[key], summaries[key] = result["selection"], result["summary"]
        write_selection(output, "C", pins, list(selections.values()))
        ordered = [summaries[key] for key in sorted(summaries)]
        json_atomic(summary_file, ordered)
        write_csv(output / "summary.csv", ordered)
    print(f"[DONE] {len(selections)}/12 Owner C pairs, output={output}, Test never loaded", flush=True)


if __name__ == "__main__":
    main()
