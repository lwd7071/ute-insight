"""Versioned, Validation-only registry bundles for the public V5 release."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
from uuid import uuid4

import joblib
import numpy as np
import scipy
import sklearn

from ml.preprocessing.data import ROOT, digest, read_csv, write_csv, write_json
from ml.preprocessing.public_v5_a import VERSION
from ml.preprocessing.text import independent_seed, load_dictionary
from ml.training.config import registries
from ml.training.data import require

RELEASE = Path("data/releases/v5-public-20261231")
BUNDLE = Path("artifacts/v5_registry")
PREPROCESS_VERSION = "public-v5-1.0.0"
FILES = {"posts.csv", "comments.csv", "synthetic_posts_train.csv",
         "synthetic_comments_train.csv", "split_manifest.csv", "cv_manifest.csv",
         "synthetic_fit_manifest.csv", "synthetic_dose_order.csv"}
def text_digest(path):
    # Canonicalize only line endings in textual config/source pins; CSV bytes stay exact.
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def provenance(root=ROOT):
    root = Path(root)
    release = root / RELEASE
    manifest = json.loads((release / "release.json").read_text(encoding="utf-8"))
    pins = manifest["csv_sha256"]
    require(manifest["dataset_version"] == VERSION and manifest["test_exported"] is False,
            "Only V5 public Train/Validation release allowed")
    require(set(pins) == FILES and all(digest(release / name) == value for name, value in pins.items()),
            "Public V5 release checksum mismatch")
    dictionary_path = root / "configs/teencode.json"
    dictionary = independent_seed(load_dictionary(dictionary_path))
    projection_files = ("ml/preprocessing/public_v3_a.py", "ml/preprocessing/public_v5_a.py",
                        "ml/preprocessing/text.py", "configs/preprocessing.yaml", "ml/training/public_v5.py")
    projection = {path: text_digest(root / path) for path in projection_files}
    # raw_sha256 here means the immutable public input tables, never private raw Facebook CSV.
    return {"dataset_version": VERSION, "dataset_release_sha256": text_digest(release / "release.json"),
            "split_version": pins["split_manifest.csv"], "cv_version": pins["cv_manifest.csv"],
            "dictionary_sha256": text_digest(dictionary_path), "dictionary_version": dictionary["dictionary_version"],
            "preprocess_version": PREPROCESS_VERSION,
            "raw_sha256": {name: pins[name] for name in ("posts.csv", "comments.csv")},
            "processed_sha256": pins, "feature_version": text_digest(root / "configs/features.yaml"),
            "preprocessing_config_sha256": hashlib.sha256(json.dumps(projection, sort_keys=True).encode()).hexdigest()}


# db57d41 exported B/C with the original V5 loader. ea17695 added a separate
# V6 branch while leaving V5 rows and fold semantics unchanged. Match these
# exact projection digests only. New exports always record their actual hash.
V5_ORIGINAL_PROJECTION = "197306e2f94f6089b651c823a6cea2039d6a8dc548a99ba14ebb96e25988d15f"
V5_SHARED_PROJECTION = "ce859cf09c188b58c53efe823bd0fcad8b8d1bf421456128538727d5710d86d2"


def matches_provenance(record, current):
    key = "preprocessing_config_sha256"
    if (current["dataset_version"] == VERSION
            and current[key] == V5_SHARED_PROJECTION
            and record.get("owner") in ("B", "C")
            and record.get(key) == V5_ORIGINAL_PROJECTION):
        current = {**current, key: V5_ORIGINAL_PROJECTION}
    return all(record.get(k) == value for k, value in current.items())


def json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid4().hex}.tmp")
    try:
        write_json(temp, data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_run(output, *, model_id, task_id, candidate, transformer, estimator, metrics,
              predictions, dictionary, pins, seed, cv, fallback=False):
    """Export one selected run, with no Test metric or text in the artifact metadata."""
    tasks, models, _ = registries()
    model, task = models[model_id], tasks[task_id]
    require(set(estimator.classes_) == set(task["labels"]), "Fitted model lacks a registered class")
    run_id = uuid4().hex
    path = Path(output) / "models" / model_id / task_id / run_id
    path.mkdir(parents=True, exist_ok=False)
    art = path / "pipeline.joblib"
    joblib.dump({"features": transformer, "estimator": estimator, "dictionary": dictionary,
                 "model_id": model_id, "task_id": task_id, "labels": task["labels"],
                 "score_type": model["score_type"], "dataset_version": VERSION}, art, compress=3)
    validation = {**metrics, "pipeline_size_bytes": art.stat().st_size}
    report = {"validation": validation, "cv": None, "test": None}
    meta = {**pins, "schema_version": 1, "run_id": run_id, "model_id": model_id,
            "task_id": task_id, "owner": model["owner"], "status": "completed",
            "mode": "validation", "model_version": "public-v5-1.0.0", "seed": seed,
            "feature_id": candidate["feature"], "teencode_enabled": candidate["variant"] == "teencode",
            "context_required": candidate["context"], "dictionary_policy": "independent_seed",
            "low_signal": "LS01", "imbalance_policy": candidate.get("imbalance", "none"), "labels": task["labels"],
            "hyperparameters": candidate["params"], "score_type": model["score_type"], "metrics": report,
            "artifact_path": "pipeline.joblib", "artifact_sha256": digest(art),
            "selection_cv": cv, "synthetic_percent": candidate["synthetic_percent"],
            "is_context_fallback": fallback, "created_at": datetime.now(timezone.utc).isoformat(),
            "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                            "numpy": np.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__}}
    # No raw text is exported in prediction rows (only public pseudonymous IDs and labels).
    write_csv(path / "predictions.csv", predictions)
    write_json(path / "metrics.json", report)
    write_json(path / "metadata.json", meta)
    selected = {"model_id": model_id, "task_id": task_id, "run_id": run_id,
                "artifact_sha256": meta["artifact_sha256"], "feature_id": meta["feature_id"],
                "variant": candidate["variant"], "context": candidate["context"], "params": candidate["params"],
                "imbalance": meta["imbalance_policy"], "validation_macro_f1": validation["macro_f1"],
                "fallback_validation_run_id": None, "test": None}
    return selected, meta


def write_selection(output, owner, pins, selections):
    require(owner in {"A", "B", "C"} and all(registries()[1][c["model_id"]]["owner"] == owner for c in selections),
            "Owner must register only their model families")
    keys = [(c["model_id"], c["task_id"]) for c in selections]
    require(len(keys) == len(set(keys)), "Duplicate model-task selection")
    doc = {**pins, "owner": owner, "status": "provisional_pending_team_freeze",
           "test_enabled": False, "configurations": sorted(selections, key=lambda c: (c["model_id"], c["task_id"]))}
    json_atomic(Path(output) / f"provisional_config_{owner.lower()}.json", doc)



def pack_selected(owner, manifest, output):
    """Bridge chosen A/B standard public_v5.py CV + Validation outputs into V5 bundles."""
    from ml.training.public_v5 import PublicV5
    from ml.registry.registry import finite_metric, report_digest_matches
    from ml.evaluation.metrics import classification_metrics
    from ml.training.features import SparseFeatures
    from ml.training.runner import evaluate_scores
    pins = provenance()
    tasks, models, protocol = registries()
    dictionary = independent_seed(load_dictionary(ROOT / "configs/teencode.json"))
    dataset = PublicV5()
    entries = json.loads(Path(manifest).read_text())
    require(owner in {"A", "B", "C"} and isinstance(entries, list) and entries,
            "Expected list of owner-reviewed CV/Validation directory pairs")
    output = Path(output)
    require(not (output / f"provisional_config_{owner.lower()}.json").exists(),
            "Output already has an owner selection; use a new directory")
    selections = []
    seen = set()
    for entry in entries:
        cv_path, val_path = Path(entry["cv_dir"]), Path(entry["validation_dir"])
        cv, val = [json.loads((p / "metrics.json").read_text()) for p in (cv_path, val_path)]
        keys = ("model_id", "task_id", "dataset_version", "dataset_release_sha256",
                "feature", "variant", "context", "params", "imbalance", "synthetic_percent")
        require(all(cv.get(k) == val.get(k) for k in keys) and cv.get("mode") == "cv"
                and val.get("mode") == "validation", "Selected CV and Validation configurations differ")
        require(all(r.get("dataset_version") == VERSION and report_digest_matches((ROOT / RELEASE / "release.json").read_bytes(), r.get("dataset_release_sha256"))
                    and r.get("test_evaluated") is False for r in (cv, val)), "Not an eligible V5 public run")
        model, task_id = val["model_id"], val["task_id"]
        require(models[model]["owner"] == owner and (model, task_id) not in seen, "Duplicate or wrong owner")
        seen.add((model, task_id))
        task = tasks[task_id]
        folds = cv["runs"]
        require(len(folds) == 3 and {r["fold"] for r in folds} == {0,1,2}
                and all(finite_metric(r["metrics"].get(k)) and r["synthetic_held"] == 0
                        for r in folds for k in ("macro_f1", "accuracy")), "Incomplete grouped CV evidence")
        require(len(val["runs"]) == 1 and val["runs"][0]["fold"] is None and val["runs"][0]["synthetic_held"] == 0,
                "Invalid Validation run")
        artifact = val_path / "pipeline.joblib"
        require(artifact.is_file() and digest(artifact) == val["artifact_sha256"], "Source pipeline hash mismatch")
        # Only accept a trusted artifact from your own/team training execution, never an unknown joblib.
        bundle = joblib.load(artifact)
        tr, estimator = bundle["features"], bundle["estimator"]
        require(isinstance(tr, SparseFeatures) and (tr.feature_id,tr.variant,tr.context) ==
                (val["feature"],val["variant"],val["context"]) and bundle["dictionary"] == dictionary,
                "Source preprocessing differs from public runner")
        require((bundle["model_id"],bundle["task_id"],bundle["labels"],bundle["score_type"]) ==
                (model,task_id,task["labels"],models[model]["score_type"]), "Bundle identity mismatch")
        _, held, counts = dataset.partitions(task_id, task, context=val["context"], dictionary=dictionary,
                                             fold=None, synthetic_percent=val["synthetic_percent"])
        require(counts == {k: val["runs"][0][k] for k in counts}, "Validation count differs from release")
        rows = read_csv(val_path / "predictions.csv")
        by_id = {r["entity_id"]:r for r in rows}
        require(len(rows) == len(held) == len(by_id) and set(by_id) == {r["entity_id"] for r in held}
                and all(by_id[r["entity_id"]]["true_label"] == r["label"] and
                        by_id[r["entity_id"]]["split"] == "validation" and
                        by_id[r["entity_id"]]["post_id"] == r["post_id"] for r in held), "Invalid heldout predictions")
        x = tr.transform(held)
        predicted = estimator.predict(x)
        require(all(str(y) == by_id[r["entity_id"]]["predicted_label"] for r,y in zip(held,predicted)),
                "Reloaded Validation predictions differ")
        _, spam = evaluate_scores(estimator,x,predicted,models[model]["score_type"])
        measured = classification_metrics([r["label"] for r in held],predicted,task["labels"],spam_scores=spam)
        metrics = val["runs"][0]["metrics"]
        require(all(np.isclose(measured[k],metrics[k]) for k in ("macro_f1","accuracy","weighted_f1")),
                "Stored Validation metrics differ from recomputation")
        chosen = {k: val[k] for k in ("feature","variant","context","params","imbalance","synthetic_percent")}
        selected, _ = write_run(output,model_id=model,task_id=task_id,candidate=chosen,transformer=tr,
                                estimator=estimator,metrics=metrics,predictions=rows,dictionary=dictionary,
                                pins=pins,seed=protocol["seed"],cv={
                                    "cv_macro_f1":float(np.mean([r["metrics"]["macro_f1"] for r in folds])),
                                    "cv_accuracy":float(np.mean([r["metrics"]["accuracy"] for r in folds])),
                                    "cv_std":float(np.std([r["metrics"]["macro_f1"] for r in folds]))})
        selections.append(selected)
    write_selection(output, owner, pins, selections)
    return len(selections)


def sync_bundle(source, *, destination=None, root=ROOT, replace_selection=False):
    """Import trusted owner output; validate exact hashes before publishing, selection last."""
    from .registry import ModelRegistry, safe_id
    root = Path(root).resolve()
    source = Path(source).resolve()
    destination = Path(destination or root / BUNDLE).resolve()
    require(destination.is_relative_to(root) and source != destination, "Use a separate trusted bundle directory")
    tasks, models, _ = registries(root)
    destination.mkdir(parents=True, exist_ok=True)
    docs = sorted(source.glob("provisional_config_*.json"))
    require(bool(docs), "No owner selection found")
    with tempfile.TemporaryDirectory(prefix="v5-import-", dir=destination.parent) as folder:
        stage = Path(folder)
        entries = []
        for docpath in docs:
            require(not docpath.is_symlink(), "Unsafe selection symlink")
            doc = json.loads(docpath.read_text(encoding="utf-8"))
            owner = doc.get("owner")
            require(owner in {"A", "B", "C"} and docpath.name == f"provisional_config_{owner.lower()}.json",
                    "Invalid selection owner")
            existing = destination / docpath.name
            if existing.exists() and json.loads(existing.read_text()) != doc:
                require(replace_selection, f"{owner} selection already exists; explicit replacement required")
            shutil.copy2(docpath, stage / docpath.name)
            for c in doc["configurations"]:
                model, task = c["model_id"], c["task_id"]
                require(model in models and task in tasks and models[model]["owner"] == owner,
                        "Selection contains another owner's model")
                for run in (c["run_id"], c.get("fallback_validation_run_id")):
                    if run is None:
                        continue
                    require(bool(safe_id(run)), "Invalid run ID")
                    rel = Path("models") / model / task / run
                    src, dst = source / rel, stage / rel
                    require(src.resolve() == src and src.is_dir(), "Missing or unsafe run directory")
                    if dst.exists():
                        continue
                    dst.mkdir(parents=True)
                    for filename in ("metadata.json", "metrics.json", "pipeline.joblib", "predictions.csv"):
                        file = src / filename
                        require(file.is_file() and file.resolve() == file, "Missing or unsafe run file")
                        shutil.copy2(file, dst / filename)
                    entries.append(rel)
        registry = ModelRegistry(root, dataset="public-v5", bundle_dir=stage)
        index = registry.index()
        expected = sum(len(json.loads(p.read_text())["configurations"]) for p in docs)
        require(index["selected_count"] == expected and not index["issues"],
                f"Bundle validation failed: {index['issues']}")
        # Reject any run collision before writing anything to the active inventory.
        for rel in entries:
            dst, src = destination / rel, stage / rel
            if dst.exists():
                require(dst.resolve() == dst and all((dst/f.name).is_file() and digest(dst/f.name) == digest(f)
                        for f in src.iterdir()), "Conflicting immutable run")
        for rel in entries:
            dst = destination / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(stage / rel), str(dst))
        for docpath in docs:
            json_atomic(destination / docpath.name, json.loads((stage / docpath.name).read_text()))
    return ModelRegistry(root, dataset="public-v5", bundle_dir=destination)


def main():
    from .registry import ModelRegistry
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / BUNDLE)
    parser.add_argument("--import-bundle", type=Path)
    parser.add_argument("--pack-owner", choices=("A", "B", "C"))
    parser.add_argument("--selected", type=Path, help="JSON list of chosen public_v5 CV/Validation directories for --pack-owner")
    parser.add_argument("--replace-owner-selection", action="store_true")
    parser.add_argument("--predict", help="Example post/comment text; never persisted")
    parser.add_argument("--entity", choices=("post", "comment"), default="post")
    parser.add_argument("--parent-text")
    args = parser.parse_args()
    if args.pack_owner:
        if not args.selected or args.import_bundle:
            parser.error("--pack-owner needs --selected, not --import-bundle")
        count = pack_selected(args.pack_owner, args.selected, args.bundle)
        print(f"Packed {count} chosen {args.pack_owner} pairs; Test locked")
        return
    reg = (sync_bundle(args.import_bundle, destination=args.bundle, replace_selection=args.replace_owner_selection)
           if args.import_bundle else ModelRegistry(dataset="public-v5", bundle_dir=args.bundle))
    ix = reg.index()
    print(f"V5 registry: {ix['selected_count']}/36 selected, {ix['run_count']} runs, Test locked")
    print(json.dumps({"coverage": ix["coverage"], "issues": ix["issues"]}, ensure_ascii=False, indent=2))
    if args.predict:
        from ml.inference.core import InferenceCore
        core = InferenceCore(reg)
        out = (core.predict_post(args.predict) if args.entity == "post"
               else core.predict_comment(args.predict, post_text=args.parent_text))
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
