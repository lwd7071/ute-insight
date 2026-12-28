"""Versioned configuration and independent model adapter dispatch."""
from importlib import import_module
from pathlib import Path
import yaml
from ml.preprocessing.data import ROOT, LABELS


def read_yaml(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return yaml.safe_load(stream)


def registries(root=ROOT):
    tasks = read_yaml(root / "configs/tasks.yaml")["tasks"]
    models = read_yaml(root / "configs/models.yaml")["models"]
    experiments = read_yaml(root / "configs/experiments.yaml")
    expected = {(entity, target) for entity, targets in LABELS.items() for target in targets}
    if len(tasks) != 6 or {(t["entity"], t["target"]) for t in tasks.values()} != expected:
        raise ValueError("Task registry differs from dataset schema")
    for task in tasks.values():
        if set(task["labels"]) != LABELS[task["entity"]][task["target"]] or len(set(task["labels"])) != len(task["labels"]):
            raise ValueError("Invalid task label mapping")
    return tasks, models, experiments


def estimator_factory(model_id, models):
    spec = models[model_id]
    try:
        module = import_module(spec["module"])
    except ModuleNotFoundError as exc:
        if exc.name == spec["module"]:
            raise RuntimeError(f"Adapter {model_id} not implemented yet; owner {spec['owner']}") from exc
        raise
    if getattr(module, "MODEL_ID", None) != model_id or not callable(getattr(module, "build_estimator", None)):
        raise ValueError(f"Invalid adapter contract: {model_id}")
    return module.build_estimator


def default_params(root, model_id):
    config = read_yaml(root / "configs/models" / f"{model_id}.yaml")
    if config["model_id"] != model_id or not isinstance(config["baseline_params"], dict):
        raise ValueError("Invalid owner model config")
    return config["baseline_params"]
