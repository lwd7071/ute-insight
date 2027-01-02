"""Adapters for locally held classifiers, loaded only through the pinned roster."""

import os
from pathlib import Path

import joblib
import numpy as np

from ml.inference.core import predict_rows
from ml.preprocessing.data import digest
from ml.training.v6affect_core import design as affect
from ml.training.v6os36_roster import POST, SPECS, checked, read
from ml.training.v6os36_run import PIN
from ml.training.v6post5_cache import features
from ml.training.v6post5_route import Blocks, inputs, merge
from ml.training.v6post_core import outputs
from ml.training.v6post_projection import contrast
from ml.training.v6sem_core import design as sem
from ml.training.v6sem_evidence import make as evidence

SEALS = {
    "v6sem": "e7150dcf526a026068a540955b954af81f27dbadec51921b33ca11672ef5e00c",
    "v6affect": "237c90d1397a40943d39ac38fad0fe14f16df3cb03d6f0cc27120a34a9423df9",
    "v6post5": "63b2ad608e0e82563fc254989c2cc8cb57aff0a30af3402274a24197f5697aee",
    "v6post5/route": "92ec7ec92f97b7382ad7f901889ac4f4ee407433c9a9dd7e459c1bbfe87a393c",
}


def private_root():
    folder = os.environ.get("UTE_V6_SOURCE_ROOT")
    if not folder or not Path(folder).is_absolute():
        raise ValueError("Set UTE_V6_SOURCE_ROOT to an absolute, trusted archive root")
    return Path(folder).resolve()


def load_recipes():
    root = private_root()
    if (root / "runtime.json").exists():
        from ml.team_v6 import team_manifest

        cfg = team_manifest(root)
        if not __debug__ or cfg["roster"] != PIN:
            raise ValueError("Invalid V6 team runtime")
        return {k: Recipe(root, k, e) for k, e in cfg["pairs"].items()}
    path = root / "artifacts/v6os36/retained.json"
    if not __debug__ or digest(path) != PIN:
        raise ValueError("Require pinned roster and assertions")
    return {k: Recipe(root, k, e) for k, e in read(path)["pairs"].items()}


class Recipe:
    def __init__(self, root, key, entry):
        self.key = key
        self.task, self.model = key.split("/")
        self.source = entry["source"]
        self.objects = {}
        for k, v in entry["models"].items():
            path = root / k.replace(chr(92), "/")
            if (
                not path.resolve().is_relative_to((root / "artifacts").resolve())
                or path.suffix != ".joblib"
                or digest(path) != v
            ):
                raise ValueError("Invalid local pipeline")
            if self.source == "v6post5/route" and "params" not in entry:
                # Historical two-stage bundles were pickled by python -m.
                # Only during single-threaded startup, only after SHA verification.
                import __main__

                if hasattr(__main__, "Blocks") and __main__.Blocks is not Blocks:
                    raise ValueError("Unexpected class alias")
                alias = hasattr(__main__, "Blocks")
                __main__.Blocks = Blocks
                try:
                    self.objects[path.name] = joblib.load(path)
                finally:
                    if not alias:
                        del __main__.Blocks
            else:
                self.objects[path.name] = joblib.load(path)
        self.context = False
        name = self.source
        if "params" in entry:
            self.spec = entry["params"]
            if name == "v6sem":
                self.mode = self.spec["mode"]
        elif name in SEALS:
            cfg = read(
                checked(root / "artifacts" / name / "selection.json", SEALS[name])
            )
            if name == "v6sem":
                self.mode = cfg["pairs"][key]["fixed"]["cfg"]["mode"]
            if name == "v6affect":
                self.spec = cfg["choices"][key]["cfg"]
            if name == "v6post5/route":
                self.spec = cfg["winners"][self.model]["own"]
            if name == "v6post5":
                conf = cfg["selected"][self.model]["solo"]["cfg"]
                assert (
                    not conf["stack"]
                    and conf["polar"]
                    and self.model == "logistic_regression"
                )
        if name == "v6affect":
            self.context = (
                self.spec["mode"] == "context"
                or self.spec.get("local_tree", False)
                and self.objects["bundle.joblib"][1].repr == "context"
            )
        if "pipeline.joblib" in self.objects:
            pipe = self.objects["pipeline.joblib"]
            assert pipe["model_id"] == self.model and pipe["task_id"] == self.task
            self.context = pipe["features"].context
            if self.model == "random_forest":
                pipe["estimator"].n_jobs = 1

    def predict(self, rs, raw, parents):
        m, t = self.model, self.task
        z = self.objects
        name = self.source
        if self.context and (parents is None or any(not p for p in parents)):
            raise ValueError("context_required")
        if "pipeline.joblib" in z:
            return np.asarray(
                [r["label"] for r in predict_rows(z["pipeline.joblib"], raw, parents)]
            )
        if name == "v6sem":
            reader, clf = z["bundle.joblib"]
            fn = evidence if self.mode.startswith("class") else sem
            return clf.predict(fn(reader.transform(rs), m, self.mode))
        if name == "v6affect":
            reader, clf = z["bundle.joblib"]
            b = reader.transform(rs)
            if self.spec.get("local_tree"):
                return clf.predict_rows(b, rs)
            return clf.predict(affect(b, m, self.spec["mode"]))
        assert t == POST
        if name in ("v6tri", "v6regroup"):
            (obj,) = z.values()
            pred = obj.predict(rs)
        elif name == "v6post5/route":
            heads = []
            for j, k in enumerate(("first", "second")):
                block, models = z[f"head{j}.joblib"]
                mat = inputs(block.transform(rs), m, self.spec[k]["kind"])
                heads.append(models[m, "own"].predict(mat).astype(bool))
            pred = merge(*heads)
        elif name == "v6post5":
            reader, local, proj, _ = z["features.joblib"]
            base, heads = z[m + ".joblib"]
            scores = outputs(
                base, contrast(features(reader, local, rs), m, proj.project(rs)), m
            )
            pred = heads["solo"].predict({m: scores})
        elif name == "v6post":
            reader, proj = z["reader.joblib"]
            base, cal = z[m + ".joblib"]["contrast"]
            scores = outputs(
                base, contrast(reader.transform(rs), m, proj.project(rs)), m
            )
            pred = cal.decide(scores, "0.0")[1]
        else:
            raise ValueError(name)
        return np.array(SPECS[t]["labels"])[pred]
