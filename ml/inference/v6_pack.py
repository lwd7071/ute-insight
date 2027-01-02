"""Export the minimized team archive from a trusted, pinned V6 workspace."""

import argparse
import hashlib
import json
import zipfile
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from ml.inference.v6_live_features import PINS
from ml.inference.v6_lookup import TermIndex
from ml.inference.v6_release_check import PIN, SEALS
from ml.training.raw_v3_neighbors_a import GroupDiverseKNN
from ml.training.v6affect_refine import LocalTree
from ml.training.v6post5_route import Blocks
from ml.training.v6post_core import CommentBank
from ml.training.v6sem_evidence import GroupEvidence


def checked(path, expected):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"Unexpected input digest for {path.name}")
    return blob


def parameters(source, name, task, configs):
    c = configs.get(source)
    if source == "v6sem":
        return {"mode": c["pairs"][task]["fixed"]["cfg"]["mode"]}
    if source == "v6affect":
        spec = c["choices"][task]["cfg"]
        return {"mode": spec["mode"], "local_tree": spec.get("local_tree", False)}
    if source == "v6post5/route":
        spec = c["winners"][name]["own"]
        return {k: {"kind": spec[k]["kind"]} for k in ("first", "second")}
    if source == "v6post5":
        spec = c["selected"][name]["solo"]["cfg"]
        if spec["stack"] or not spec["polar"] or name != "logistic_regression":
            raise ValueError("Unexpected LR post recipe")
    return {}


def project(obj):
    """Leave fitted weights intact. Local group codes only preserve equality."""
    codes = {}
    seen = set()

    def groups(raw):
        return np.asarray([codes.setdefault(g, f"local-{len(codes)}") for g in raw])

    def visit(x):
        if (
            isinstance(x, (str, bytes, type, int, float, np.ndarray, np.generic))
            or x is None
            or id(x) in seen
        ):
            return
        seen.add(id(x))
        if isinstance(x, CountVectorizer):
            if x.vocabulary is not None:
                raise ValueError("Unexpected fixed vocabulary")
            old = x.vocabulary_
            x.vocabulary_ = TermIndex(old)
            if any(x.vocabulary_[t] != i for t, i in old.items()):
                raise ValueError("Feature column changed")
            return
        if isinstance(x, GroupDiverseKNN):
            x.train_groups_ = groups(x.train_groups_)
        if isinstance(x, GroupEvidence):
            # Training-only copy, absent in some frozen recipes.
            vars(x).pop("groups", None)
            x.bank = [(groups(g), m) for g, m in x.bank]
        if isinstance(x, LocalTree):
            x.groups = groups(x.groups)
        if isinstance(x, CommentBank):
            x.refs = [(groups(g), idx, e, v) for g, idx, e, v in x.refs]
        if isinstance(x, dict):
            for v in x.values():
                visit(v)
        elif isinstance(x, (tuple, list, set, frozenset)):
            for v in x:
                visit(v)
        elif hasattr(x, "__dict__"):
            visit(vars(x))

    visit(obj)
    return obj


def convert(blob):
    # Old route pickles used __main__.Blocks. This CLI imports the canonical
    # class so the re-export is portable without a temporary startup alias.
    if __name__ != "__main__" or not Blocks:
        raise RuntimeError("Run via python -m ml.inference.v6_pack")
    obj = project(joblib.load(BytesIO(blob)))
    stream = BytesIO()
    joblib.dump(obj, stream, compress=3)
    return stream.getvalue()


def pack(root, dest):
    records = json.loads(checked(root / "artifacts/v6os36/retained.json", PIN))["pairs"]
    configs = {
        s: json.loads(checked(root / "artifacts" / s / "selection.json", h))
        for s, h in SEALS.items()
    }
    pairs = {}
    files = {}
    for key, r in sorted(records.items()):
        model = key.split("/")[1]
        source = r["source"]
        models = {}
        for path, h in sorted(r["models"].items()):
            f = root / path.replace(chr(92), "/")
            if f.suffix != ".joblib" or not f.resolve().is_relative_to(
                (root / "artifacts").resolve()
            ):
                raise ValueError("Invalid model path")
            name = f"artifacts/team/{len(files):02d}/{f.name}"
            files[name] = convert(checked(f, h))
            models[name] = hashlib.sha256(files[name]).hexdigest()
        pairs[key] = dict(
            source=source, models=models, params=parameters(source, model, key, configs)
        )
    if len(files) != 39 or len(pairs) != 36:
        raise ValueError("Incomplete roster")
    anchor = Path("artifacts/v6sem/anchors.npy")
    files[anchor.as_posix()] = checked(root / anchor, PINS[anchor])
    config = json.dumps(
        dict(roster=PIN, pairs=pairs), sort_keys=True, separators=(",", ":")
    ).encode()
    dest.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(dest, "x") as z:
        for name, data in files.items():
            z.writestr(zipfile.ZipInfo(name), data)
        z.writestr(zipfile.ZipInfo("runtime.json"), config)
    with dest.open("rb") as f:
        print(
            "archive", hashlib.file_digest(f, "sha256").hexdigest(), dest.stat().st_size
        )
    print("runtime", hashlib.sha256(config).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    pack(args.root.resolve(), Path("artifacts/ute-v6-94e63928-inference.zip"))
