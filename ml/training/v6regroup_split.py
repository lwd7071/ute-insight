"""Dependencies of the retained V6 classifiers and paired experiments."""

import hashlib
import json
from pathlib import Path

from ml.preprocessing.data import read_csv
from ml.training.v6affect_encode import check
from ml.training.v6sem_encode import BASE as BASE
from ml.training.v6sem_encode import digest

D = Path("artifacts/v6regroup")

NB = Path("artifacts/v6tri/models/naive_bayes_primary.joblib")

NB_SHA = "858837b9b808398ee4bbffb374eb8a47f4ec1d86e0a130249c7f24cf8c7d1e6e"

LABELS = ["negative", "neutral", "positive"]

SEED = 20270107

POLICY = dict(
    seed=SEED,
    holdout="Fold 0 of four, fixed before predictions. Remaining three folds form development Train.",
    balance="16 deterministic SGKF seeds ranked only by fold size and class support incl eligibility. Tie lower seed.",
    near="cosine >= .85 on binary character 3-5 grams of either normalized basic or clean text; also exact nonempty alphanumeric skeleton >=12 chars",
    outer=4,
    inner=3,
    quarantine="Whole original Train components touching original Validation",
    original_validation="fixed, never a source for fitting",
    new_validation="historically exposed diagnostic only",
    test_access=False,
)


def sha_ids(s):
    return hashlib.sha256(json.dumps(sorted(s)).encode()).hexdigest()


def verify_inputs(files):
    # The archived manifest (pinned in the roster) also records source locations
    # from the original training machine. Only its data files belong to a replay.
    for name, expected in files.items():
        path = Path(name.replace(chr(92), "/"))
        if path.suffix == ".py":
            continue
        if (
            path.parts[0] not in ("artifacts", "reports")
            or {
                "..",
                "test",
                "test_locked",
                "sealed_prior_train_test",
                "sealed_manifests",
            }.intersection(p.casefold() for p in path.parts)
            or not path.resolve().is_relative_to(Path.cwd().resolve())
        ):
            raise ValueError("Invalid historical input path")
        if digest(path) != expected:
            raise ValueError("Changed historical input")


def freeze():
    check("train")
    meta = json.loads((D / "split.json").read_text(encoding="utf8"))
    assert digest(D / "split.json") == (D / "split.sha256").read_text().strip()
    assert meta["policy"] == POLICY and meta["nb_sha"] == digest(NB) == NB_SHA
    verify_inputs(meta["files"])
    return read_csv(D / "manifest.csv")
