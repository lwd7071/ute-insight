"""Build the web catalogue from immutable metrics and independently check confusion cells."""

from functools import lru_cache
from itertools import product

import numpy as np

from ml.preprocessing.data import ROOT, digest, read_csv
from ml.training.config import registries
from ml.training.v6os36_roster import MODELS, SPECS, TASKS
from ml.training.v6os36_run import PIN

P = ROOT / "reports/team_v6_retained"

DATASET = "v6-bc07ac9143f6"
META = dict(
    dataset_version=DATASET,
    registry_profile="v6_local",
    test_locked=True,
    release_sha256="bc07ac9143f69e1e38f939ec7a2b64a04d2d4c9ca7c0c39a809aefa63b905fe6",
    split_version="26a4298ff5d9dcaab306e4cf5b6b172fed1a1fcaf116b649415b82a85a553c7c",
    cv_version="ed52009b03dd4e6d4fac7fd11965424f105649281c20423fdaf6692d1f3268e0",
)
REPORTS = {
    "live": "4e3cbf7eec20e25269da9073f30a3b5136f9d66f45e4ee9e7d894bfd12097b1f",
    "retained": "e035aa7acf3e530afccde09558473ca19d8347678545aef13699f47b7e952705",
    "retained_classes": "520c042481e8211bf0688c10f0a4234d941d26b665e95aa603b6dc1c241c44b7",
    "retained_confusion": "7cf2ebf8cedab50ab5ff146806a684165bdad3f574c97e68e5d185d2e6b4eb8c",
}


@lru_cache(maxsize=1)
def catalog():
    data = {}
    for k, h in REPORTS.items():
        path = P / (k + ".csv")
        if not __debug__ or digest(path) != h:
            raise ValueError("Changed V6 aggregate or assertions disabled")
        data[k] = read_csv(path)
    fit = {r["pair"]: r for r in data["live"]}
    assert len(fit) == len(data["live"]) == len(data["retained"]) == 36

    def items(kind, t, m):
        return [r for r in data[kind] if r["task"] == t and r["model"] == m]

    owners = registries()[1]
    result = []
    for t, m in product(TASKS, MODELS):
        entry = fit[t + "/" + m]
        source = entry["source"]
        (r,) = items("retained", t, m)
        assert source == r["source"] and r["branch"] == entry["branch"]
        labels = SPECS[t]["labels"]
        cells = {
            (v["actual"], v["predicted"]): int(v["n"])
            for v in items("retained_confusion", t, m)
        }
        cm = np.asarray([[cells[a, b] for b in labels] for a in labels])
        n = int(cm.sum())
        assert n == int(r["n"]) == (266 if t.startswith("post_") else 1205)
        byclass = {
            v["label"]: dict(
                support=int(v["support"]),
                **{k: float(v[k]) for k in ("precision", "recall", "f1")},
            )
            for v in items("retained_classes", t, m)
        }
        tp = cm.diagonal()
        f1 = 2 * tp / (cm.sum(1) + cm.sum(0)).clip(1)
        assert all(
            byclass[k]["support"] == cm[i].sum()
            and abs(byclass[k]["f1"] - f1[i]) < 1e-10
            for i, k in enumerate(labels)
        )
        assert abs(f1.mean() - float(r["macro_f1"])) < 1e-10
        cv = float(entry["cv_macro_f1"])
        real, syn, repeat = (
            int(entry[k]) for k in ("real_fit", "synthetic_fit", "oversample_extra")
        )
        assert real + syn + repeat == int(entry["train_count"])
        assert all(
            r[k] == entry[k]
            for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")
        )
        assert entry["context_required"] in ("True", "False")
        run = "-".join(
            ["v6", PIN[:10], source.replace("/", "-"), t, m, r["branch"]]
        ).rstrip("-")
        perf = dict(
            run_id=run,
            model_version="private-" + DATASET + "-" + PIN[:10],
            dataset_version=DATASET,
            feature_id=source + ("-" + r["branch"] if r["branch"] else ""),
            context_required=entry["context_required"] == "True",
            labels=labels,
            per_class=byclass,
            confusion_matrix=cm.tolist(),
            weighted_f1=float(np.average(f1, weights=cm.sum(1))),
            cv_macro_f1=cv,
            evaluation_count=n,
            train_count=real + syn + repeat,
            real_fit=real,
            synthetic_fit=syn,
            oversample_extra=repeat,
            **{
                k: float(r[k])
                for k in ("macro_f1", "accuracy", "macro_precision", "macro_recall")
            },
        )
        assert (
            run == entry["run_id"] and perf["model_version"] == entry["model_version"]
        )
        result.append(
            dict(
                task_id=t,
                model_id=m,
                owner=owners[m]["owner"],
                status="provisional",
                selected=perf,
                fallback=None,
            )
        )
    assert len(result) == 36
    return dict(**META, items=result, roster_sha256=PIN)


def checked_catalog(recipes):
    data = catalog()
    if len(recipes) != 36:
        raise ValueError("Incomplete V6 roster")
    for item in data["items"]:
        key = item["task_id"] + "/" + item["model_id"]
        route = recipes[key]
        perf = item["selected"]
        if (
            route.model != item["model_id"]
            or route.task != item["task_id"]
            or bool(route.context) != perf["context_required"]
            or perf["feature_id"].split("-")[0] != route.source
        ):
            raise ValueError("Model and aggregate mismatch")
    return data


def expected_runs():
    return {(r["task_id"], r["model_id"]): r["selected"] for r in catalog()["items"]}


def verify_runs(result, request):
    expected = expected_runs()
    keys = {(t, m) for t in request.task_ids for m in request.model_ids}
    predictions = result["predictions"]
    if len(predictions) != len(keys):
        raise ValueError("Partial V6 prediction batch")
    for row in predictions:
        key = (row["task_id"], row["model_id"])
        keys.remove(key)
        run = expected[key]
        if (
            row["run_id"] != run["run_id"]
            or row["selected_run_id"] != run["run_id"]
            or row["model_version"] != run["model_version"]
            or row["validation"] != run
            or row["fallback_used"]
        ):
            raise ValueError("Stale V6 prediction")
        if row["status"] == "ok" and (
            row.get("label") not in run["labels"]
            or row["context_used"] != run["context_required"]
        ):
            raise ValueError("Unexpected V6 label or context")
