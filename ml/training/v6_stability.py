"""One-group deletion on retained Validation predictions. No model fitting or selection."""

from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from ml.preprocessing.data import digest, read_csv, write_csv, write_json
from ml.training.v6os36_roster import (
    RETAINED,
    SPECS,
    P,
    R,
    aligned,
    checked,
    original,
    read,
    verify,
)
from ml.training.v6os36_run import PIN

OUT = P.parent / "v6os36_stability"


def deletion(y, pred, labels, groups):
    n = len(labels)
    yidx = np.array([labels.index(x) for x in y])
    pidx = np.array([labels.index(x) for x in pred])
    total = np.bincount(n * yidx + pidx, minlength=n * n).reshape(n, n)
    unique, g = np.unique(groups, return_inverse=True)
    sub = np.bincount(
        n * n * g + n * yidx + pidx, minlength=len(unique) * n * n
    ).reshape(-1, n, n)
    assert np.array_equal(sub.sum(0), total)
    remain = total - sub
    assert remain.sum(2).min() > 0
    f = (
        2 * remain.diagonal(axis1=1, axis2=2) / (remain.sum(1) + remain.sum(2)).clip(1)
    ).mean(1)
    for i in {0, int(f.argmin()), int(f.argmax())}:
        idx = g != i
        assert (
            abs(
                f1_score(
                    y[idx], pred[idx], labels=labels, average="macro", zero_division=0
                )
                - f[i]
            )
            < 1e-12
        )
    return unique, f, sub.sum((1, 2))


def main():
    snapshot = read(checked(RETAINED, PIN))
    val, ids = original()
    retained = read_csv(R.parent / "team_v6_retained/retained.csv")
    assert len(retained) == len(snapshot["pairs"]) == 36
    result = []
    groups = {r["split_group_id"]: 0 for r in val["post"]}
    for r in retained:
        task, m = r["task"], r["model"]
        spec = SPECS[task]
        kind = spec["entity"]
        ls = spec["labels"]
        items = val[kind]
        y = np.array([q[spec["target"]] for q in items])
        source = snapshot["pairs"][task + "/" + m]
        rec = [
            s
            for s in read_csv(checked(Path(source["predictions"]), source["sha256"]))
            if all(s[k] == v for k, v in source["filters"].items())
        ]
        p = aligned(rec, ids[kind], y, ls, source["id_column"], source["pred_column"])
        verify(r, y, p, ls)
        keys, f, sizes = deletion(y, p, ls, [q["split_group_id"] for q in items])
        for g, v in zip(keys, f, strict=True):
            groups[g] += int(v <= 0.60)
        result.append(
            dict(
                task=task,
                model=m,
                macro_f1=float(r["macro_f1"]),
                groups=len(f),
                min_after_deletion=float(f.min()),
                max_after_deletion=float(f.max()),
                deletions_at_or_below_60=int(sum(f <= 0.60)),
                rows_deleted_at_min=int(sizes[f.argmin()]),
            )
        )
    info = dict(
        pairs=len(result),
        groups=len(groups),
        pairs_always_above_60=sum(r["min_after_deletion"] > 0.60 for r in result),
        groups_breaking_any_pair=sum(v > 0 for v in groups.values()),
        max_pairs_affected=max(groups.values()),
        nonempty_pair_group_checks=sum(r["groups"] for r in result),
        original_validation_only=True,
        refit=False,
        selection_changed=False,
    )
    print(info)
    for r in result:
        if r["deletions_at_or_below_60"] or r["task"] == "post_sentiment":
            print(r)
    dest = OUT / "leave_one_group_out.csv"
    if dest.exists():
        assert read_csv(dest) == [{k: str(v) for k, v in r.items()} for r in result]
    else:
        write_csv(dest, result)
    props = dict(
        **info,
        roster=PIN,
        report_sha256=digest(dest),
        script_sha256=digest(Path(__file__)),
    )
    summary = OUT / "summary.json"
    if summary.exists():
        assert read(summary) == props
    else:
        write_json(summary, props)


if __name__ == "__main__":
    main()
