"""Paired comparisons of fixed Comment Sentiment recipes, retaining all model choices."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from ml.training.v6_comment_repeat import (
    ARMS,
    LS,
    MS,
    OUT,
    PRIMARY,
    REP,
    SEEDS,
    T,
    save_once,
)
from ml.training.v6os36_roster import (
    RETAINED,
    D,
    aligned,
    checked,
    digest,
    group_ci,
    original,
    read,
    read_csv,
    sha_ids,
    stats,
    write_csv,
)
from ml.training.v6os36_run import PIN


def save_csv(name, data):
    dest = REP / (name + ".csv")
    if dest.exists():
        assert read_csv(dest) == [{k: str(v) for k, v in r.items()} for r in data]
    else:
        write_csv(dest, data)


def paired_ci(y, p, q, groups):
    # Sample whole components once for all repeats. Never treat 4 repeats as 4x the sample size.
    gs, ix = np.unique(groups, return_inverse=True)
    table = np.random.default_rng(20270128).multinomial(
        len(gs), np.ones(len(gs)) / len(gs), size=2000
    )

    def scores(pred):
        profiles = []
        for cls in range(3):
            tp = np.bincount(ix, weights=(pred == cls) & (y == cls), minlength=len(gs))
            den = np.bincount(
                ix, weights=(pred == cls).astype(int) + (y == cls), minlength=len(gs)
            )
            profiles.append(2 * (table @ tp) / (table @ den).clip(1))
        return np.mean(profiles, axis=0)

    return (
        np.percentile(
            np.mean([scores(a) - scores(b) for a, b in zip(p, q, strict=True)], axis=0),
            [2.5, 97.5],
        )
        * 100
    )


def report():
    plan = read(OUT / "plan.json")
    for path, h in plan["inputs"].items():
        checked(Path(path), h)
    manifest = read(checked(RETAINED, PIN))
    cm, cl, metrics, audits = [], [], [], []
    oof = defaultdict(list)
    truth = {}
    for s in ["reference"] + [str(seed) for seed in SEEDS]:
        ids = set()
        gr = set()
        tmp = defaultdict(dict)
        for f in range(3):
            r = read(OUT / (s + "_" + str(f) + ".json"))
            assert r["plan"] == digest(OUT / "plan.json")
            assert sha_ids(r["ids"]) == plan["plan"][s][f]
            assert not ids.intersection(r["ids"]) and not gr.intersection(r["groups"])
            gr.update(r["groups"])
            ids.update(r["ids"])
            assert len(r["ids"]) == len(set(r["ids"]))
            audits.append(dict(scheme=s, **r["audit"]))
            for i, g, v in zip(r["ids"], r["groups"], r["truth"], strict=True):
                assert truth.setdefault(i, (g, v)) == (g, v)
            for m in MS:
                for arm in ARMS:
                    pred = r["predictions"][m][arm]
                    tmp[m, arm].update(zip(r["ids"], pred, strict=True))
                    row = stats(
                        np.array(LS)[r["truth"]],
                        np.array(LS)[pred],
                        LS,
                        dict(scheme=s, fold=f, model=m, arm=arm),
                        cl,
                        cm,
                    )
                    assert abs(row["macro_f1"] - r["scores"][m][arm]) < 1e-12
                    metrics.append(row)
        assert len(truth) == len(ids) == 4259 and ids == set(truth)
        keys = sorted(truth)
        y = np.array([truth[i][1] for i in keys])
        groups = [truth[i][0] for i in keys]
        for (m, arm), v in tmp.items():
            p = np.array([v[i] for i in keys])
            if s != "reference":
                oof[m, arm].append(p)
            metrics.append(
                stats(
                    np.array(LS)[y],
                    np.array(LS)[p],
                    LS,
                    dict(scheme=s, fold=-1, model=m, arm=arm),
                    cl,
                    cm,
                )
            )
    save_csv("folds", audits)
    save_csv("scores", metrics)
    save_csv("per_class", cl)
    save_csv("confusion", cm)

    def vals(m, arm, pooled=False):
        return np.asarray(
            [
                r["macro_f1"]
                for r in metrics
                if r["scheme"] != "reference"
                and (r["fold"] == -1) == pooled
                and r["model"] == m
                and r["arm"] == arm
            ]
        )

    overview = []
    contrasts = []
    for m in MS:
        for a in ARMS:
            v = vals(m, a)
            pooled = vals(m, a, True)
            assert len(v) == 12 and len(pooled) == 4
            pred = np.stack(oof[m, a])
            for seq, score in zip(pred, pooled, strict=True):
                assert (
                    abs(f1_score(y, seq, labels=[0, 1, 2], average="macro") - score)
                    < 1e-12
                )
            overview.append(
                dict(
                    model=m,
                    arm=a,
                    primary=int(a == PRIMARY[m]),
                    mean=v.mean(),
                    sd=v.std(ddof=1),
                    lowest=v.min(),
                    highest=v.max(),
                    above60=int((v > 0.60).sum()),
                    pooled_mean=pooled.mean(),
                    pooled_sd=pooled.std(ddof=1),
                    fraction_disagree=np.mean(np.ptp(pred, axis=0) > 0),
                    **{
                        label: np.mean(
                            [
                                r["f1"]
                                for r in cl
                                if r["model"] == m
                                and r["arm"] == a
                                and r["scheme"] != "reference"
                                and r["fold"] == -1
                                and r["label"] == label
                            ]
                        )
                        for label in LS
                    },
                )
            )
        for a, b in [
            (PRIMARY[m], "prior"),
            (PRIMARY[m], "prior_real"),
            ("control", "prior"),
            ("oversampled", "control"),
            ("prior", "prior_real"),
        ]:
            if any(
                r["model"] == m and r["new"] == a and r["old"] == b for r in contrasts
            ):
                continue
            d = vals(m, a) - vals(m, b)
            dp = vals(m, a, True) - vals(m, b, True)
            low, high = paired_ci(y, oof[m, a], oof[m, b], groups)
            contrasts.append(
                dict(
                    model=m,
                    new=a,
                    old=b,
                    mean_delta_pp=100 * d.mean(),
                    folds_won=int((d > 0).sum()),
                    pooled_wins=int((dp > 0).sum()),
                    pooled_delta_pp=100 * dp.mean(),
                    lo95_pp=low,
                    hi95_pp=high,
                )
            )
    save_csv("summary", overview)
    save_csv("contrasts", contrasts)
    # Fixed historical Validation references, no choice based on results here.
    val, idx = original()
    comments = val["comment"]
    assert not ids.intersection(idx["comment"])
    labels = np.array([r["sentiment"] for r in comments])
    exp = read_csv(checked(D / "predictions.csv", read(D / "replayed.json")["sha"]))
    comp = []
    for m in MS:
        e = manifest["pairs"][T + "/" + m]
        q = aligned(
            read_csv(checked(Path(e["predictions"]), e["sha256"])),
            idx["comment"],
            labels,
            LS,
            e["id_column"],
            e["pred_column"],
        )
        for arm in ["control", "oversampled"]:
            p = aligned(
                [r for r in exp if (r["task"], r["model"], r["arm"]) == (T, m, arm)],
                idx["comment"],
                labels,
                LS,
                "id",
                "pred",
            )
            _, _, lo, hi = group_ci(
                labels, p, q, [r["split_group_id"] for r in comments], LS
            )
            v = f1_score(labels, p, average="macro", labels=LS)
            u = f1_score(labels, q, average="macro", labels=LS)
            comp.append(
                dict(
                    model=m,
                    arm=arm,
                    n=len(p),
                    retained=u,
                    candidate=v,
                    delta_pp=100 * (v - u),
                    lo_pp=100 * lo,
                    hi_pp=100 * hi,
                )
            )
    save_csv("validation", comp)
    for r in overview + contrasts + comp:
        print(
            {k: round(float(v), 5) if isinstance(v, float) else v for k, v in r.items()}
        )
    save_once(
        REP / "evidence.json",
        dict(
            n=len(truth),
            groups=len(set(groups)),
            plan=digest(OUT / "plan.json"),
            roster=PIN,
            n_fits=len(ARMS) * len(MS) * 15,
            selection_changed=False,
            test_opened=False,
            files={p.name: digest(p) for p in sorted(OUT.glob("*.json"))},
        ),
    )


if __name__ == "__main__":
    report()
