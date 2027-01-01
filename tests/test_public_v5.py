"""Public V5 privacy projection and fold tests using only released records."""
import re

from ml.preprocessing.public_v3_a import RISK, SECRET, SOURCE_ID, WORDS
from ml.preprocessing.public_v5_a import PRIVATE, public_text
from ml.preprocessing.text import independent_seed, load_dictionary
from ml.training.config import registries
from ml.training.public_v5 import PublicV5, ROOT


def test_v5_public_text():
    assert public_text("hẹn ở phường 7 sau giờ học")[0] == "[redacted]"
    text, _ = public_text("bạn học vui nhé Nguyễn Văn An contact@example.com 0912345678")
    assert {"học","vui"} <= set(text.split())
    assert not {"Nguyễn","example"} & set(text.split())


def test_v5_visible_counts_privacy_and_dose():
    data=PublicV5()
    assert data.manifest["counts"]=={
        "post":{"train":1241,"validation":266,"synthetic_train_pool":273},
        "comment":{"train":5624,"validation":1205,"synthetic_train_pool":2650},
    }
    assert {kind:len(rows) for kind,rows in data.dose.items()}=={"post":272,"comment":1088}
    all_ids=set()
    for group in (data.real,data.synthetic):
        for rows in group.values():
            for row in rows.values():
                eid=row["entity_id"]
                assert eid not in all_ids and re.fullmatch(r"(?:p|c|sp|sc)_[0-9a-f]{24}",eid)
                all_ids.add(eid)
                assert set(row).isdisjoint({"created_at","text_display","source_entity_id","source_url"})
                for field in ("text_basic","text_clean"):
                    assert set(row[field].split()) <= WORDS|{"[redacted]","!","?"}
                    assert not any(pattern.search(row[field]) for pattern in (RISK,SECRET,SOURCE_ID,PRIVATE))


def test_v5_discards_synthetic_linked_to_held_cv_group():
    data=PublicV5()
    task=registries()[0]["post_sentiment"]
    dictionary=independent_seed(load_dictionary(ROOT/"configs/teencode.json"))
    fold_zero=next(r for r in data.cv["post_sentiment"].values() if r["cv_validation_fold"]=="0")
    original=data.dose["post"][0]
    data.dose["post"][0]={**original,"split_group_id":fold_zero["split_group_id"]}
    fit,held,counts=data.partitions("post_sentiment",task,context=False,dictionary=dictionary,fold=0,synthetic_percent=100)
    assert original["entity_id"] not in {r["entity_id"] for r in fit}
    assert counts["synthetic_fit"]==271 and counts["synthetic_held"]==0
    assert {r["split"] for r in held}=={"cv_validation"}


def test_v5_test_release_separate_from_training():
    from collections import Counter
    from pathlib import Path
    import json
    import pytest
    from ml.preprocessing.data import LABELS, digest, read_csv

    test_path=ROOT/"data/releases/v5-public-20261231-test"
    manifest=json.loads((test_path/"release.json").read_text(encoding="utf-8"))
    assert manifest["test_evaluated"] is False and manifest["counts"]=={"post":266,"comment":1206}
    assert all(digest(test_path/name)==sha for name,sha in manifest["csv_sha256"].items())
    with pytest.raises(ValueError,match="Wrong public dataset"):
        PublicV5(test_path)
    trainval=PublicV5()
    visible_groups={r["split_group_id"] for group in (trainval.real,trainval.synthetic) for rows in group.values() for r in rows.values()}
    visible_ids={r["entity_id"] for group in (trainval.real,trainval.synthetic) for rows in group.values() for r in rows.values()}
    gold={k:read_csv(test_path/f"test_{s}.csv") for k,s in (("post","posts"),("comment","comments"))}
    parents={r["entity_id"]:r for r in gold["post"]}
    assert Counter(r["prior_train_exposure"] for r in gold["post"])=={"0":145,"1":121}
    assert Counter(r["prior_train_exposure"] for r in gold["comment"])=={"0":459,"1":747}
    for kind,rows in gold.items():
        for row in rows:
            assert row["split"]=="test" and row["is_synthetic"]=="0"
            assert row["entity_id"] not in visible_ids and row["split_group_id"] not in visible_groups
            assert set(row).isdisjoint({"text_display","created_at","review_note","source_entity_id"})
            assert row["split_group_id"]==parents[row["post_id"]]["split_group_id"]
            assert all(row[label] in vals for label,vals in LABELS[kind].items())
            for field in ("text_basic","text_clean"):
                assert set(row[field].split())<=WORDS|{"[redacted]","!","?"}
                assert not any(p.search(row[field]) for p in (RISK,SECRET,SOURCE_ID,PRIVATE))
    test_manifest=read_csv(test_path/"test_manifest.csv")
    assert len(test_manifest)==1472 and {r["entity_id"] for r in test_manifest}=={r["entity_id"] for rows in gold.values() for r in rows}


def test_v6_public_overlay_preserves_split_text_and_fit_only_eligibility():
    from ml.training.public_v5 import PUBLIC_V6, VERSION_V6
    v5, v6=PublicV5(),PublicV5(PUBLIC_V6)
    assert v6.version == VERSION_V6
    for before, after in ((v5.real,v6.real),(v5.synthetic,v6.synthetic)):
        for kind in before:
            assert set(before[kind]) == set(after[kind])
            for eid, row in before[kind].items():
                new=after[kind][eid]
                assert all(new[field]==row[field] for field in ("post_id","split_group_id","split","text_basic","text_clean"))
    tasks=registries()[0]
    dictionary=independent_seed(load_dictionary(ROOT/"configs/teencode.json"))
    for tid,n in (("post_sentiment",266),("comment_sentiment",1205)):
        task=tasks[tid]; fit,held,counts=v6.partitions(tid,task,context=False,dictionary=dictionary,fold=None,synthetic_percent=0)
        assert len(held)==n and counts["synthetic_held"]==0
        assert all(v6.real[task["entity"]][x["entity_id"]]["sentiment_eligible"]=="1" for x in fit)
        assert len(fit)==sum(r["split"]=="train" and r["sentiment_eligible"]=="1" for r in v6.real[task["entity"]].values())
