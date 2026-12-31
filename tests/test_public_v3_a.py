"""Check the public V3 data contract without accessing source text."""
from collections import Counter
from pathlib import Path
import json
import re

from ml.preprocessing.data import digest, read_csv
from ml.preprocessing.public_v3_a import RISK, SECRET, SOURCE_ID, WORDS, released_text

PACKAGE = Path(__file__).resolve().parents[1] / "data/releases/v3-public-20261231"


def test_redaction_preserves_only_approved_language():
    text, _ = released_text("bạn học môn này vui quá Nguyễn Văn Test contact@example.com 0912345678")
    assert "học" in text and "vui" in text
    assert "Nguyễn" not in text and "example" not in text
    assert released_text("số tài khoản của em là 123456789")[0] == "[redacted]"


def test_public_package_split_and_lineage():
    report = json.loads((PACKAGE / "release.json").read_text(encoding="utf-8"))
    assert report["test_exported"] is False
    assert all(digest(PACKAGE / name) == value for name, value in report["csv_sha256"].items())
    post, comment, synthetic = (read_csv(PACKAGE / name) for name in (
        "posts.csv", "comments.csv", "synthetic_comments_train.csv"))
    assert Counter(r["split"] for r in post) == {"train": 1464, "validation": 141}
    assert Counter(r["split"] for r in comment) == {"train": 7030, "validation": 475}
    assert Counter(r["split"] for r in synthetic) == {"train": 300}
    by_post = {row["entity_id"]: row for row in post}
    by_comment = {row["entity_id"]: row for row in comment}
    by_synth = {row["entity_id"]: row for row in synthetic}
    assert len({row["entity_id"] for row in post + comment + synthetic}) == len(post + comment + synthetic)
    for row in post + comment + synthetic:
        assert set(row).isdisjoint({"created_at", "text_display", "source_url", "source_id"})
        assert re.fullmatch(r"[pcs]_[0-9a-f]{24}", row["entity_id"])
        assert by_post[row["post_id"]]["split"] == row["split"]
        assert by_post[row["post_id"]]["split_group_id"] == row["split_group_id"]
        for col in ("text_basic", "text_clean"):
            assert set(row[col].split()) <= WORDS | {"[redacted]", "!", "?"}
            assert not any(p.search(row[col]) for p in (RISK, SECRET, SOURCE_ID))
    parents = {row["synthetic_id"]: row["source_entity_id"]
               for row in read_csv(PACKAGE / "synthetic_lineage.csv")}
    assert set(parents) == set(by_synth)
    for eid, src in parents.items():
        assert by_comment[src]["split_group_id"] == by_synth[eid]["split_group_id"]
        assert by_comment[src]["post_id"] == by_synth[eid]["post_id"]
        assert by_comment[src]["split"] == "train" and by_synth[eid]["is_synthetic"] == "1"
    manifest = read_csv(PACKAGE / "split_manifest.csv")
    assert {r["entity_id"] for r in manifest} == set(by_post) | set(by_comment)
    real = by_post | by_comment
    cv = read_csv(PACKAGE / "cv_manifest.csv")
    assert len(cv) == 3 * (1464 + 7030)
    cv_index = {(r["task_id"], r["entity_id"]): r["cv_validation_fold"] for r in cv}
    assert len(cv_index) == len(cv)
    group_folds = {}
    for entry in cv:
        row = real[entry["entity_id"]]
        assert row["split"] == "train" and row["split_group_id"] == entry["split_group_id"]
        assert group_folds.setdefault((entry["task_id"], row["split_group_id"]), entry["cv_validation_fold"]) == entry["cv_validation_fold"]
    scv = read_csv(PACKAGE / "synthetic_cv_manifest.csv")
    assert len(scv) == 300 and {x["synthetic_id"] for x in scv} == set(by_synth)
    for entry in scv:
        assert entry["task_id"] == "comment_sentiment" and entry["eligible_for_cv_evaluation"] == "0"
        assert parents[entry["synthetic_id"]] == entry["source_entity_id"]
        assert cv_index[entry["task_id"],entry["source_entity_id"]] == entry["source_holdout_fold"]
