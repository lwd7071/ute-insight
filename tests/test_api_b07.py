"""B07 contract checks; never load held-out content or labels for assertions."""
import csv
import json

import pytest
from fastapi.testclient import TestClient

from backend.app.corpus import safe_text
from backend.app.main import app, ROOT

BASE = "/api/v1"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def locked_post_id():
    # The split manifest contains IDs/splits only, not text or labels.
    with (ROOT / "data/splits/split_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        return next(r["post_id"] for r in csv.DictReader(f)
                    if r["split"] == "test" and r["entity_type"] == "post")


def test_manifest_and_stats(client):
    version = client.get(BASE + "/health").json()["dataset_version"]
    manifest = client.get(BASE + "/datasets").json()
    stats = client.get(BASE + f"/datasets/{version}/stats").json()
    assert manifest["items"] == [stats["dataset"]]
    assert stats["dataset"]["test_locked"] is True
    assert stats["dataset"]["label_source"] == "gold"
    assert stats["dataset"]["visible_counts"] == {"post": 808, "comment": 2775}
    assert stats["dataset"]["visible_splits"] == {
        "train": {"post": 667, "comment": 2300},
        "validation": {"post": 141, "comment": 475},
    }
    assert set(stats["splits"]) == {"train", "validation"}
    assert stats["split_integrity"] == {"visible_post_overlap": 0, "visible_group_overlap": 0}
    assert stats["issues"] == []
    audit = stats["saved_snapshot_audit"]
    assert audit["source"] == "saved_snapshot_audit"
    assert audit["locked_test_counts"] == {"post": 145, "comment": 459}
    assert audit["post_group_overlap"] == audit["split_group_overlap"] == audit["accepted_duplicate_edge_cross_split"] == 0
    assert set(audit) == {"source", "locked_test_counts", "post_group_overlap", "split_group_overlap",
                          "accepted_duplicate_edge_cross_split", "accepted_duplicate_edges",
                          "rejected_duplicate_links", "normalized_cross_split_exception_count"}
    for split, values in stats["splits"].items():
        for task, dist in values["labels"].items():
            kind = task.split("_")[0]
            assert sum(dist.values()) == values["records"][kind]
        assert values["unique_posts"] == values["records"]["post"]
        assert values["split_groups"] <= values["unique_posts"]
    assert client.get(BASE + "/datasets/unknown/stats").status_code == 404


def test_thread_detail_linkage_and_pagination(client):
    corpus = client.app.state.corpus
    post_id = next(k for k, v in corpus.comments_by_post.items() if len(v) >= 3)
    detail = client.get(BASE + f"/posts/{post_id}").json()
    assert detail["post"]["entity"] == "post"
    assert detail["post"]["post_id"] == post_id
    assert detail["comment_count"] >= 3
    p1 = client.get(BASE + f"/posts/{post_id}/comments", params={"limit": 1}).json()
    p2 = client.get(BASE + f"/posts/{post_id}/comments", params={"limit": 1, "offset": 1}).json()
    assert p1["total"] == p2["total"] == detail["comment_count"]
    assert p1["items"][0]["id"] != p2["items"][0]["id"]
    for comment in p1["items"] + p2["items"]:
        assert comment["post_id"] == post_id
        assert comment["split"] == detail["post"]["split"]
        assert comment["split_group_id"] == detail["post"]["split_group_id"]
        assert client.get(BASE + f"/comments/{comment['id']}").json() == comment
    assert client.get(BASE + f"/posts/{post_id}/comments", params={"offset": 99999}).json()["items"] == []


def test_filters(client):
    res = client.get(BASE + "/posts", params={"entity": "post", "topic": "study",
                                              "sentiment": "neutral", "is_spam": "0", "split": "train"})
    assert res.status_code == 200
    rows = res.json()["items"]
    assert rows
    assert all(r["topic"] == "study" and r["sentiment"] == "neutral" and
               r["is_spam"] == "0" and r["split"] == "train" for r in rows)
    candidate = client.get(BASE + "/posts", params={"entity": "comment", "comment_role": "answer",
                                                    "limit": 1}).json()["items"][0]
    post_id = candidate["post_id"]
    r = client.get(BASE + f"/posts/{post_id}/comments", params={
        "comment_role": "answer", "sentiment": candidate["sentiment"], "is_spam": candidate["is_spam"]
    })
    assert r.status_code == 200 and r.json()["total"] > 0
    assert all(c["comment_role"] == "answer" and c["sentiment"] == candidate["sentiment"]
               and c["is_spam"] == candidate["is_spam"] for c in r.json()["items"])
    assert client.get(BASE + "/posts", params={"post_id": post_id}).json()["total"] >= r.json()["total"]


def test_locked_rows_and_nonexistent_rows_are_indistinguishable(client, locked_post_id):
    for suffix in ("", "/comments"):
        locked = client.get(BASE + f"/posts/{locked_post_id}{suffix}")
        missing = client.get(BASE + f"/posts/not-found{suffix}")
        assert locked.status_code == missing.status_code == 404
        assert locked.json() == missing.json()
    assert client.get(BASE + "/posts", params={"post_id": locked_post_id}).json()["items"] == []
    for params in ({"split": "test"}, {"limit": 201}, {"offset": -1}, {"sentiment": "bad"},
                   {"is_spam": "2"}, {"comment_role": "invalid"}):
        assert client.get(BASE + "/posts", params=params).status_code == 422


def test_details_privacy_contract(client):
    allowed = {"id", "entity", "post_id", "split", "text_basic", "text_clean",
               "topic", "comment_role", "sentiment", "is_spam", "text_display",
               "split_group_id", "duplicate_group_id", "preprocess_version",
               "dictionary_version", "normalization_rule_ids", "teencode_match_count", "is_low_signal"}
    corpus = client.app.state.corpus
    # Check every visible response-model record without printing its text.
    for detail in corpus.details.values():
        record = detail.model_dump(exclude_none=True)
        assert set(record) <= allowed
        assert record["split"] in ("train", "validation")
        for field in ("text_display", "text_basic", "text_clean"):
            assert safe_text(record[field]) == record[field]
    invalid = client.get(BASE + "/posts/user@example.com")
    assert invalid.status_code == 404 and "user@example.com" not in invalid.text


def test_openapi_b07_contract(client):
    expected = {BASE + s for s in ("/datasets", "/datasets/{version}/stats",
                "/posts", "/posts/{post_id}", "/posts/{post_id}/comments",
                "/comments/{comment_id}", "/health", "/search", "/predict")}
    live = client.get("/openapi.json").json()
    checked = json.loads((ROOT / "contracts/openapi.json").read_text(encoding="utf-8"))
    assert expected <= set(live["paths"])
    assert checked == live
