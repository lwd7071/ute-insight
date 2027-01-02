"""Model search must share real lexical candidates, preserve gold labels and use model-specific profiles."""
from pathlib import Path
from backend.app.model_search import ModelSearchIndex, ModelSearchRequest, profile_match, visible_rows
from ml.preprocessing.text import independent_seed, load_dictionary

ROOT=Path(__file__).resolve().parents[1]

def test_score_profiles_change_ranking_without_inventing_candidates():
    rows={"post":[{"doc_id":"p1","post_id":"p1","post_labels":{"topic":"study"},"lexical_score":.5},
                  {"doc_id":"p2","post_id":"p2","post_labels":{"topic":"study"},"lexical_score":.49}],"comment":[]}
    query={"study":1.,"other":0.}
    assert profile_match(query,query)==1.
    first={"p1":query,"p2":{"study":0.,"other":1.}}
    second={"p1":{"study":0.,"other":1.},"p2":query}
    assert ModelSearchIndex.rank(rows,query,2,first)["post"][0]["doc_id"]=="p1"
    assert ModelSearchIndex.rank(rows,query,2,second)["post"][0]["doc_id"]=="p2"
    assert ModelSearchIndex.rank(rows,None,1)["post"][0]["doc_id"]=="p1"

def test_current_public_corpus_real_and_disjoint():
    index=ModelSearchIndex(visible_rows(ROOT),independent_seed(load_dictionary(ROOT/"configs/teencode.json")))
    assert {k:len(v) for k,v in index.rows.items()}=={"post":1507,"comment":6829}
    assert not index.groups["train"] & index.groups["validation"]
    assert index.candidates(ModelSearchRequest(query="zzzyyyxxxqqq"))=={"post":[],"comment":[]}
    hits=index.candidates(ModelSearchRequest(query="học môn",mode="comment_only"))
    assert not hits["post"] and hits["comment"]
    assert all(r["label_source"]=="gold" and r["cosine_score"]>0 and r["labels"]["is_spam"]=="0"
               and r["post_labels"]["is_spam"]=="0" for r in hits["comment"])


def test_dataset_records_uses_visible_search_corpus():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend.app.model_search import create_router
    app=FastAPI();app.include_router(create_router(ROOT))
    client=TestClient(app)
    stats=client.get("/api/v1/v5/search-stats").json()
    for entity in ("post","comment"):
        data=client.get("/api/v1/v5/dataset-records",params={"entity":entity,"limit":3}).json()
        assert data["dataset_version"]==stats["corpus_version"] and data["total"]==stats["visible_counts"][entity]
        assert len(data["items"])==3 and all(row["split"] in {"train","validation"} and row["entity"]==entity for row in data["items"])
    assert client.get("/api/v1/v5/dataset-records?entity=invalid").status_code==422


def test_dataset_label_filters_and_pagination():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend.app.model_search import create_router
    app = FastAPI()
    app.include_router(create_router(ROOT))
    client = TestClient(app)
    url = "/api/v1/v5/dataset-records"
    stats = client.get("/api/v1/v5/search-stats").json()
    for entity, field, label in (
        ("post", "topic", "academic_affairs"), ("post", "sentiment", "positive"),
        ("comment", "comment_role", "thank_you"), ("comment", "is_spam", "0"),
    ):
        params = {"entity": entity, field: label, "limit": 3}
        first = client.get(url, params=params).json()
        second = client.get(url, params={**params, "offset": 3}).json()
        assert first["total"] == stats["label_counts"][entity][field][label]
        assert second["total"] == first["total"]
        assert all(row[field] == label and row["entity"] == entity
                   for row in first["items"] + second["items"])
        assert not {r["id"] for r in first["items"]} & {r["id"] for r in second["items"]}
    params = {"split": "validation", "sentiment": "neutral", "is_spam": "0",
              "comment_role": "answer", "limit": 200}
    data = client.get(url, params=params).json()
    assert data["test_locked"] and data["total"] > 0
    assert all(row["entity"] == "comment" and all(row[k] == v for k, v in params.items() if k != "limit")
               for row in data["items"])
    sample = next(row for row in data["items"] if row["text_basic"] != "[redacted]")
    q = sample["text_basic"][:30]
    filtered = client.get(url, params={**params, "q": q}).json()
    assert any(row["id"] == sample["id"] for row in filtered["items"])
    assert all(q.casefold() in row["text_basic"].casefold() for row in filtered["items"])
    assert client.get(url, params={"entity": "post", "comment_role": "answer"}).json()["total"] == 0
    for invalid in ({"split": "test"}, {"sentiment": "bad"}, {"is_spam": "2"}, {"topic": "bad"}):
        assert client.get(url, params=invalid).status_code == 422
