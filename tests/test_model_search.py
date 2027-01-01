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
