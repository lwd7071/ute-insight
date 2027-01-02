"""Compare model-assisted retrieval on one real Train/Validation corpus."""
from functools import lru_cache
from collections import Counter
from pathlib import Path
from typing import Literal
import hashlib
import json

import httpx
import numpy as np
from fastapi import APIRouter, HTTPException, Query
from pydantic import Field
from ml.inference.core import prepare_row
from ml.preprocessing.data import read_csv
from ml.preprocessing.feature_pipeline import vectorizers
from ml.preprocessing.public_v5_a import PRIVATE
from ml.preprocessing.text import independent_seed, load_dictionary, normalize
from ml.registry import ModelRegistry
from ml.registry.v5 import RELEASE, provenance
from .corpus import safe_text
from .schemas import ModelId, SearchRequest, SearchLabels, Topic, CommentRole, Sentiment, Spam, Implementation
from .paired_inference import PairedInference

MODELS = ("naive_bayes", "knn", "logistic_regression", "svm", "decision_tree", "random_forest")
BASE_WEIGHT = .65
TOPIC_WEIGHT = .35
CANDIDATE_LIMIT = 100


class ModelSearchRequest(SearchRequest):
    implementation: Implementation = "optimized"
    model_ids: list[ModelId] = Field(default_factory=lambda: list(MODELS), min_length=1, max_length=6)


def topic_profiles(bundle, texts):
    """Relative topic preferences, not calibrated relevance probabilities."""
    estimator = bundle["estimator"]
    matrix = bundle["features"].transform([prepare_row(text, bundle) for text in texts])
    scores = (estimator.predict_proba(matrix) if hasattr(estimator, "predict_proba")
              else estimator.decision_function(matrix))
    scores = np.asarray(scores, dtype=float)
    classes = list(map(str, estimator.classes_))
    if scores.shape != (len(texts), len(classes)) or not np.isfinite(scores).all():
        raise ValueError("Invalid topic scores")
    low = scores.min(axis=1, keepdims=True)
    span = scores.max(axis=1, keepdims=True) - low
    relative = np.divide(scores-low, span, out=np.full(scores.shape,.5), where=span>0)
    return [dict(zip(classes, map(float,row), strict=True)) for row in relative]


def profile_match(query, document):
    labels = sorted(query)
    q, d = np.asarray([query[k] for k in labels]), np.asarray([document[k] for k in labels])
    norm = np.linalg.norm(q)*np.linalg.norm(d)
    return float(np.clip(q @ d / norm, 0, 1)) if norm else 0.


PUBLIC_V6_PINS = {
    "post": "d0bb165140cd8ba9bfdc5dd30804f3dab6e62da6de00d1ac46d87edaaf364b9a",
    "comment": "72b30abbfae50ba664d81a61269eea02f22e657d40e3ef9f380f63b2e1806ba6",
}


def visible_rows(root, private_dir=None, verification=None, *, public_v6=False):
    """Read only known real Train/Validation inputs; never enumerate Test."""
    if public_v6:
        if private_dir is not None or verification is not None:
            raise ValueError("Select a single search corpus")
        version = "ute-insight-v6-public-20270101"
        for kind, checksum in PUBLIC_V6_PINS.items():
            path = root / "data/releases/v6-public-20270101" / (kind + "s.csv")
            if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError("Unexpected public V6 search inputs")
            for row in read_csv(path):
                if (row["dataset_version"] != version or row["split"] not in ("train", "validation")
                        or row["is_synthetic"] != "0"):
                    raise ValueError("Unexpected public V6 search row")
                yield kind, row, version
    elif private_dir is None:
        pins = provenance(root)
        for kind in ("post", "comment"):
            for row in read_csv(root / RELEASE / (kind + "s.csv")):
                if row["split"] not in ("train", "validation") or row["is_synthetic"] != "0":
                    raise ValueError("Non-real or held-out row in visible release")
                yield kind, row, pins["dataset_version"]
    else:
        private_dir = Path(private_dir)
        payload = Path(verification).read_bytes()
        if hashlib.sha256(payload).hexdigest() != "7cdaa314c3dcbfc36502ea1b197ec4546e2cb82b17cf2ee92bfcb1b4c3a3c0c2":
            raise ValueError("Unexpected V6 corpus manifest")
        pins = json.loads(payload)["artifacts"]
        for split in ("train", "validation"):
            for kind in ("post", "comment"):
                rel = f"{split}/{kind}s.csv"
                path = private_dir / rel
                if hashlib.sha256(path.read_bytes()).hexdigest() != pins[rel]:
                    raise ValueError("Private visible corpus checksum mismatch")
                for row in read_csv(path):
                    if row["split"] != split or row["is_synthetic"] != "0":
                        raise ValueError("Unexpected private corpus row")
                    yield kind, {**row, "entity_id": row[kind + "_id"]}, row["dataset_version"]


class ModelSearchIndex:
    def __init__(self, rows, dictionary):
        self.dictionary = dictionary
        self.rows = {"post": [], "comment": []}
        self.posts = {}
        versions = set()
        self.groups = {"train": set(), "validation": set()}
        for kind, row, version in rows:
            versions.add(version)
            self.groups[row["split"]].add(row["split_group_id"])
            # Public release is already projected; local content stays masked by the
            # existing corpus sanitizer. Suppress explicitly sensitive contexts.
            original = row["text_basic"]
            text = "[redacted]" if PRIVATE.search(original) else safe_text(original)
            if not text or text == "[redacted]":
                text = "[redacted]"
            labels = SearchLabels(topic=row.get("topic"), comment_role=row.get("comment_role"),
                                  sentiment=row["sentiment"], is_spam=row["is_spam"]).model_dump(exclude_none=True)
            item = dict(doc_id=row["entity_id"], post_id=row["post_id"], doc_type=kind,
                        text=text, labels=labels, split=row["split"], label_source="gold")
            self.rows[kind].append(item)
            if kind == "post":
                if item["post_id"] in self.posts:
                    raise ValueError("Duplicate parent")
                self.posts[item["post_id"]] = item
        if len(versions) != 1 or not self.posts:
            raise ValueError("Mixed or empty search corpus")
        self.version = versions.pop()
        for row in self.rows["comment"]:
            parent = self.posts[row["post_id"]]
            if parent["split"] != row["split"]:
                raise ValueError("Parent split mismatch")
        self.vectorizer = vectorizers()["tfidf_word"]
        self.vectorizer.fit([self.clean(row["text"]) for rows in self.rows.values() for row in rows
                             if row["split"] == "train" and row["text"] != "[redacted]"])
        self.matrices = {kind: self.vectorizer.transform([self.clean(r["text"]) for r in rows])
                         for kind, rows in self.rows.items()}
    def clean(self, text):
        return normalize(text, self.dictionary)[0]
    def candidates(self, req):
        query = "[redacted]" if PRIVATE.search(req.query) else safe_text(req.query)
        q = self.vectorizer.transform([self.clean(query)])
        output = {"post": [], "comment": []}
        if not query or query == "[redacted]" or not q.nnz:
            return output
        for kind, rows in self.rows.items():
            if req.mode == "post_only" and kind != "post" or req.mode == "comment_only" and kind != "comment":
                continue
            scores = (self.matrices[kind] @ q.T).toarray().ravel()
            for row, cosine in zip(rows, scores, strict=True):
                if cosine <= 0 or row["text"] == "[redacted]":
                    continue
                parent = self.posts[row["post_id"]]
                lab, plab = row["labels"], parent["labels"]
                if req.filters.hide_spam and (lab["is_spam"] != "0" or plab["is_spam"] != "0"):
                    continue
                if req.filters.topic and plab["topic"] != req.filters.topic:
                    continue
                if req.filters.sentiment and lab["sentiment"] != req.filters.sentiment:
                    continue
                boost = 1.1 if kind == "comment" and req.filters.prefer_answers and lab.get("comment_role") == "answer" else 1.
                output[kind].append({**row, "parent_text": parent["text"] if kind == "comment" else None,
                     "post_labels": plab, "cosine_score": float(cosine), "lexical_score": min(1., float(cosine) * boost)})
        return output
    @staticmethod
    def rank(candidates, affinity, top_k, profiles=None):
        lists = {}
        for kind, records in candidates.items():
            ranked = []
            for row in records:
                topic = row["post_labels"]["topic"]
                weight = affinity.get(topic, 0.) if affinity is not None else None
                if affinity is not None and profiles is not None:
                    weight = .5 * weight + .5 * profile_match(affinity, profiles[row["post_id"]])
                score = row["lexical_score"] if weight is None else row["lexical_score"] * (BASE_WEIGHT + TOPIC_WEIGHT * weight)
                ranked.append({**row, "topic_affinity": weight, "relevance_score": score})
            lists[kind] = sorted(ranked, key=lambda row: (-row["relevance_score"], row["doc_id"]))[:top_k]
        return lists


def create_router(root, bundle_dir=None, *, private_dir=None, verification=None, private_topic_url=None, public_v6=False, paired=None):
    """Default to public data. The machine-local demo may inject a trusted private corpus/provider."""
    router = APIRouter(prefix="/api/v1/v5", tags=["Model-assisted search"])
    root = Path(root)
    paired = paired or PairedInference(root, None)
    @lru_cache(maxsize=1)
    def registry():
        return ModelRegistry(root, dataset="public-v5", bundle_dir=bundle_dir)
    @lru_cache(maxsize=6)
    def pipeline(run_id):
        return registry().load_pipeline(run_id)
    @lru_cache(maxsize=1)
    def index():
        dictionary = independent_seed(load_dictionary(root / "configs/teencode.json"))
        return ModelSearchIndex(visible_rows(root, private_dir, verification, public_v6=public_v6), dictionary)
    @router.get("/search-stats")
    def stats():
        idx = index()
        counts = {kind: len(rows) for kind, rows in idx.rows.items()}
        test_counts = {kind: None for kind in counts}
        outside_counts = None
        raw_counts = None
        splits = {kind: {**{part: sum(row["split"] == part for row in rows) for part in ("train", "validation")},
                         "test": test_counts[kind]} for kind, rows in idx.rows.items()}
        fields = {"post": ("topic", "sentiment", "is_spam"), "comment": ("comment_role", "sentiment", "is_spam")}
        labels = {kind: {field: dict(Counter(row["labels"][field] for row in idx.rows[kind]))
                          for field in fields[kind]} for kind in counts}
        return dict(corpus_version=idx.version, visible_counts=counts, splits=splits,
                    visible_groups=len(idx.groups["train"] | idx.groups["validation"]),
                    group_overlap=len(idx.groups["train"] & idx.groups["validation"]),
                    label_counts=labels, raw_counts=raw_counts, outside_counts=outside_counts, test_locked=True)

    @router.get("/dataset-records")
    def dataset_records(entity: Literal["all", "post", "comment"] = "all",
                        q: str = Query("", max_length=2000),
                        split: Literal["all", "train", "validation"] = "all",
                        topic: Topic | None = None, comment_role: CommentRole | None = None,
                        sentiment: Sentiment | None = None, is_spam: Spam | None = None,
                        limit: int = Query(60, ge=1, le=200), offset: int = Query(0, ge=0)):
        idx = index()
        needle = q.strip().casefold()
        filters = {"topic": topic, "comment_role": comment_role,
                   "sentiment": sentiment, "is_spam": is_spam}
        matched = [
            (kind, row) for kind, rows in idx.rows.items()
            if entity in ("all", kind)
            for row in rows
            if split in ("all", row["split"])
            and (not needle or needle in row["text"].casefold())
            and all(value is None or row["labels"].get(field) == value
                    for field, value in filters.items())
        ]
        items = [
            dict(id=row["doc_id"], entity=kind, post_id=row["post_id"], split=row["split"],
                 text_basic=row["text"], text_clean=idx.clean(row["text"]), **row["labels"])
            for kind, row in matched[offset:offset + limit]
        ]
        return dict(items=items, total=len(matched), dataset_version=idx.version, test_locked=True)

    @router.post("/model-search")
    def search(req: ModelSearchRequest):
        if req.label_source != "gold" or req.offset != 0:
            raise HTTPException(422, "Model search supports gold labels and Top-K without offset.")
        idx = index()
        candidates = idx.candidates(req)
        baseline = idx.rank(candidates, None, req.top_k)
        pool = {kind: sorted(rows,key=lambda row:(-row["lexical_score"],row["doc_id"]))[:CANDIDATE_LIMIT]
                for kind,rows in candidates.items()}
        parents = sorted({row["post_id"] for rows in pool.values() for row in rows})
        docs = [idx.posts[pid]["text"] for pid in parents]
        groups = []
        for model in dict.fromkeys(req.model_ids):
            group = {"model_id": model, "implementation": req.implementation, "status": "unavailable", "results": {"post": [], "comment": []}}
            try:
                if req.implementation != "optimized":
                    if not private_topic_url or not (public_v6 or private_dir is not None):
                        raise ValueError("Paired models require the V6 corpus")
                    profile = paired.topic_affinity(model, req.implementation, [safe_text(req.query), *docs])
                elif private_topic_url:
                    from ml.inference.v6_live_catalog import expected_runs
                    run = expected_runs()["post_topic", model]
                    with httpx.Client(timeout=60, trust_env=False) as client:
                        response = client.post(private_topic_url, json={"model_id": model, "query": req.query, "texts": docs})
                    response.raise_for_status()
                    profile = response.json()
                    if any(profile[key] != run[key] for key in ("run_id", "model_version")):
                        raise ValueError("Unexpected V6 topic run")
                else:
                    meta = registry().selected(model, "post_topic")
                    if meta is None:
                        raise ValueError("Topic pipeline unavailable")
                    signatures = topic_profiles(pipeline(meta["run_id"]), [safe_text(req.query), *docs])
                    profile = {"affinity": signatures[0], "profiles": signatures[1:],
                               "model_version": meta["model_version"], "run_id": meta["run_id"]}
                affinity = profile["affinity"]
                if set(affinity) != {"study", "academic_affairs", "daily_life", "buying_selling", "events", "other"} or not all(
                        np.isfinite(x) and 0 <= x <= 1 for x in affinity.values()):
                    raise ValueError("Invalid topic profile")
                signatures = profile.pop("profiles")
                if len(signatures) != len(parents) or any(set(row) != set(affinity) or not all(np.isfinite(x) and 0<=x<=1 for x in row.values()) for row in signatures):
                    raise ValueError("Invalid candidate profiles")
                groups.append({**group, **profile, "status": "ok", "results": idx.rank(pool, affinity, req.top_k, dict(zip(parents, signatures, strict=True))),
                               "query_topic": max(affinity, key=affinity.get)})
            except Exception:
                if req.implementation != "optimized":
                    groups.append({**group, "error": "Paired V6 topic artifact unavailable; no optimized fallback."})
                    continue
                groups.append({**group, "error": "Không có pipeline topic phù hợp hoặc inference thất bại."})
        return dict(query=safe_text(req.query), implementation=req.implementation, corpus_version=idx.version, label_source="gold",
                    corpus_counts={kind: len(rows) for kind, rows in idx.rows.items()},
                    top_k=req.top_k, candidate_counts={kind:len(rows) for kind,rows in candidates.items()},
                    method="tfidf_cosine_topic_rerank_v2", lexical_weight=BASE_WEIGHT, topic_weight=TOPIC_WEIGHT,
                    baseline=baseline, models=groups, test_locked=True)
    return router
