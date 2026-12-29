"""G1 retrieval: sparse TF-IDF cosine, with explicit gold-label policy."""
import numpy as np
from ml.preprocessing.feature_pipeline import vectorizers
from ml.preprocessing.text import load_dictionary, normalize
from .corpus import Corpus, safe_text
from .schemas import ApiError, SearchHit, SearchRequest, SearchResponse

class SearchService:
    def __init__(self, corpus: Corpus, root):
        self.corpus = corpus
        self.dictionary = load_dictionary(root / "configs/teencode.json")
        self.vectorizer = vectorizers()["tfidf_word"]
        # Index Train and Validation documents, but learn vocabulary/IDF on Train only.
        self.vectorizer.fit([r.text_clean for r in corpus.records if r.split == "train"])
        self.matrix = self.vectorizer.transform([r.text_clean for r in corpus.records])

    def search(self, req: SearchRequest) -> SearchResponse:
        query = safe_text(req.query)
        if req.label_source == "predicted":
            # Until a corpus prediction snapshot and its selected run IDs exist, do
            # not silently substitute gold labels or induce the frontend's mock fallback.
            return SearchResponse(query=query, results=[], total=0, errors=[ApiError(
                code="predicted_labels_unavailable", message="No versioned predictions for this corpus yet.")])
        if not query:
            return SearchResponse(query=query, results=[], total=0)
        clean, _ = normalize(query, self.dictionary)
        q = self.vectorizer.transform([clean])
        # TF-IDF vectors are L2 normalized. Sparse dot = cosine similarity.
        similarities = (self.matrix @ q.T).toarray().ravel()
        candidates = []
        for r, cosine in zip(self.corpus.records, similarities):
            if cosine <= 0 or (req.mode == "post_only" and r.entity != "post") or (
                req.mode == "comment_only" and r.entity != "comment"):
                continue
            parent = self.corpus.posts[r.post_id]
            if req.filters.hide_spam and (r.is_spam == "1" or parent.is_spam == "1"):
                continue
            if req.filters.topic is not None and parent.topic != req.filters.topic:
                continue
            score = float(cosine)
            if req.filters.prefer_answers and r.comment_role == "answer":
                score = min(1.0, score * 1.15)  # initial G1 boost, not evaluation-tuned
            candidates.append((score, r, parent))
        candidates.sort(key=lambda item: (-item[0], item[1].post_id, item[1].entity, item[1].id))
        hits = []
        seen = set()
        for score, r, parent in candidates:
            if r.post_id in seen:
                continue
            seen.add(r.post_id)
            hits.append(SearchHit(doc_id=r.id, post_id=r.post_id, doc_type=r.entity,
                                  text=r.text_clean, parent_text=parent.text_clean if r.entity == "comment" else None,
                                  relevance_score=round(float(np.clip(score, 0, 1)), 6), label_source="gold"))
        return SearchResponse(query=query, total=len(hits), results=hits[:req.top_k])
