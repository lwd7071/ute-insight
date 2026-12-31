"""Versioned sparse TF-IDF cosine retrieval; combine post/comment at thread level."""
from collections import defaultdict, Counter
from pathlib import Path
import math

import numpy as np
import yaml
from ml.preprocessing.feature_pipeline import vectorizers
from ml.preprocessing.text import load_dictionary, normalize
from .corpus import Corpus, safe_text
from .schemas import (ApiError, SearchHit, SearchRequest, SearchResponse, SearchLabels,
                      SearchMatchedComment, SearchRanking)
from .search_labels import LabelsUnavailable, load_snapshot, policy_name


class SearchService:
    def __init__(self, corpus: Corpus, root, registry=None):
        self.corpus = corpus
        self.root = Path(root)
        self.registry = registry
        self.dictionary = load_dictionary(self.root / 'configs/teencode.json')
        config = yaml.safe_load((self.root / 'configs/search.yaml').read_text(encoding='utf-8'))
        self.ranking = SearchRanking(**{k: config[k] for k in ('version', 'post_weight', 'comment_weight', 'answer_boost')})
        w, v, boost = self.ranking.post_weight, self.ranking.comment_weight, self.ranking.answer_boost
        if not (all(math.isfinite(x) for x in (w,v,boost)) and w > 0 and v > 0 and abs(w+v-1) < 1e-9 and 1 <= boost <= 2):
            raise ValueError('Invalid search ranking configuration')
        self.comment_limit = config['matched_comments_limit']
        if type(self.comment_limit) is not int or not 1 <= self.comment_limit <= 20:
            raise ValueError('Invalid comment limit')
        self.vectorizer = vectorizers()['tfidf_word']
        # Shared Train-only vocabulary and IDF; independent sparse indices.
        self.vectorizer.fit([r.text_clean for r in corpus.records if r.split == 'train'])
        self.rows = {entity: [r for r in corpus.records if r.entity == entity] for entity in ('post','comment')}
        self.matrices = {entity: self.vectorizer.transform([r.text_clean for r in rows])
                         for entity, rows in self.rows.items()}
        self.comment_counts = Counter(r.post_id for r in self.rows['comment'])
        self.gold_labels = {(r.entity,r.id): SearchLabels(topic=r.topic, comment_role=r.comment_role,
                             sentiment=r.sentiment, is_spam=r.is_spam) for r in corpus.records}
        self._predictions = {}

    def _labels(self, req):
        if req.label_source == 'gold':
            return self.gold_labels, {}, 'dataset_gold'
        if self.registry is None:
            raise LabelsUnavailable('No verified prediction registry.')
        model = req.prediction_model_id
        if model not in self._predictions:
            self._predictions[model] = load_snapshot(self.corpus, self.registry, self.root, model)
        labels, runs = self._predictions[model]
        return labels, runs, policy_name(model)

    def _date(self, row):
        return getattr(self.corpus, 'search_timestamps', {}).get((row.entity,row.id))

    @staticmethod
    def _score(value):
        return round(float(np.clip(value, 0, 1)), 6)

    def search(self, req: SearchRequest) -> SearchResponse:
        query = safe_text(req.query)
        base = dict(query=query, total=0, results=[], offset=req.offset, top_k=req.top_k,
                    dataset_version=self.corpus.version, dictionary_version=self.dictionary['dictionary_version'], ranking=self.ranking)
        try:
            labels, runs, policy = self._labels(req)
        except LabelsUnavailable:
            return SearchResponse(**base, label_policy=policy_name(req.prediction_model_id), errors=[ApiError(
                code='predicted_labels_unavailable', message='Verified predicted-label snapshot unavailable; gold labels were not substituted.')])
        base.update(label_policy=policy, label_runs=runs)
        if not query:
            return SearchResponse(**base)
        clean, _ = normalize(query, self.dictionary)
        q = self.vectorizer.transform([clean])
        if q.nnz == 0:
            return SearchResponse(**base)
        posts, comments = {}, defaultdict(list)
        # Spam/topic filter applies before ranking; sentiment applies to the matching item.
        def allowed(row):
            parent = self.corpus.posts[row.post_id]
            lab, plab = labels[(row.entity,row.id)], labels[('post',parent.id)]
            return ((not req.filters.hide_spam or (lab.is_spam == plab.is_spam == '0'))
                    and (req.filters.topic is None or plab.topic == req.filters.topic)
                    and (req.filters.sentiment is None or lab.sentiment == req.filters.sentiment))
        if req.mode != 'comment_only':
            for row, cosine in zip(self.rows['post'], (self.matrices['post'] @ q.T).toarray().ravel()):
                if cosine > 0 and allowed(row):
                    posts[row.post_id] = float(cosine)
        if req.mode != 'post_only':
            for row, cosine in zip(self.rows['comment'], (self.matrices['comment'] @ q.T).toarray().ravel()):
                if cosine <= 0 or not allowed(row):
                    continue
                lab = labels[('comment',row.id)]
                boost = self.ranking.answer_boost if req.filters.prefer_answers and lab.comment_role == 'answer' else 1.0
                comments[row.post_id].append((min(1.0,float(cosine)*boost), float(cosine), row))
        hits = []
        for pid in sorted(set(posts) | set(comments)):
            parent = self.corpus.posts[pid]
            post_cosine = posts.get(pid,0.0)
            matched = sorted(comments.get(pid,[]), key=lambda x:(-x[0],-x[1],x[2].id))
            comment_score = matched[0][0] if matched else 0.0
            if req.mode == 'post_only':
                score = post_cosine
                row = parent
            elif req.mode == 'comment_only':
                score = comment_score
                row = matched[0][2]
            else:
                pc = self.ranking.post_weight * post_cosine
                cc = self.ranking.comment_weight * comment_score
                score = pc + cc
                row = matched[0][2] if cc > pc else parent
            # Stable deterministic order, with a single result per thread.
            hits.append((score, SearchHit(
                doc_id=row.id, post_id=pid, doc_type=row.entity,
                text=row.text_clean, parent_text=parent.text_clean if row.entity=='comment' else None,
                relevance_score=self._score(score), label_source=req.label_source,
                labels=labels[(row.entity,row.id)], post_labels=labels[('post',parent.id)],
                created_at=self._date(row), post_created_at=self._date(parent),
                post_cosine=self._score(post_cosine), comment_score=self._score(comment_score),
                matched_comment_count=len(matched), comment_count=self.comment_counts[pid],
                matched_comments=[SearchMatchedComment(doc_id=c.id,text=c.text_clean,created_at=self._date(c),
                    cosine_score=self._score(raw), relevance_score=self._score(boosted), labels=labels[('comment',c.id)])
                    for boosted, raw, c in matched[:self.comment_limit]],
            )))
        hits.sort(key=lambda t:(-t[0],t[1].post_id))
        base.update(total=len(hits), results=[h for _,h in hits[req.offset:req.offset+req.top_k]])
        return SearchResponse(**base)
