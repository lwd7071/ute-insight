"""Sparse train-only feature transformer shared by every model family."""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import MaxAbsScaler
from ml.preprocessing.feature_pipeline import vectorizers, metadata
from .data import require

FEATURES = {"bow", "tfidf_word", "tfidf_char", "tfidf_hybrid", "tfidf_meta"}


class SparseFeatures:
    def __init__(self, feature_id="tfidf_word", variant="basic", context=False):
        require(feature_id in FEATURES and variant in {"basic", "teencode"}, "Unknown features or variant")
        self.feature_id, self.variant, self.context = feature_id, variant, context
        self.field = "text_basic" if variant == "basic" else "text_clean"
        self.names = ("tfidf_word", "tfidf_char") if feature_id in {"tfidf_hybrid", "tfidf_meta"} else (feature_id,)

    def fit(self, rows):
        require(rows and all(r["split"] == "train" for r in rows), "Feature fit may only receive Train/fold Train")
        self.blocks = []
        fields = [self.field] + ([f"post_{self.field}"] if self.context else [])
        for field in fields:
            for name in self.names:
                vectorizer = vectorizers()[name]
                vectorizer.fit([r[field] for r in rows])
                self.blocks.append((field, vectorizer))
        self.scaler = MaxAbsScaler().fit(metadata(rows, self.variant)) if self.feature_id == "tfidf_meta" else None
        return self

    def transform(self, rows):
        blocks = [v.transform([r[field] for r in rows]) for field, v in self.blocks]
        if self.scaler is not None:
            blocks.append(self.scaler.transform(metadata(rows, self.variant)))
        result = sparse.hstack(blocks, format="csr")
        require(np.isfinite(result.data).all() and (result.data >= 0).all(), "Invalid sparse features")
        return result
