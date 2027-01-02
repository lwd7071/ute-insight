"""Dependencies of the retained V6 classifiers and paired experiments."""

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ml.training.v6affect_core import previous
from ml.training.v6post5_cache import labels
from ml.training.v6post_projection import Projection, bucket
from ml.training.v6post_segments import pieces
from ml.training.v6sem_encode import D as E5


class CommentSignals:
    """Query group bucket excluded from vocabulary, class directions, and IDF."""

    def fit(self, comments):
        assert all(r["eligible"] for r in comments)
        self.bank = {}
        self.proj = Projection().fit(comments)
        for f in range(4):
            a = [r for r in comments if bucket(r["g"]) != f]
            y = labels(a)
            vec = TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, min_df=2, dtype=np.float64
            )
            x = vec.fit_transform([r["text"] for r in a])
            _, inv, cnt = np.unique(
                [r["g"] for r in a], return_counts=True, return_inverse=True
            )
            w = np.eye(3)[y] / np.sqrt(cnt[inv, None])
            w = w / w.sum(axis=0)
            contrasts = w - w.mean(1, keepdims=True)
            lex = normalize(x.T @ contrasts, axis=0)
            mid = np.stack([r["vi"][1536:] for r in a])
            mu = mid.mean(0)
            vi = normalize(normalize(mid - mu).T @ contrasts, axis=0)
            self.bank[f] = (vec, lex, mu, vi)
        self.anchors = np.load(previous(E5 / "anchors.npy"))[:13]
        return self

    def transform(self, rs):
        zp = self.proj.project(rs)
        lex = np.zeros((len(rs), 9))
        ix = np.array([bucket(r["g"]) for r in rs])
        for f, (vec, d, mu, vi) in self.bank.items():
            idx = np.flatnonzero(ix == f)
            if not len(idx):
                continue
            units = [[rs[i]["text"]] + pieces(rs[i]["text"]) for i in idx]
            offsets = np.cumsum([0] + [len(s) for s in units])[:-1]
            signs = vec.transform([s for v in units for s in v]) @ d
            visual = normalize(np.stack([rs[i]["vi"][1536:] for i in idx]) - mu) @ vi
            lex[idx] = np.column_stack(
                [signs[offsets], np.maximum.reduceat(signs, offsets, axis=0), visual]
            )
        blocks = [np.vstack([r["e"], r["seg"]]) for r in rs]
        offsets = np.cumsum([0] + [len(x) for x in blocks])[:-1]
        e = np.vstack(blocks)
        sims = (
            (e @ self.anchors.reshape(-1, e.shape[1]).T).reshape(len(e), 13, 4).max(2)
        )
        emo = np.column_stack(
            [sims[:, 5:9].max(1), sims[:, 9:].max(1), sims[:, :5].max(1)]
        )
        margins = emo - emo[:, [1, 2, 0]]
        scores = emo - emo.mean(1, keepdims=True)
        peak = np.maximum.reduceat(scores, offsets, axis=0)
        core = np.stack([r["cue"] for r in rs])
        dom = np.stack([r["fixed"] for r in rs])
        raw = np.stack([r["logit"] for r in rs])
        # Explicitly reorder frozen ViSoBERT NEG POS NEU to project NEG NEU POS.
        probs = softmax(raw[:, [0, 2, 1]] / 2, axis=1)
        affect = np.column_stack(
            [core[:, 14:16], dom[:, [8, 11]], probs, dom[:, 3], core[:, 8]]
        )
        text = np.column_stack(
            [
                affect,
                peak,
                scores[offsets],
                margins[offsets],
                core[:, [11, 12, 19, 20]],
                dom[:, [0, 1, 2]],
            ]
        )
        # Small summary for long texts alongside all class-specific evidence.
        evidence = np.column_stack([zp[:, 3:6], zp[:, 12:15], lex[:, 3:], peak])
        return dict(
            text=text,
            affect=affect,
            transfer=evidence,
            full=np.column_stack([zp, lex, text]),
        )
